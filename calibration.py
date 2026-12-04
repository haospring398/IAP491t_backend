"""Hiệu chỉnh xác suất (reliability, Brier, ECE) của IAP, IAP tăng cường, DistilBERT và E-PhishGen trên test v6 và các
tập 3a/3b, cùng hiệu chỉnh lại (Platt, isotonic) fit chỉ trên validation v6.

Spec: _bmad-output/implementation-artifacts/spec-calibration.md. Không train lại model nào; điểm lấy từ run đã có:

- MLP và XGBoost của runs/2026-11-08_baseline_v6_local, MLP của runs/2026-12-03_augment_train: predict_proba trên
  data_X_validation/data_X_test của chính run đó.
- DistilBERT runs/2026-12-01_distilbert (epoch được chọn): validation_scores.csv.gz/test_scores.csv.gz, cột DistilBERT
  (xác suất) và DistilBERT_margin (logit1 − logit0, đầu vào của Platt).
- MLP E-PhishGen runs/2026-11-24_ephishgen_tfidf/scores/MLP.npz (validation_scores/test_scores).
- 3a/3b: biến thể chính (3a strip+bare, 3b urls+sender) từ scores.csv.gz của run 3a/3b đóng băng (IAP:MLP,
  IAP:XGBoost, EPhishGen:MLP), run 3a/3b của run tăng cường (IAP:MLP) và run DistilBERT ngoài (DistilBERT,
  DistilBERT_margin).

Với mỗi model: Platt = hồi quy logistic (không phạt) trên logit(xác suất đã kẹp) hoặc trên margin cho DistilBERT;
isotonic = IsotonicRegression(out_of_bounds='clip') trên xác suất. Cả hai fit một lần trên toàn bộ điểm validation v6
của model đó rồi áp nguyên cho test và 3a/3b; tham số và các điểm gãy isotonic lưu ở calibrators.json (không pickle),
và chính bản JSON đó được dùng để áp.

Chỉ số theo model × đánh giá × lát × hiệu chỉnh (raw, platt, isotonic): Brier, ECE (10 bin độ rộng bằng nhau, trung
bình có trọng số của |điểm trung bình − tỷ lệ dương|, bin rỗng bị bỏ), log loss (điểm kẹp vào [1e-15, 1 − 1e-15]),
ROC-AUC (NaN khi lát chỉ có một lớp), n, tỷ lệ dương. Khoảng 95% cho Brier, ECE và ΔBrier/ΔECE (hiệu chỉnh − raw) từ
1.000 lần bootstrap cụm seed 0 (block_ablation.cluster_weights; v6: _group, 3a: dòng, 3b: Original_ID trên
Phishing ∪ Valid); mọi model và hiệu chỉnh của một lát dùng chung các lần bốc.

    .venv/Scripts/python.exe calibration.py --output runs/<YYYY-MM-DD>_calibration \\
        [--iap-run runs/2026-11-08_baseline_v6_local] [--augment-run runs/2026-12-03_augment_train] \\
        [--distilbert-run runs/2026-12-01_distilbert] [--tfidf-run runs/2026-11-24_ephishgen_tfidf] \\
        [--export runs/2026-11-08_features_v6] [--ephishllm-run runs/2026-11-25_external_test/ephishllm] \\
        [--phishfuzzer-run runs/2026-12-01_external_test/phishfuzzer] \\
        [--external-augment runs/2026-12-03_external_test_augment] \\
        [--distilbert-external runs/2026-12-01_distilbert_external_r2] [--resamples 1000]

Mọi phép kiểm chạy trước khi ghi bất kỳ file nào (exit 2). Chỉ ghi vào thư mục --output mới hoặc rỗng, không chạy
tiếp. Không fit, chọn hay chỉnh gì trên test hay 3a/3b.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import dataset_ablation as da
import distilbert_external as dx
import ephishgen_iap as iap
import external_test as et
import group_importance as gi

BASE_DIR = Path(__file__).resolve().parent
KIND = 'calibration'
VERSION = 1
CONFIG = 'run_config.json'
DEFAULT_IAP_RUN = et.DEFAULT_IAP_RUN
DEFAULT_AUGMENT_RUN = Path('runs/2026-12-03_augment_train')
DEFAULT_DISTILBERT_RUN = dx.DEFAULT_DISTILBERT_RUN
DEFAULT_TFIDF_RUN = et.DEFAULT_TFIDF_RUN
DEFAULT_EXPORT = et.DEFAULT_EXPORT
DEFAULT_EPHISHLLM_RUN = dx.DEFAULT_EPHISHLLM_RUN
DEFAULT_PHISHFUZZER_RUN = dx.DEFAULT_PHISHFUZZER_RUN
DEFAULT_EXTERNAL_AUGMENT = Path('runs/2026-12-03_external_test_augment')
DEFAULT_DISTILBERT_EXTERNAL = Path('runs/2026-12-01_distilbert_external_r2')
# Script này và mọi module của dự án mà nó import (distilbert_external.CODE_FILES đã gồm các import gián tiếp).
CODE_FILES = ('calibration.py', 'group_importance.py') + tuple(dx.CODE_FILES)

N_BINS = 10
EPS = 1e-15
CALIBRATIONS = ('raw', 'platt', 'isotonic')
RECALIBRATIONS = CALIBRATIONS[1:]
SPLITS = ('validation', 'test')
JSON_TOLERANCE = 1e-9  # bản JSON của calibrator phải cho lại đúng dự đoán của đối tượng sklearn đã fit
DISTILBERT_PROBABILITY_TOLERANCE = 1e-12  # cột DistilBERT phải bằng expit(DistilBERT_margin)
CONFUSION = ('TN', 'FP', 'FN', 'TP')

# Model: (khoá, nguồn v6, tên model trong nguồn, đầu vào Platt, nguồn điểm 3a/3b, cột điểm 3a/3b).
MODELS = (
    {'key': 'IAP MLP', 'source': 'iap', 'model': 'MLP', 'platt_input': 'logit', 'external': 'frozen',
     'column': 'IAP:MLP', 'detector': 'IAP'},
    {'key': 'IAP XGBoost', 'source': 'iap', 'model': 'XGBoost', 'platt_input': 'logit', 'external': 'frozen',
     'column': 'IAP:XGBoost', 'detector': 'IAP'},
    {'key': 'Augmented MLP', 'source': 'augment', 'model': 'MLP', 'platt_input': 'logit', 'external': 'augment',
     'column': 'IAP:MLP', 'detector': 'IAP'},
    {'key': 'DistilBERT', 'source': 'distilbert', 'model': 'DistilBERT', 'platt_input': 'margin',
     'external': 'distilbert', 'column': 'DistilBERT', 'detector': 'DistilBERT'},
    {'key': 'E-PhishGen MLP', 'source': 'ephishgen', 'model': 'MLP', 'platt_input': 'logit', 'external': 'frozen',
     'column': 'EPhishGen:MLP', 'detector': 'EPhishGen'},
)
MODEL_KEYS = tuple(m['key'] for m in MODELS)
IAP_MODELS = {'iap': ('MLP', 'XGBoost'), 'augment': ('MLP',)}
EXTERNAL_SPECS = (gi.EphishllmSpec, gi.PhishfuzzerSpec)
OUTPUT_FILES = ('calibration.csv', 'deltas.csv', 'reliability_bins.csv', 'calibrators.json')
PLOT_DIR = 'plots'
SERIES_COLORS = {'raw': '#257de0', 'platt': '#f47230', 'isotonic': '#00b894'}  # dataviz: slot 1–3, thứ tự cố định
SERIES_MARKERS = {'raw': 'o', 'platt': 's', 'isotonic': '^'}
CAVEATS = [
    'Platt and isotonic calibrators were fitted once per model on that model\'s full v6 validation scores and labels '
    'and applied unchanged to v6 test and the 3a/3b primary variants. Nothing was fitted, chosen or tuned on test or '
    '3a/3b.',
    'The 3a (E-PhishLLM) and 3b (PhishFuzzer) slices have class mixes very different from v6 (about half phishing '
    'versus 16.6% on v6 test) and come from other sources, so their calibration numbers mix prior shift and source '
    'shift. Recalibrated 3a/3b numbers are not evidence that the v6-fitted calibration transfers; report them as '
    'diagnostic only.',
    'ECE uses 10 equal-width bins on [0, 1] (bin = floor(10 p), p = 1 in bin 10); empty bins are listed with count 0 '
    'and excluded. Most v6 scores sit in the two extreme bins, so ECE there is dominated by them; Brier and log loss '
    'need no binning.',
    'Recalibration is monotone: Platt keeps the ranking exactly when its fitted slope is positive (ROC-AUC unchanged '
    'up to ties created by clipping); calibrators.json records positive_slope for every model. Isotonic is a '
    'non-decreasing step function and merges scores into ties, so its ROC-AUC can drop, noticeably on external '
    'slices where many scores fall into one step. Operating thresholds are not re-selected here; a recalibrated '
    'score is on a different scale than the run_manifest threshold.',
    'Log loss clips scores to [1e-15, 1 - 1e-15]; an isotonic output of exactly 0 or 1 on a wrong label therefore '
    'costs about 34.5 nats, so log loss can grow after isotonic even when Brier and ECE shrink.',
    'Per dataset group every v6 slice holds one class only (each source has one label): ROC-AUC is NaN there and '
    'Brier/ECE measure how close the scores are to that single label.',
    'Cluster bootstrap (v6 test _group, 3a row, 3b Original_ID on Phishing and Valid rows), 1,000 resamples, seed 0, '
    'one set of resamples per evaluation slice shared by every model and calibration; percentile 95% intervals; no '
    'multiple-comparison correction. One training seed per model.',
    'Do not put these numbers in a table with numbers copied from a paper.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): đầu vào không khớp hash/thứ tự/nhãn, ma trận nhầm lẫn khác evaluation_results.csv,
    thư mục output không rỗng. Không file nào được ghi."""


REFUSALS = (Refused, iap.ConfigMismatch, dx.Refused, gi.Refused)
file_sha256 = dx.file_sha256
load_json = dx.load_json
save_json = dx.save_json
save_csv = dx.save_csv


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def library_versions():
    import matplotlib
    import scipy
    import sklearn
    import xgboost
    return {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'xgboost': xgboost.__version__,
            'matplotlib': matplotlib.__version__}


def git_commit():
    """Chỉ commit đang checkout (git status trên repo này mất vài giây; hash code đã ghi đủ)."""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:  # không có git: chỉ mất thông tin
        return None


# ---------------------------------------------------------------------------------------------------------------
# Chỉ số hiệu chỉnh
# ---------------------------------------------------------------------------------------------------------------

def clip_probability(p):
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def logit(p):
    p = clip_probability(p)
    return np.log(p) - np.log1p(-p)


def bin_index(p, bins=N_BINS):
    """Bin độ rộng bằng nhau trên [0, 1]: floor(bins·p), riêng p = 1 vào bin cuối."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    return np.minimum(np.floor(p * bins).astype(np.int64), bins - 1)


def weighted_brier_ece(y, p, bins, weights):
    """(Brier, ECE) với trọng số dòng (trọng số nguyên = lặp dòng). ECE = Σ_b |Σ w·p − Σ w·y| / Σ w trên các bin;
    bin rỗng (tổng trọng số 0) đóng góp 0, đúng bằng việc bỏ bin đó."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    total = w.sum()
    if total <= 0:
        return float('nan'), float('nan')
    brier = float(w @ ((p - y) ** 2) / total)
    sum_p = np.bincount(bins, weights=w * p, minlength=N_BINS)
    sum_y = np.bincount(bins, weights=w * y, minlength=N_BINS)
    return brier, float(np.abs(sum_p - sum_y).sum() / total)


def point_metrics(y, p):
    """Brier, ECE, log loss, ROC-AUC (NaN khi chỉ có một lớp), n, số dương, tỷ lệ dương, điểm trung bình."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    bins = bin_index(p)
    brier, ece = weighted_brier_ece(y, p, bins, np.ones(len(y)))
    clipped = clip_probability(p)
    log_loss = float(np.mean(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))) if len(y) else float('nan')
    both = len(np.unique(y)) == 2
    counts = np.bincount(bins, minlength=N_BINS)
    return {'n': int(len(y)), 'n_positive': int(y.sum()), 'Positive_rate': float(y.mean()) if len(y) else float('nan'),
            'Mean_score': float(p.mean()) if len(y) else float('nan'), 'Brier': brier, 'ECE': ece,
            'Log_loss': log_loss, 'ROC-AUC': float(roc_auc_score(y, p)) if both else float('nan'),
            'Empty_bins': int((counts == 0).sum())}


def reliability_bins(y, p):
    """Một dòng mỗi bin: Low, High, Count, Mean_score, Positive_fraction, Abs_gap (NaN khi bin rỗng)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    bins = bin_index(p)
    counts = np.bincount(bins, minlength=N_BINS)
    sum_p = np.bincount(bins, weights=p, minlength=N_BINS)
    sum_y = np.bincount(bins, weights=y, minlength=N_BINS)
    rows = []
    for b in range(N_BINS):
        count = int(counts[b])
        mean = float(sum_p[b] / count) if count else float('nan')
        fraction = float(sum_y[b] / count) if count else float('nan')
        rows.append({'Bin': b + 1, 'Low': b / N_BINS, 'High': (b + 1) / N_BINS, 'Count': count, 'Mean_score': mean,
                     'Positive_fraction': fraction, 'Abs_gap': abs(mean - fraction) if count else float('nan')})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Hiệu chỉnh lại (chỉ fit trên validation v6)
# ---------------------------------------------------------------------------------------------------------------

def _roundtrip(value):
    return json.loads(json.dumps(value))


def fit_platt(x, y, input_name):
    """Hồi quy logistic không phạt (C = inf) trên một đặc trưng x (logit hoặc margin). Trả về (bản JSON, model)."""
    from sklearn.linear_model import LogisticRegression
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    model = LogisticRegression(C=np.inf, solver='lbfgs', max_iter=1000).fit(x, np.asarray(y, dtype=int))
    record = {'method': 'platt', 'input': input_name, 'coef': float(model.coef_[0, 0]),
              'intercept': float(model.intercept_[0]), 'n_iter': int(model.n_iter_[0]),
              'estimator': 'sklearn LogisticRegression(C=inf, solver="lbfgs", max_iter=1000)',
              'positive_slope': bool(model.coef_[0, 0] > 0),
              'formula': 'expit(coef * x + intercept); slope < 1 on the logit means over-confident scores, > 1 '
                         'under-confident; ranking preserved only when positive_slope'}
    return _roundtrip(record), model


def apply_platt(record, x):
    from scipy.special import expit
    return expit(record['coef'] * np.asarray(x, dtype=np.float64) + record['intercept'])


def fit_isotonic(p, y):
    """IsotonicRegression(out_of_bounds='clip') trên xác suất. Trả về (bản JSON với các điểm gãy, model)."""
    from sklearn.isotonic import IsotonicRegression
    model = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=int))
    record = {'method': 'isotonic', 'input': 'positive-class probability', 'out_of_bounds': 'clip',
              'X_min': float(model.X_min_), 'X_max': float(model.X_max_),
              'X_thresholds': [float(v) for v in model.X_thresholds_],
              'y_thresholds': [float(v) for v in model.y_thresholds_],
              'estimator': 'sklearn IsotonicRegression(out_of_bounds="clip")',
              'formula': 'np.interp(clip(p, X_min, X_max), X_thresholds, y_thresholds)'}
    return _roundtrip(record), model


def apply_isotonic(record, p):
    p = np.clip(np.asarray(p, dtype=np.float64), record['X_min'], record['X_max'])
    xs, ys = np.asarray(record['X_thresholds']), np.asarray(record['y_thresholds'])
    if len(xs) == 1:
        return np.full(len(p), ys[0])
    return np.interp(p, xs, ys)


def platt_input(spec, scores):
    """Đầu vào Platt: margin của DistilBERT, còn lại logit của xác suất đã kẹp."""
    return np.asarray(scores['z'], dtype=np.float64) if spec['platt_input'] == 'margin' else logit(scores['p'])


def apply_calibration(calibrator, spec, scores, name):
    if name == 'raw':
        return np.asarray(scores['p'], dtype=np.float64)
    if name == 'platt':
        return apply_platt(calibrator['platt'], platt_input(spec, scores))
    return apply_isotonic(calibrator['isotonic'], scores['p'])


def fit_calibrators(spec, validation, y):
    """Fit Platt và isotonic một lần trên toàn bộ validation v6; trả về bản JSON (chính bản được áp) kèm chẩn đoán
    in-sample. Bản JSON phải cho lại đúng dự đoán của đối tượng sklearn (sai lệch > JSON_TOLERANCE thì từ chối, exit 2)."""
    y = np.asarray(y, dtype=int)
    x = platt_input(spec, validation)
    input_name = 'margin (DistilBERT_margin = logit_1 - logit_0)' if spec['platt_input'] == 'margin' else \
        f'logit(clip(p, {EPS}, 1 - {EPS}))'
    platt, platt_model = fit_platt(x, y, input_name)
    isotonic, isotonic_model = fit_isotonic(validation['p'], y)
    calibrator = {'platt': platt, 'isotonic': isotonic}
    differences = {
        'platt': float(np.max(np.abs(apply_platt(platt, x) - platt_model.predict_proba(x.reshape(-1, 1))[:, 1]))),
        'isotonic': float(np.max(np.abs(apply_isotonic(isotonic, validation['p']) -
                                        isotonic_model.predict(np.asarray(validation['p'], dtype=np.float64)))))}
    for name, value in differences.items():
        if not value <= JSON_TOLERANCE:
            raise Refused(f'{spec["key"]}: the JSON form of the {name} calibrator differs from sklearn by {value}')
    diagnostics = {}
    for name in CALIBRATIONS:
        metrics = point_metrics(y, apply_calibration(calibrator, spec, validation, name))
        diagnostics[name] = {k: metrics[k] for k in ('Brier', 'ECE', 'Log_loss', 'ROC-AUC')}
    return {**calibrator, 'fitted_on': 'full v6 validation split (scores and labels of this model)',
            'validation_rows': int(len(y)), 'validation_positives': int(y.sum()),
            'json_vs_sklearn_max_abs_diff': differences, 'validation_in_sample': diagnostics}


# ---------------------------------------------------------------------------------------------------------------
# Bootstrap và bảng
# ---------------------------------------------------------------------------------------------------------------

def _interval(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float('nan'), float('nan'), 0
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(len(finite))


def _excludes_zero(low, high):
    return bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0))


def bootstrap_draws(y, units, arms, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """{khoá arm: {'Brier': mảng, 'ECE': mảng}} từ bootstrap cụm theo units; mọi arm dùng cùng trọng số
    (rng mới với seed cho mỗi lát)."""
    y = np.asarray(y, dtype=np.float64)
    codes, uniques = pd.factorize(pd.Series(units))
    clusters = len(uniques)
    prepared = {key: (np.asarray(p, dtype=np.float64), bin_index(p)) for key, p in arms.items()}
    draws = {key: {'Brier': np.empty(resamples), 'ECE': np.empty(resamples)} for key in arms}
    rng = np.random.default_rng(seed)
    for index in range(resamples):
        weights = ba.cluster_weights(codes, clusters, rng).astype(np.float64)
        for key, (p, bins) in prepared.items():
            draws[key]['Brier'][index], draws[key]['ECE'][index] = weighted_brier_ece(y, p, bins, weights)
    return draws, clusters


def evaluate_slice(item, calibrators, resamples, seed):
    """Một lát (đánh giá × lát): bảng calibration, deltas, reliability. item: {evaluation, slice, unit, y, units,
    scores {model: {'p', 'z'}}}."""
    specs = {s['key']: s for s in MODELS}
    y = np.asarray(item['y'], dtype=int)
    arms = {}
    for model, scores in item['scores'].items():
        for name in CALIBRATIONS:
            arms[(model, name)] = apply_calibration(calibrators[model], specs[model], scores, name)
    draws, clusters = bootstrap_draws(y, item['units'], arms, resamples, seed)
    head = {'Evaluation': item['evaluation'], 'Slice': item['slice']}
    common = {'Unit': item['unit'], 'Clusters': clusters, 'Bootstrap-resamples': int(resamples),
              'Bootstrap-seed': int(seed)}
    calibration, deltas, bins = [], [], []
    point = {key: point_metrics(y, p) for key, p in arms.items()}
    for model in item['scores']:
        for name in CALIBRATIONS:
            key = (model, name)
            metrics = point[key]
            brier_low, brier_high, valid = _interval(draws[key]['Brier'])
            ece_low, ece_high, _ = _interval(draws[key]['ECE'])
            calibration.append({'Model': model, **head, 'Calibration': name,
                                'Fitted_on': 'v6 validation' if name != 'raw' else '', **metrics,
                                'Brier-CI-low': brier_low, 'Brier-CI-high': brier_high,
                                'ECE-CI-low': ece_low, 'ECE-CI-high': ece_high, **common,
                                'Valid-resamples': valid})
            frame = reliability_bins(y, arms[key])
            frame.insert(0, 'Calibration', name)
            frame.insert(0, 'Slice', item['slice'])
            frame.insert(0, 'Evaluation', item['evaluation'])
            frame.insert(0, 'Model', model)
            bins.append(frame)
        raw = (model, 'raw')
        for name in RECALIBRATIONS:
            key = (model, name)
            row = {'Model': model, **head, 'Calibration': name, 'n': point[key]['n'],
                   'n_positive': point[key]['n_positive']}
            valid = {}
            for metric in ('Brier', 'ECE'):
                low, high, valid[metric] = _interval(draws[key][metric] - draws[raw][metric])
                row.update({f'Raw-{metric}': point[raw][metric], f'Calibrated-{metric}': point[key][metric],
                            f'Delta-{metric}': point[key][metric] - point[raw][metric],
                            f'Delta-{metric}-CI-low': low, f'Delta-{metric}-CI-high': high,
                            f'Delta-{metric}-CI_excludes_0': _excludes_zero(low, high)})
            row.update({'Raw-Log_loss': point[raw]['Log_loss'], 'Calibrated-Log_loss': point[key]['Log_loss'],
                        'Delta-Log_loss': point[key]['Log_loss'] - point[raw]['Log_loss'],
                        'Raw-ROC-AUC': point[raw]['ROC-AUC'], 'Calibrated-ROC-AUC': point[key]['ROC-AUC'],
                        'Delta-ROC-AUC': point[key]['ROC-AUC'] - point[raw]['ROC-AUC'], **common,
                        'Valid-resamples-Brier': valid['Brier'], 'Valid-resamples-ECE': valid['ECE']})
            deltas.append(row)
    return pd.DataFrame(calibration), pd.DataFrame(deltas), pd.concat(bins, ignore_index=True), arms


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào v6
# ---------------------------------------------------------------------------------------------------------------

def load_export(export):
    """Hash metadata của export so với features_manifest.json; metadata validation/test (RecordId, Source, Class,
    _group), nhóm dataset của test."""
    export = Path(export)
    hashes = iap.check_export(export)
    metas = {}
    for split in SPLITS:
        meta = pd.read_csv(export / f'{split}_metadata.csv', usecols=['RecordId', 'Source', 'Class', '_group'],
                           dtype={'RecordId': str, 'Source': str}, keep_default_na=False)
        if meta.RecordId.duplicated().any() or not meta.Class.isin([0, 1]).all() or meta.Class.nunique() != 2:
            raise Refused(f'{export}/{split}_metadata.csv has duplicate RecordIds or does not hold both labels 0/1')
        if (meta._group.astype(str) == '').any():
            raise Refused(f'{export}/{split}_metadata.csv has rows without _group')
        metas[split] = meta.reset_index(drop=True)
    try:
        metas['test']['DatasetGroup'] = [da.dataset_group(s) for s in metas['test'].Source]
    except ValueError as exc:
        raise Refused(f'{export}/test_metadata.csv: {exc}') from None
    return hashes, metas


def check_aligned(record_ids, labels, meta, source):
    """RecordId (cả thứ tự) và nhãn phải đúng như metadata của export."""
    record_ids = pd.Series(np.asarray(record_ids, dtype=str))
    labels = np.asarray(labels)
    if len(record_ids) != len(meta) or not record_ids.equals(meta.RecordId.reset_index(drop=True).astype(str)):
        raise Refused(f'{source}: RecordIds are not aligned with the v6 export (order included)')
    if not np.array_equal(labels.astype(int), meta.Class.to_numpy(dtype=int)):
        raise Refused(f'{source}: labels differ from the v6 export labels')


def check_confusion(source, name, y, scores, threshold, stored):
    from evaluate import classification_metrics
    metrics = classification_metrics(y, scores, threshold)
    confusion = {k: int(metrics[k]) for k in CONFUSION}
    expected = stored[stored.Model == name]
    if len(expected) != 1:
        raise Refused(f'{source}/evaluation_results.csv has no single {name} row')
    expected = {k: int(expected[k].iat[0]) for k in CONFUSION}
    if confusion != expected:
        raise Refused(f'{name} of {source} at its threshold gives TN/FP/FN/TP {confusion}, but '
                      f'{source}/evaluation_results.csv records {expected}')
    print(f'  {source} {name}: TN/FP/FN/TP {list(confusion.values())} match evaluation_results.csv', flush=True)
    return confusion


def load_iap_run(run, models, metas):
    """et.check_iap_static (hash mọi artifact, chữ ký tiền xử lý, feature list), validation/test thẳng hàng với
    export, điểm predict_proba trên data_X_validation/data_X_test, TN/FP/FN/TP test ở ngưỡng run_manifest bằng
    evaluation_results.csv."""
    from evaluate import positive_scores
    run = Path(run)
    manifest = et.check_iap_static(run)
    missing = [m for m in models if m not in manifest['models']]
    if missing:
        raise Refused(f'{et.iap_manifest_path(run)} has no model(s) {missing}')
    if not (run / 'evaluation_results.csv').exists():
        raise Refused(f'{run / "evaluation_results.csv"} is missing')
    thresholds = et.read_iap_thresholds(manifest)
    stored = pd.read_csv(run / 'evaluation_results.csv')
    loaded = {name: et.load_iap_model(run, manifest['models'][name]) for name in models}
    scores = {name: {} for name in models}
    for split in SPLITS:
        meta = pd.read_csv(run / f'{split}_metadata.csv', usecols=['RecordId', 'Class'], dtype={'RecordId': str})
        y = np.load(run / f'data_y_{split}.npy', allow_pickle=False)
        check_aligned(meta.RecordId, meta.Class, metas[split], f'{run}/{split}_metadata.csv')
        check_aligned(meta.RecordId, y, metas[split], f'{run}/data_y_{split}.npy')
        X = np.load(run / f'data_X_{split}.npy', allow_pickle=False)
        if len(X) != len(meta):
            raise Refused(f'{run}/data_X_{split}.npy has {len(X)} rows, {split}_metadata.csv {len(meta)}')
        for name, model in loaded.items():
            scores[name][split] = positive_scores(model, X)
        del X
    out = {}
    y_test = metas['test'].Class.to_numpy(dtype=int)
    for name in models:
        confusion = check_confusion(run.as_posix(), name, y_test, scores[name]['test'], thresholds[name], stored)
        out[name] = {'threshold': thresholds[name], 'confusion': confusion,
                     **{split: {'p': scores[name][split]} for split in SPLITS}}
    record = {'path': run.as_posix(), **et.iap_pins(run), 'artifacts_sha256': manifest['artifacts'],
              'selected_model': manifest['selected_model'],
              'models': {name: {'file': manifest['models'][name]['file'], 'threshold': thresholds[name],
                                'confusion': out[name]['confusion']} for name in models}}
    return record, out


def _read_score_frame(path):
    return pd.read_csv(path, dtype={'RecordId': str}, float_precision='round_trip', keep_default_na=False)


def load_distilbert(run, metas):
    """Run 4a hoàn tất, chọn không dùng test; validation_scores.csv.gz/test_scores.csv.gz/evaluation_results.csv/
    validation_results.csv khớp outputs_sha256; dòng thẳng hàng với export; xác suất = expit(margin); ngưỡng chọn lại
    trên validation bằng ngưỡng đã ghi; TN/FP/FN/TP test bằng evaluation_results.csv."""
    from scipy.special import expit
    from evaluate import select_threshold
    import train as train_module
    run = Path(run)
    path = run / CONFIG
    if not path.exists():
        raise Refused(f'{path} is missing: not a DistilBERT baseline run')
    state = load_json(path)
    config = state.get('config') or {}
    if state.get('status') != 'complete' or config.get('kind') != 'distilbert_baseline' or \
            state.get('test_used_for_selection') is not False:
        raise Refused(f'{path} is not a complete DistilBERT baseline run selected without test data')
    outputs = state.get('outputs_sha256') or {}
    for name in ('validation_scores.csv.gz', 'test_scores.csv.gz', 'evaluation_results.csv',
                 'validation_results.csv'):
        file = run / name
        if outputs.get(name) is None or not file.exists() or file_sha256(file) != outputs[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    try:
        threshold = float(state['threshold']['threshold'])
        epoch = int(state['selected_epoch'])
    except (KeyError, TypeError, ValueError):
        raise Refused(f'{path} has no selected epoch or validation threshold') from None
    if not 0.0 <= threshold <= 1.0:
        raise Refused(f'{path} has a validation threshold outside [0, 1]')
    label = dx.MODEL_LABEL
    scores = {}
    for split in SPLITS:
        file = run / f'{split}_scores.csv.gz'
        frame = _read_score_frame(file)
        if label not in frame.columns or f'{label}_margin' not in frame.columns:
            raise Refused(f'{file} has no {label}/{label}_margin columns')
        check_aligned(frame.RecordId, frame.Class, metas[split], str(file))
        p = frame[label].to_numpy(dtype=np.float64)
        z = frame[f'{label}_margin'].to_numpy(dtype=np.float64)
        if not (np.isfinite(p).all() and np.isfinite(z).all()):
            raise Refused(f'{file} has non-finite scores')
        if np.max(np.abs(expit(z) - p)) > DISTILBERT_PROBABILITY_TOLERANCE:
            raise Refused(f'{file}: {label} is not expit({label}_margin)')
        scores[split] = {'p': p, 'z': z}
    decision = select_threshold(metas['validation'].Class.to_numpy(dtype=int), scores['validation']['p'],
                                train_module.MIN_VALIDATION_PRECISION)
    if float(decision['threshold']) != threshold:
        raise Refused(f'{run}/validation_scores.csv.gz gives validation threshold {decision["threshold"]}, but {path} '
                      f'records {threshold}: not the selected epoch\'s validation scores')
    stored = pd.read_csv(run / 'evaluation_results.csv')
    confusion = check_confusion(run.as_posix(), label, metas['test'].Class.to_numpy(dtype=int), scores['test']['p'],
                                threshold, stored)
    record = {'path': run.as_posix(), 'run_config_sha256': file_sha256(path), 'selected_epoch': epoch,
              'threshold': threshold, 'confusion': confusion,
              'outputs_sha256': {n: outputs[n] for n in ('validation_scores.csv.gz', 'test_scores.csv.gz',
                                                          'evaluation_results.csv', 'validation_results.csv')}}
    return record, {'threshold': threshold, 'confusion': confusion, **scores}


def load_ephishgen(run, metas, export_hashes, model='MLP'):
    """Run 1b hoàn tất trên cùng export; validation_results/evaluation_results/test_scores.csv.gz khớp outputs_sha256;
    scores/<model>.npz khớp sidecar; điểm test npz = cột test_scores.csv.gz (thẳng hàng RecordId/nhãn export);
    ngưỡng chọn lại trên validation npz bằng ngưỡng validation_results.csv; TN/FP/FN/TP test bằng
    evaluation_results.csv."""
    from evaluate import select_threshold
    import train as train_module
    run = Path(run)
    path = run / 'manifest.json'
    if not path.exists():
        raise Refused(f'{path} is missing: not an E-PhishGen IAP-split run')
    manifest = load_json(path)
    if manifest.get('status') != 'complete':
        raise Refused(f'{path} does not say status complete')
    if (manifest.get('config') or {}).get('export_sha256') != export_hashes:
        raise Refused(f'{run} was run on a different export')
    outputs = manifest.get('outputs_sha256') or {}
    names = ('validation_results.csv', 'evaluation_results.csv', 'test_scores.csv.gz')
    for name in names:
        file = run / name
        if outputs.get(name) is None or not file.exists() or file_sha256(file) != outputs[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    npz, sidecar = run / 'scores' / f'{model}.npz', run / 'scores' / f'{model}.json'
    if not sidecar.exists() or not npz.exists() or file_sha256(npz) != load_json(sidecar).get('sha256'):
        raise Refused(f'{npz} does not match the hash recorded in {sidecar}')
    with np.load(npz, allow_pickle=False) as archive:
        arrays = {split: np.asarray(archive[f'{split}_scores'], dtype=np.float64) for split in SPLITS}
    for split in SPLITS:
        if len(arrays[split]) != len(metas[split]) or not np.isfinite(arrays[split]).all():
            raise Refused(f'{npz} {split}_scores are not aligned with the v6 export (length or non-finite values)')
    frame = _read_score_frame(run / 'test_scores.csv.gz')
    if model not in frame.columns:
        raise Refused(f'{run}/test_scores.csv.gz has no {model} column')
    check_aligned(frame.RecordId, frame.Class, metas['test'], f'{run}/test_scores.csv.gz')
    if not np.array_equal(frame[model].to_numpy(dtype=np.float64), arrays['test']):
        raise Refused(f'{npz} test_scores differ from the {model} column of {run}/test_scores.csv.gz')
    validation = pd.read_csv(run / 'validation_results.csv', float_precision='round_trip')
    row = validation[validation.Model == model]
    if len(row) != 1:
        raise Refused(f'{run}/validation_results.csv has no single {model} row')
    threshold = float(row.threshold.iat[0])
    decision = select_threshold(metas['validation'].Class.to_numpy(dtype=int), arrays['validation'],
                                train_module.MIN_VALIDATION_PRECISION)
    if float(decision['threshold']) != threshold:
        raise Refused(f'{npz} validation_scores give threshold {decision["threshold"]}, but '
                      f'{run}/validation_results.csv records {threshold}: not aligned with the v6 validation labels')
    stored = pd.read_csv(run / 'evaluation_results.csv')
    confusion = check_confusion(run.as_posix(), model, metas['test'].Class.to_numpy(dtype=int), arrays['test'],
                                threshold, stored)
    record = {'path': run.as_posix(), 'manifest_sha256': file_sha256(path), 'model': model, 'threshold': threshold,
              'confusion': confusion, 'scores_npz_sha256': file_sha256(npz),
              'outputs_sha256': {n: outputs[n] for n in names}}
    return record, {'threshold': threshold, 'confusion': confusion,
                    **{split: {'p': arrays[split]} for split in SPLITS}}


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào 3a/3b
# ---------------------------------------------------------------------------------------------------------------

def check_manifest_run(run, spec, iap_run, expected_thresholds):
    """Run 3a/3b của external_test/phishfuzzer_test: gi.check_external_run (hoàn tất, đúng tập, MLP chính,
    scores.csv.gz/results.csv khớp outputs_sha256), chấm đúng run IAP này, ngưỡng manifest = ngưỡng nguồn."""
    record = gi.check_external_run(run, spec)
    manifest = load_json(Path(run) / 'manifest.json')
    if (manifest.get('config') or {}).get('iap_run_sha256') != et.iap_pins(iap_run):
        raise Refused(f'{run}/manifest.json was not scored with the IAP run {iap_run} (iap_run_sha256 differs)')
    for (detector, model), threshold in expected_thresholds.items():
        recorded = ((manifest.get('thresholds') or {}).get(detector) or {}).get(model)
        if recorded is None or float(recorded) != float(threshold):
            raise Refused(f'{run}/manifest.json {detector} {model} threshold {recorded} differs from its source '
                          f'run ({threshold})')
    record['kept_rows'] = int((manifest.get('overlap') or {}).get('kept', -1))
    return record


def check_distilbert_external(run, distilbert_run, frozen_runs, threshold):
    """Run DistilBERT ngoài hoàn tất, dựa trên đúng run 4a và đúng run 3a/3b đóng băng; scores.csv.gz/results.csv
    của mỗi tập khớp outputs_sha256 của run_config.json."""
    run = Path(run)
    path = run / CONFIG
    if not path.exists():
        raise Refused(f'{path} is missing: not a DistilBERT external-test run')
    state = load_json(path)
    config = state.get('config') or {}
    if state.get('status') != 'complete' or config.get('kind') != dx.KIND:
        raise Refused(f'{path} is not a complete DistilBERT external-test run')
    distil = config.get('distilbert_run') or {}
    if distil.get('run_config_sha256') != file_sha256(Path(distilbert_run) / CONFIG) or \
            float(distil.get('threshold', float('nan'))) != float(threshold):
        raise Refused(f'{path} was not scored with the DistilBERT run {distilbert_run}')
    outputs = state.get('outputs_sha256') or {}
    record = {'path': run.as_posix(), 'run_config_sha256': file_sha256(path), 'outputs_sha256': {}}
    for name, frozen in frozen_runs.items():
        dataset = (config.get('datasets') or {}).get(name) or {}
        if dataset.get('manifest_sha256') != file_sha256(Path(frozen) / 'manifest.json'):
            raise Refused(f'{path}: {name} was not built from the external run {frozen}')
        for file in ('scores.csv.gz', 'results.csv'):
            key = f'{name}/{file}'
            target = run / name / file
            if outputs.get(key) is None or not target.exists() or file_sha256(target) != outputs[key]:
                raise Refused(f'{target} does not match the hash recorded in {path}')
            record['outputs_sha256'][key] = outputs[key]
    return record


def read_primary(run, spec, score_columns):
    """Các dòng của biến thể chính trong scores.csv.gz, sắp theo cột dòng; điểm phải hữu hạn."""
    run = Path(run)
    frame = pd.read_csv(run / 'scores.csv.gz', usecols=spec.columns + list(score_columns), dtype=spec.dtypes,
                        keep_default_na=False, float_precision='round_trip')
    part = frame[(frame[spec.axis] == spec.primary[0]) & (frame.header == spec.primary[1])]
    part = part.sort_values(spec.row_column, kind='mergesort').reset_index(drop=True)
    if not len(part) or part[spec.row_column].duplicated().any():
        raise Refused(f'{run}/scores.csv.gz has no rows or duplicate rows for the primary variant {spec.primary}')
    for column in score_columns:
        values = pd.to_numeric(part[column], errors='coerce').to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise Refused(f'{run}/scores.csv.gz has non-finite {column} scores in the primary variant')
        part[column] = values
    return part


def load_external(spec, runs, sources, iap_records):
    """Một tập ngoài (3a hoặc 3b): kiểm ba run (đóng băng, tăng cường, DistilBERT), cùng dòng giữ lại và nhãn giữa các
    detector, mỗi điểm tái tạo đúng ô results.csv của run đó; trả về (bản ghi, [lát]) với lát = {slice, y, units,
    scores {model: {'p', 'z'}}}."""
    frozen_threshold = {('IAP', m): iap_records['iap']['models'][m]['threshold'] for m in IAP_MODELS['iap']}
    frozen_threshold[('EPhishGen', 'MLP')] = sources['ephishgen']['threshold']
    record = {'frozen': check_manifest_run(runs['frozen'], spec, iap_records['iap']['path'], frozen_threshold),
              'augment': check_manifest_run(runs['augment'], spec, iap_records['augment']['path'],
                                            {('IAP', 'MLP'): iap_records['augment']['models']['MLP']['threshold']})}
    columns = {'frozen': [m['column'] for m in MODELS if m['external'] == 'frozen'],
               'augment': ['IAP:MLP'],
               'distilbert': [dx.MODEL_LABEL, f'{dx.MODEL_LABEL}_margin']}
    folders = {'frozen': Path(runs['frozen']), 'augment': Path(runs['augment']),
               'distilbert': Path(runs['distilbert']) / spec.name}
    parts = {arm: read_primary(folders[arm], spec, columns[arm]) for arm in folders}
    for arm in ('frozen', 'augment'):
        if len(parts[arm]) != record[arm]['kept_rows']:
            raise Refused(f'{folders[arm]}: {len(parts[arm])} primary rows, manifest keeps {record[arm]["kept_rows"]}')
    for arm in ('augment', 'distilbert'):
        if not parts[arm][spec.columns].equals(parts['frozen'][spec.columns]):
            raise Refused(f'{spec.name}: {folders[arm]}/scores.csv.gz keeps different rows or labels than '
                          f'{folders["frozen"]}/scores.csv.gz (primary variant)')
    distil = parts['distilbert']
    from scipy.special import expit
    if np.max(np.abs(expit(distil[f'{dx.MODEL_LABEL}_margin'].to_numpy()) -
                     distil[dx.MODEL_LABEL].to_numpy())) > DISTILBERT_PROBABILITY_TOLERANCE:
        raise Refused(f'{folders["distilbert"]}/scores.csv.gz: {dx.MODEL_LABEL} is not expit(margin)')
    results = {arm: pd.read_csv(folders[arm] / 'results.csv', float_precision='round_trip') for arm in folders}
    thresholds = {'IAP MLP': frozen_threshold[('IAP', 'MLP')], 'IAP XGBoost': frozen_threshold[('IAP', 'XGBoost')],
                  'Augmented MLP': iap_records['augment']['models']['MLP']['threshold'],
                  'DistilBERT': sources['distilbert']['threshold'],
                  'E-PhishGen MLP': sources['ephishgen']['threshold']}
    slices = []
    for name, mask, y, units in spec.data.paired_slices(parts['frozen']):
        scores = {}
        for model in MODELS:
            part = parts[model['external']]
            p = part[model['column']].to_numpy(dtype=np.float64)[mask]
            entry = {'p': p}
            if model['platt_input'] == 'margin':
                entry['z'] = part[f'{dx.MODEL_LABEL}_margin'].to_numpy(dtype=np.float64)[mask]
            dx.check_cell(results[model['external']], model['detector'], model['model'],
                          spec.cell(spec.primary, name), y, p, thresholds[model['key']],
                          f'{folders[model["external"]]}/results.csv')
            scores[model['key']] = entry
        slices.append({'evaluation': spec.name, 'slice': name, 'unit': spec.data.unit, 'y': np.asarray(y, dtype=int),
                       'units': np.asarray(units), 'scores': scores})
    record['kept_rows'] = int(len(parts['frozen']))
    return record, slices


def check_output(output, inputs):
    """Chỉ thư mục mới hoặc rỗng, không chồng lên đầu vào. Không tạo gì ở đây."""
    output = Path(output)
    try:
        et.refuse_overlapping_output(output, *inputs)
    except iap.ConfigMismatch as exc:
        raise Refused(str(exc)) from None
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise Refused(f'{output} exists and is not empty; use a new --output folder')


# ---------------------------------------------------------------------------------------------------------------
# Biểu đồ
# ---------------------------------------------------------------------------------------------------------------

def plot_reliability(path, evaluation, slice_name, bins_frame, calibration_frame):
    """Một PNG cho một lát: một ô mỗi model, đường raw/platt/isotonic (điểm trung bình × tỷ lệ dương của bin không
    rỗng) cạnh đường chéo."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(bins_frame.Model))
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 4.4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        ax.plot([0, 1], [0, 1], linestyle='--', color='#9c9c9c', linewidth=1, label='perfect')
        for name in CALIBRATIONS:
            part = bins_frame[(bins_frame.Model == model) & (bins_frame.Calibration == name) & (bins_frame.Count > 0)]
            row = calibration_frame[(calibration_frame.Model == model) & (calibration_frame.Calibration == name)]
            ece = float(row.ECE.iat[0]) if len(row) else float('nan')
            ax.plot(part.Mean_score, part.Positive_fraction, marker=SERIES_MARKERS[name], markersize=6,
                    linewidth=2, color=SERIES_COLORS[name], label=f'{name} (ECE {ece:.3f})')
        ax.set_title(model, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('mean score in bin')
        ax.grid(color='#e6e6e6', linewidth=0.6)
        ax.legend(fontsize=7, loc='lower right', frameon=False)
    axes[0][0].set_ylabel('positive fraction in bin')
    n = int(calibration_frame.n.iat[0]) if len(calibration_frame) else 0
    fig.suptitle(f'Reliability, {evaluation} / {slice_name} (n = {n}; calibrators fitted on v6 validation only)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def v6_slices(metas, sources):
    """Test v6: lát all rồi từng nhóm dataset (theo thứ tự dataset_ablation.GROUPS); đơn vị bootstrap _group."""
    test = metas['test']
    y = test.Class.to_numpy(dtype=int)
    scores = {}
    for model in MODELS:
        entry = sources[model['key']]['test']
        scores[model['key']] = {k: np.asarray(v) for k, v in entry.items()}
    groups = [g for g in da.GROUPS if (test.DatasetGroup == g).any()]
    groups += sorted(set(test.DatasetGroup) - set(groups))
    out = [{'evaluation': 'v6_test', 'slice': 'all', 'unit': 'test _group cluster', 'y': y,
            'units': test._group.to_numpy(), 'scores': scores}]
    for group in groups:
        mask = (test.DatasetGroup == group).to_numpy()
        out.append({'evaluation': 'v6_test', 'slice': group, 'unit': 'test _group cluster', 'y': y[mask],
                    'units': test._group.to_numpy()[mask],
                    'scores': {k: {kk: vv[mask] for kk, vv in v.items()} for k, v in scores.items()}})
    return out


def run(output, iap_run=DEFAULT_IAP_RUN, augment_run=DEFAULT_AUGMENT_RUN, distilbert_run=DEFAULT_DISTILBERT_RUN,
        tfidf_run=DEFAULT_TFIDF_RUN, export=DEFAULT_EXPORT, ephishllm_run=DEFAULT_EPHISHLLM_RUN,
        phishfuzzer_run=DEFAULT_PHISHFUZZER_RUN, external_augment=DEFAULT_EXTERNAL_AUGMENT,
        distilbert_external=DEFAULT_DISTILBERT_EXTERNAL, resamples=ba.BOOTSTRAP_RESAMPLES,
        bootstrap_seed=ba.BOOTSTRAP_SEED):
    """Chạy toàn bộ. Trả về mã thoát: 0 xong, 2 từ chối (không ghi gì)."""
    started = time.time()
    output = Path(output)
    external_augment = Path(external_augment)
    frozen_runs = {'ephishllm': Path(ephishllm_run), 'phishfuzzer': Path(phishfuzzer_run)}
    inputs = (iap_run, augment_run, distilbert_run, tfidf_run, export, *frozen_runs.values(), external_augment,
              distilbert_external)
    claimed = False
    try:
        if int(resamples) < 1:
            raise Refused('--resamples must be >= 1')
        check_output(output, inputs)
        print(f'Checking export {export}', flush=True)
        export_hashes, metas = load_export(export)
        iap_records, iap_scores = {}, {}
        for arm, folder in (('iap', iap_run), ('augment', augment_run)):
            print(f'Checking IAP run {folder}', flush=True)
            iap_records[arm], iap_scores[arm] = load_iap_run(folder, IAP_MODELS[arm], metas)
        print(f'Checking DistilBERT run {distilbert_run}', flush=True)
        distil_record, distil_scores = load_distilbert(distilbert_run, metas)
        print(f'Checking E-PhishGen run {tfidf_run}', flush=True)
        ephishgen_record, ephishgen_scores = load_ephishgen(tfidf_run, metas, export_hashes)
        sources = {'IAP MLP': iap_scores['iap']['MLP'], 'IAP XGBoost': iap_scores['iap']['XGBoost'],
                   'Augmented MLP': iap_scores['augment']['MLP'], 'DistilBERT': distil_scores,
                   'E-PhishGen MLP': ephishgen_scores}
        print(f'Checking DistilBERT external run {distilbert_external}', flush=True)
        distil_external = check_distilbert_external(distilbert_external, distilbert_run, frozen_runs,
                                                    distil_record['threshold'])
        external_records, external_slices = {}, []
        for spec in EXTERNAL_SPECS:
            print(f'Checking {spec.name} runs', flush=True)
            runs = {'frozen': frozen_runs[spec.name], 'augment': external_augment / spec.name,
                    'distilbert': distilbert_external}
            external_records[spec.name], slices = load_external(
                spec, runs, {'ephishgen': ephishgen_scores, 'distilbert': distil_scores}, iap_records)
            external_slices += slices

        print('Fitting Platt and isotonic calibrators on v6 validation', flush=True)
        y_validation = metas['validation'].Class.to_numpy(dtype=int)
        calibrators = {spec['key']: fit_calibrators(spec, sources[spec['key']]['validation'], y_validation)
                       for spec in MODELS}
        items = v6_slices(metas, sources) + external_slices
        tables = {'calibration': [], 'deltas': [], 'bins': []}
        for item in items:
            t0 = time.time()
            calibration, deltas, bins, _ = evaluate_slice(item, calibrators, int(resamples), int(bootstrap_seed))
            tables['calibration'].append(calibration)
            tables['deltas'].append(deltas)
            tables['bins'].append(bins)
            print(f'  {item["evaluation"]} / {item["slice"]}: n {len(item["y"])}, {time.time() - t0:.1f} s',
                  flush=True)
        calibration = pd.concat(tables['calibration'], ignore_index=True)
        deltas = pd.concat(tables['deltas'], ignore_index=True)
        bins = pd.concat(tables['bins'], ignore_index=True)

        config = {
            'kind': KIND, 'version': VERSION,
            'export': {'path': Path(export).as_posix(), 'sha256': export_hashes,
                       'validation_rows': int(len(metas['validation'])), 'test_rows': int(len(metas['test'])),
                       'test_clusters': int(metas['test']._group.nunique())},
            'iap_run': iap_records['iap'], 'augment_run': iap_records['augment'],
            'distilbert_run': distil_record, 'tfidf_run': ephishgen_record,
            'distilbert_external_run': distil_external, 'external_runs': external_records,
            'models': [{k: v for k, v in m.items()} for m in MODELS],
            'metrics': {'bins': N_BINS, 'binning': 'equal width on [0, 1], bin = min(floor(10 p), 9)',
                        'ece': 'sum over non-empty bins of n_b / n * |mean score - positive fraction|',
                        'log_loss_clip': [EPS, 1.0 - EPS], 'roc_auc': 'NaN when the slice holds one class'},
            'bootstrap': {'resamples': int(resamples), 'seed': int(bootstrap_seed),
                          'units': {'v6_test': 'test _group cluster', 'ephishllm': 'row',
                                    'phishfuzzer': 'Original_ID cluster on Phishing and Valid rows'},
                          'shared': 'one set of resamples per evaluation slice, shared by every model and calibration',
                          'metrics': ['Brier', 'ECE', 'Delta-Brier', 'Delta-ECE']},
            'code_sha256': code_hashes(), 'libraries': library_versions()}
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': git_commit(), 'caveats': CAVEATS,
                                    'fitted_on_test_or_external': False})
        save_csv(output / 'calibration.csv', calibration)
        save_csv(output / 'deltas.csv', deltas)
        save_csv(output / 'reliability_bins.csv', bins)
        save_json(output / 'calibrators.json', calibrators)
        plot_dir = output / PLOT_DIR
        plot_dir.mkdir()
        plots = []
        for item in items:
            if item['evaluation'] == 'v6_test' and item['slice'] != 'all':
                continue
            name = f'reliability_{item["evaluation"]}_{item["slice"]}.png'
            selector = lambda f: f[(f.Evaluation == item['evaluation']) & (f.Slice == item['slice'])]  # noqa: E731
            plot_reliability(plot_dir / name, item['evaluation'], item['slice'], selector(bins), selector(calibration))
            plots.append(f'{PLOT_DIR}/{name}')
        code_now = code_hashes()
        state = load_json(output / CONFIG)
        state.update({'status': 'complete', 'finished': time.ctime(), 'seconds': round(time.time() - started, 1),
                      'calibrators': calibrators, 'calibrators_sha256': file_sha256(output / 'calibrators.json'),
                      'outputs_sha256': {name: file_sha256(output / name) for name in OUTPUT_FILES + tuple(plots)},
                      'code_changed_during_run': sorted(f for f, h in code_now.items()
                                                        if h != config['code_sha256'][f])})
        save_json(output / CONFIG, state)
        print(f'Done: {output}', flush=True)
        return 0
    except REFUSALS as exc:
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        return 2
    except BaseException as exc:
        if claimed:
            try:
                state = load_json(output / CONFIG)
                state.update({'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
                save_json(output / CONFIG, state)
            except Exception:
                pass
        raise


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Hiệu chỉnh xác suất (reliability, Brier, ECE) trên test v6 và 3a/3b, '
                                                 'cùng Platt/isotonic fit trên validation v6 (xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_calibration')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đóng băng (chỉ đọc)')
    parser.add_argument('--augment-run', type=Path, default=DEFAULT_AUGMENT_RUN, help='Run IAP tăng cường (chỉ đọc)')
    parser.add_argument('--distilbert-run', type=Path, default=DEFAULT_DISTILBERT_RUN, help='Run 4a (chỉ đọc)')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run E-PhishGen 1b (chỉ đọc)')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Export v6 (chỉ đọc)')
    parser.add_argument('--ephishllm-run', type=Path, default=DEFAULT_EPHISHLLM_RUN, help='Run 3a đóng băng (chỉ đọc)')
    parser.add_argument('--phishfuzzer-run', type=Path, default=DEFAULT_PHISHFUZZER_RUN,
                        help='Run 3b đóng băng (chỉ đọc)')
    parser.add_argument('--external-augment', type=Path, default=DEFAULT_EXTERNAL_AUGMENT,
                        help='Thư mục chứa ephishllm/ và phishfuzzer/ của run tăng cường (chỉ đọc)')
    parser.add_argument('--distilbert-external', type=Path, default=DEFAULT_DISTILBERT_EXTERNAL,
                        help='Run DistilBERT trên tập ngoài (chỉ đọc)')
    parser.add_argument('--resamples', type=iap.positive_int, default=ba.BOOTSTRAP_RESAMPLES,
                        help='Số lần bốc lại bootstrap, mặc định 1000')
    args = parser.parse_args(argv)
    return run(args.output, args.iap_run, args.augment_run, args.distilbert_run, args.tfidf_run, args.export,
               args.ephishllm_run, args.phishfuzzer_run, args.external_augment, args.distilbert_external,
               resamples=args.resamples)


if __name__ == '__main__':
    sys.exit(main())
