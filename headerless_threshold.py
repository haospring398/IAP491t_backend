"""Ngưỡng validation thứ hai cho email không có header From trên model IAP tăng cường, chấm một lần trên test v6, các
bản test đã biến đổi và 3a/3b.

Spec: _bmad-output/implementation-artifacts/spec-headerless-threshold.md (phương án B, quyết định 2026-12-04).

Quy tắc định tuyến (cố định trước khi chấm): email không có header ⇔ hdr_from_header_count == 0 (feature của
preprocess, giá trị thô chưa scale). Email có header From giữ ngưỡng 1 (ngưỡng run_manifest của MLP trong run tăng
cường); email không có dùng ngưỡng 2. Quy tắc áp cho mọi email, kể cả các dòng v6 vốn đã không có From.

Ngưỡng 2: đọc lại email thô của validation v6 (ephishgen_iap.iter_split_raw, khoá dedup phải khớp), kiểm môi trường
trên 1.000 dòng chưa biến đổi (như augment_training build-export), bỏ header bằng
augment_training.transform_email(raw, 'strip_headers'), trích lại feature, vector hoá bằng run tăng cường, rồi
evaluate.select_threshold (recall lớn nhất với precision >= 0,9; không đạt thì F2) trên các dòng của bản sao validation
mà quy tắc chuyển sang ngưỡng 2. Không train lại; không chọn gì trên test, bản test biến đổi hay 3a/3b.

So sánh (MLP): tăng cường hai ngưỡng − tăng cường một ngưỡng (chính) và hai ngưỡng − MLP IAP đóng băng ở ngưỡng của nó
(phụ, chỉ nơi điểm của nó đã có: test v6 qua data_X_test, 3a/3b qua scores.csv.gz). ΔRecall, ΔFPR, ΔPrecision với
khoảng 95% từ 1.000 lần bootstrap cụm seed 0 (v6: _group của test; 3a: dòng; 3b: Original_ID trên Phishing ∪ Valid),
McNemar chính xác; ROC-AUC/AP không đổi theo ngưỡng, được lặp lại thành cột New-/Baseline- trên mỗi dòng so sánh
(không có khoảng).

    .venv311/Scripts/python.exe headerless_threshold.py --output runs/<YYYY-MM-DD>_headerless_threshold \\
        [--augment-run runs/2026-12-03_augment_train] [--augment-export runs/2026-12-03_augment_export_r2] \\
        [--external-augment runs/2026-12-03_external_test_augment] [--iap-run runs/2026-11-08_baseline_v6_local] \\
        [--ephishllm-run runs/2026-11-25_external_test/ephishllm] \\
        [--phishfuzzer-run runs/2026-12-01_external_test/phishfuzzer] [--workers N]

Tự chạy lại dưới PYTHONHASHSEED=0, chỉ ghi vào thư mục mới hoặc rỗng, và từ chối (exit 2) trước khi ghi khi đầu vào
không khớp (đọc lại lỗi chỉ ghi reread_failures.csv).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import augment_training as at
import block_ablation as ba
import ephishgen_iap as iap
import external_test as et

BASE_DIR = Path(__file__).resolve().parent
VERSION = 1  # Tăng khi đổi quy tắc định tuyến/cách chọn ngưỡng/cách so sánh.
CONFIG = 'run_config.json'
KIND = 'headerless_threshold'
DEFAULT_AUGMENT_RUN = Path('runs/2026-12-03_augment_train')
DEFAULT_AUGMENT_EXPORT = Path('runs/2026-12-03_augment_export_r2')
DEFAULT_EXTERNAL_AUGMENT = Path('runs/2026-12-03_external_test_augment')
DEFAULT_IAP_RUN = at.DEFAULT_IAP_RUN
DEFAULT_EPHISHLLM_RUN = at.DEFAULT_EPHISHLLM_RUN
DEFAULT_PHISHFUZZER_RUN = at.DEFAULT_PHISHFUZZER_RUN
# Script này cộng mọi module dự án mà augment_training.py đã ghim (gồm cả chính nó).
CODE_FILES = ('headerless_threshold.py',) + tuple(at.CODE_FILES)

MODEL = at.PRIMARY_MODEL  # MLP
ROUTE_FEATURE = 'hdr_from_header_count'
VALIDATION_TRANSFORM = 'strip_headers'
MIN_PRECISION = 0.90
ROUTE_RULE = {
    'feature': ROUTE_FEATURE,
    'rule': 'header-less (threshold 2) iff hdr_from_header_count == 0 (raw, unscaled preprocess feature); every other '
            'row keeps threshold 1 (the run_manifest threshold of the augmented MLP)',
    'applies_to': 'every email, including v6 rows that already lack a From header',
    'source_v6': 'features_<split>.npy of the export (raw) or test_transformed/<transform>/features.npy',
    'source_external': 'pipeline_cache._process (features stage) on the .eml bytes stored in emails.zip',
    'fixed_before_scoring': True}
THRESHOLD2_RULE = ('evaluate.select_threshold(y, scores, min_precision=0.90) (maximum recall subject to precision >= '
                   '0.9, else best F2 with precision_target_met false) on the rows of the header-stripped v6 '
                   'validation copy that the route rule sends to threshold 2; chosen before any transformed-test or '
                   'external evaluation, never on test, transformed test copies or 3a/3b')
CONTRAST_METRICS = ('Recall', 'FPR', 'Precision')
RANKING_METRICS = ('ROC-AUC', 'Average-Precision')
SINGLE, TWO, FROZEN = 'augmented_single', 'augmented_two', 'frozen'
COMPARISONS = (('two_minus_single', TWO, SINGLE), ('two_minus_frozen', TWO, FROZEN))
OUTPUTS = ('thresholds.json', 'validation_copy.csv', 'routes.csv', 'in_distribution.csv', 'transformed_test.csv',
           'external_contrasts.csv')
CAVEATS = [
    'Threshold 2 was chosen once on a header-stripped copy of v6 validation (augment_training strip_headers); nothing '
    'was chosen or changed after seeing v6 test, the transformed test copies or 3a/3b.',
    'The route rule applies to every email: v6 rows that already lack a From header (mostly Enron.csv, Ling.csv, '
    'EPVME) also use threshold 2, so their v6 labels can change; rows with a From header keep their single-threshold '
    'label by construction.',
    'ROC-AUC and AP do not depend on thresholds: the two augmented arms share them; they are repeated as New-/Baseline- '
    'columns on each contrast row (unchanged by thresholds), without a contrast.',
    'Transformed v6 test copies are in-distribution sources with evidence removed, not external evidence.',
    'Cluster bootstrap: v6 test and its copies resample test _group clusters; 3a resamples rows; 3b resamples '
    'Original_ID clusters on Phishing and Valid rows only; the same weights are shared by every arm of a cell. No '
    'multiple-comparison correction.',
    'The frozen IAP run was trained without a recorded PYTHONHASHSEED; its scores are those stored in its own runs '
    '(data_X_test, 3a/3b scores.csv.gz) and are used at its own run_manifest threshold.',
    'One training seed for both runs; no seed spread was measured.',
    'Do not put these numbers in a table with numbers copied from a paper.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): không ghi kết quả nào."""


REFUSALS = (Refused,) + tuple(at.REFUSALS)
file_sha256 = iap.file_sha256
save_json = iap.save_json
save_csv = iap.save_csv
load_json = at.load_json


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def route_index(feature_names=None):
    """Chỉ số cột hdr_from_header_count trong danh sách feature thô của export (mặc định BASELINE_FEATURE_NAMES)."""
    if feature_names is None:
        from preprocess import BASELINE_FEATURE_NAMES
        feature_names = BASELINE_FEATURE_NAMES
    names = list(feature_names)
    if names.count(ROUTE_FEATURE) != 1:
        raise Refused(f'the feature list does not hold exactly one {ROUTE_FEATURE} column')
    return names.index(ROUTE_FEATURE)


def headerless_mask(features, index):
    """True ⇔ hdr_from_header_count == 0 (feature thô)."""
    values = np.asarray(features)[:, index]
    if not np.isfinite(values).all():
        raise Refused(f'{ROUTE_FEATURE} has non-finite values')
    return values == 0


# ---------------------------------------------------------------------------------------------------------------
# Quyết định hai ngưỡng và số liệu cặp
# ---------------------------------------------------------------------------------------------------------------

def single_labels(scores, threshold):
    return np.asarray(scores, dtype=float) >= float(threshold)


def two_threshold_labels(scores, headerless, threshold1, threshold2):
    """Nhãn dự đoán: dòng không có header From dùng ngưỡng 2, mọi dòng khác ngưỡng 1 (nên giữ đúng nhãn của nhánh một
    ngưỡng theo cách dựng)."""
    scores = np.asarray(scores, dtype=float)
    headerless = np.asarray(headerless, dtype=bool)
    if scores.shape != headerless.shape:
        raise ValueError('scores and route mask are not aligned')
    return np.where(headerless, scores >= float(threshold2), scores >= float(threshold1))


def choose_threshold2(y, scores, headerless, min_precision=MIN_PRECISION):
    """evaluate.select_threshold trên các dòng validation được chuyển sang ngưỡng 2."""
    from evaluate import select_threshold
    y = np.asarray(y, dtype=int)
    headerless = np.asarray(headerless, dtype=bool)
    chosen_y = y[headerless]
    if set(np.unique(chosen_y)) != {0, 1}:
        raise Refused(f'the validation rows routed to threshold 2 ({int(headerless.sum())}) do not hold both classes; '
                      'threshold 2 cannot be selected')
    decision = select_threshold(chosen_y, np.asarray(scores, dtype=float)[headerless], min_precision)
    decision.update({'validation_rows': int(headerless.sum()), 'validation_positive': int(chosen_y.sum()),
                     'validation_legitimate': int((chosen_y == 0).sum())})
    return decision


def route_counts(y, headerless):
    y = np.asarray(y, dtype=int)
    h = np.asarray(headerless, dtype=bool)
    return {'n': int(len(y)), 'n_threshold1': int((~h).sum()), 'n_threshold2': int(h.sum()),
            'threshold1_legitimate': int((~h & (y == 0)).sum()), 'threshold1_positive': int((~h & (y == 1)).sum()),
            'threshold2_legitimate': int((h & (y == 0)).sum()), 'threshold2_positive': int((h & (y == 1)).sum())}


class LabelArm:
    """Recall, FPR, Precision của nhãn dự đoán cố định với trọng số mỗi dòng (bootstrap cụm)."""

    def __init__(self, y, predicted):
        y = np.asarray(y, dtype=int)
        predicted = np.asarray(predicted, dtype=bool)
        self.positive = (y == 1).astype(np.float64)
        self.negative = (y == 0).astype(np.float64)
        self.true_positive = (predicted & (y == 1)).astype(np.float64)
        self.false_positive = (predicted & (y == 0)).astype(np.float64)

    def metrics(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        positives, negatives = weights @ self.positive, weights @ self.negative
        tp, fp = weights @ self.true_positive, weights @ self.false_positive
        nan = float('nan')
        return {'Recall': float(tp / positives) if positives > 0 else nan,
                'FPR': float(fp / negatives) if negatives > 0 else nan,
                'Precision': float(tp / (tp + fp)) if tp + fp > 0 else nan}


def ranking(y, scores):
    """ROC-AUC và AP (không phụ thuộc ngưỡng); NaN khi thiếu một lớp."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=int)
    if not ((y == 1).any() and (y == 0).any()):
        return {'ROC-AUC': float('nan'), 'Average-Precision': float('nan')}
    scores = np.asarray(scores, dtype=float)
    return {'ROC-AUC': float(roc_auc_score(y, scores)), 'Average-Precision': float(average_precision_score(y, scores))}


def contrast_rows(y, units, arms, comparisons=COMPARISONS, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """arms: {tên: (điểm, nhãn dự đoán, mô tả ngưỡng)}. Mỗi so sánh (tên, arm mới, arm gốc) có mặt cả hai arm:
    mới − gốc cho Recall/FPR/Precision, khoảng 95% từ bootstrap cụm units (cùng các lần bốc cho mọi arm, rng mới
    seed), McNemar chính xác trên các dòng mà đúng một arm đúng; ROC-AUC/AP của từng arm lặp lại thành cột
    New-/Baseline- trên mỗi dòng (không đổi theo ngưỡng, không có khoảng)."""
    y = np.asarray(y, dtype=int)
    codes, uniques = pd.factorize(pd.Series(np.asarray(units)))
    clusters = len(uniques)
    pairs = [c for c in comparisons if c[1] in arms and c[2] in arms]
    keys = list(dict.fromkeys(k for _, new, old in pairs for k in (new, old)))
    weighted = {k: LabelArm(y, arms[k][1]) for k in keys}
    draws = {k: {m: np.empty(resamples) for m in CONTRAST_METRICS} for k in keys}
    rng = np.random.default_rng(seed)
    for index in range(resamples):
        weights = ba.cluster_weights(codes, clusters, rng)
        for k in keys:
            values = weighted[k].metrics(weights)
            for m in CONTRAST_METRICS:
                draws[k][m][index] = values[m]
    full = {k: weighted[k].metrics(np.ones(len(y))) for k in keys}
    ranks = {k: ranking(y, arms[k][0]) for k in keys}
    rows = []
    for comparison, new, old in pairs:
        correct_new = np.asarray(arms[new][1], dtype=bool) == (y == 1)
        correct_old = np.asarray(arms[old][1], dtype=bool) == (y == 1)
        new_only, old_only = int(np.sum(correct_new & ~correct_old)), int(np.sum(~correct_new & correct_old))
        p_value = ba.mcnemar_exact(new_only, old_only)
        for m in CONTRAST_METRICS:
            low, high, valid = at._interval(draws[new][m] - draws[old][m])
            rows.append({'Comparison': comparison, 'New-arm': new, 'Baseline-arm': old, 'Metric': m,
                         'New-value': full[new][m], 'Baseline-value': full[old][m],
                         'Delta': full[new][m] - full[old][m], 'CI-low': low, 'CI-high': high,
                         'CI_excludes_0': bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0)),
                         'New-threshold': arms[new][2], 'Baseline-threshold': arms[old][2],
                         'New-ROC-AUC': ranks[new]['ROC-AUC'], 'New-AP': ranks[new]['Average-Precision'],
                         'Baseline-ROC-AUC': ranks[old]['ROC-AUC'], 'Baseline-AP': ranks[old]['Average-Precision'],
                         'n': int(len(y)), 'n_legitimate': int((y == 0).sum()), 'n_phishing': int((y == 1).sum()),
                         'Clusters': int(clusters), 'Bootstrap-resamples': int(resamples), 'Bootstrap-seed': int(seed),
                         'Valid-resamples': valid, 'Disagreements': new_only + old_only, 'New-only-correct': new_only,
                         'Baseline-only-correct': old_only, 'McNemar-p': p_value})
    return rows


def build_arms(scores, headerless, threshold1, threshold2, frozen=None):
    """{arm: (điểm, nhãn, mô tả ngưỡng)}; frozen = (điểm, ngưỡng) của MLP đóng băng hoặc None."""
    arms = {SINGLE: (scores, single_labels(scores, threshold1), f'{threshold1!r}'),
            TWO: (scores, two_threshold_labels(scores, headerless, threshold1, threshold2),
                  f'{threshold1!r} with From / {threshold2!r} without')}
    if frozen is not None:
        arms[FROZEN] = (frozen[0], single_labels(*frozen), f'{float(frozen[1])!r}')
    return arms


# ---------------------------------------------------------------------------------------------------------------
# Bản sao validation bỏ header
# ---------------------------------------------------------------------------------------------------------------

def build_validation_copy(output, meta, features, texts, workers, gate_size=at.GATE_SAMPLE):
    """Đọc lại validation, kiểm môi trường trên gate_size dòng chưa biến đổi, bỏ header từng dòng và trích lại.
    Đọc lại lỗi: chỉ ghi reread_failures.csv rồi Refused. Trả về (feature, text, changed, lỗi, bản ghi gate)."""
    n = len(meta)
    gate = at.gate_indices(n, gate_size)
    gate_set = set(int(i) for i in gate)
    failures, gate_failures, gate_diffs, results = [], [], [], {}

    def on_result(i, result, read_error):
        problem = at._row_problem(result, read_error)
        if problem is not None:
            failures.append(at._failure('validation', meta, i, problem))
            return False
        if result['gate'] is not None:
            text, vector, error = result['gate']
            diff = None if error is not None else float(np.max(np.abs(vector.astype(np.float64) -
                                                                      features[i].astype(np.float64))))
            gate_diffs.append(diff)
            if error is not None or text != texts[i] or diff > at.GATE_ATOL:
                gate_failures.append({'RecordId': meta.RecordId.iat[i], 'error': error,
                                      'text_equal': None if error else text == texts[i], 'max_abs_diff': diff})
                return True  # sai môi trường: dừng ngay, không ghi gì
        results[i] = result['results'][VALIDATION_TRANSFORM]
        return False

    print(f'validation: re-reading {n} raw emails ({VALIDATION_TRANSFORM}, {len(gate)} gate rows)', flush=True)
    handled, stopped = at.process_split(meta, lambda i: ((VALIDATION_TRANSFORM,), i in gate_set), workers, on_result,
                                        'validation')
    if gate_failures:
        first = gate_failures[0]
        raise Refused(f'environment mismatch: re-extracting untransformed validation row {first["RecordId"]} with '
                      f'pipeline_cache._process does not reproduce the export ({first}); run with .venv311 (Python '
                      '3.11.16 with strict email.utils.getaddresses), the environment the v6 export was reproduced '
                      'with. Nothing was written.')
    if not stopped and handled != n:
        raise RuntimeError(f'validation: handled {handled} of {n} rows')
    if failures:
        frame = pd.DataFrame(failures, columns=['Split', 'RecordId', 'Location', 'reason'])
        Path(output).mkdir(parents=True, exist_ok=True)
        save_csv(Path(output) / 'reread_failures.csv', frame)
        counts = frame.reason.str.replace(r' \(.*', '', regex=True).value_counts().to_dict()
        hint = ('' if iap.getaddresses_is_strict() or 'dedup key mismatch' not in counts else
                ' This Python lacks strict email.utils.getaddresses; run with .venv311 (Python 3.11.16).')
        raise Refused(f'{len(frame)} validation row(s) could not be re-read or have a different dedup key '
                      f'({counts}); listed in {Path(output) / "reread_failures.csv"}.{hint}')
    checked = sum(1 for d in gate_diffs if d is not None)
    if checked != len(gate) or len(results) != n:
        raise RuntimeError(f'validation: gate checked {checked} of {len(gate)}, {len(results)} of {n} rows have a '
                           'result')
    copy = np.array(features, copy=True)
    copy_texts = list(texts)
    changed = np.zeros(n, dtype=bool)
    errors = [''] * n
    for i, (flag, text, vector, error) in results.items():
        if flag:
            copy[i], copy_texts[i], changed[i] = vector, text, True
        elif error is not None:
            errors[i] = error  # biến đổi/trích lỗi: giữ dòng gốc và liệt kê
    gate_record = {'sample': int(len(gate)), 'seed': at.GATE_SEED, 'atol': at.GATE_ATOL, 'checked': int(checked),
                   'max_abs_diff': float(max(gate_diffs)) if gate_diffs else None,
                   'rule': 'np.random.default_rng(0).choice(n_validation, size, replace=False); original raw bytes '
                           're-extracted with pipeline_cache._process; clean text equal and the 134 features within '
                           'atol of the export'}
    return copy, copy_texts, changed, errors, gate_record


# ---------------------------------------------------------------------------------------------------------------
# Định tuyến email 3a/3b từ emails.zip
# ---------------------------------------------------------------------------------------------------------------

def _from_header_batch(raws):
    """[(hdr_from_header_count, lỗi)] qua pipeline_cache._process trên byte .eml (như at.extract)."""
    index = route_index()
    out = []
    for raw in raws:
        _, vector, error = at.extract(raw)
        out.append((None, error) if error is not None else (float(vector[index]), None))
    return out


def check_emails_zip(runs, name):
    """emails.zip của hai run 3a/3b phải có trong outputs_sha256, cùng hash, và file khớp hash."""
    digests = {}
    for arm, run in runs.items():
        manifest = load_json(Path(run) / 'manifest.json')
        expected = (manifest.get('outputs_sha256') or {}).get('emails.zip')
        path = Path(run) / 'emails.zip'
        if expected is None or not path.exists() or file_sha256(path) != expected:
            raise Refused(f'{path} is missing or does not match the hash recorded in {Path(run) / "manifest.json"}')
        digests[arm] = expected
    if len(set(digests.values())) != 1:
        raise Refused(f'{name}: the two external runs scored different emails.zip files')
    return digests['augmented']


def external_routes(run, keys, workers):
    """{(row, trục, header): hdr_from_header_count} cho các khoá, đọc từ emails.zip của run."""
    path = Path(run) / 'emails.zip'
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        missing = [k for k in keys if et.member_name(*k) not in names]
        if missing:
            raise Refused(f'{path} lacks {len(missing)} scored email(s), first {et.member_name(*missing[0])}')
        raws = [archive.read(et.member_name(*k)) for k in keys]
    results = et.parallel_map(_from_header_batch, raws, workers, chunk=64)
    errors = [(k, error) for k, (_, error) in zip(keys, results) if error is not None]
    if errors:
        raise Refused(f'{len(errors)} email(s) of {path} fail IAP preprocessing; first {errors[0]}')
    return {k: value for k, (value, _) in zip(keys, results)}


def slice_row_ids(run, spec, items):
    """Số dòng (row / No.) của từng lát mà at.load_external_pair trả về, dựng lại đúng thứ tự của nó và đối chiếu y
    và đơn vị bootstrap."""
    scores = pd.read_csv(Path(run) / 'scores.csv.gz', usecols=spec.columns, dtype=spec.dtypes, keep_default_na=False)
    rebuilt = []
    for variant in spec.variants:
        part = scores[(scores[spec.axis] == variant[0]) & (scores.header == variant[1])]
        part = part.sort_values(spec.row_column, kind='mergesort').reset_index(drop=True)
        for head, mask, y, units, _ in spec.slices(part):
            if len(y):
                rebuilt.append((variant, head, part[spec.row_column].to_numpy()[mask], y, units))
    if len(rebuilt) != len(items):
        raise Refused(f'{spec.name}: {len(rebuilt)} slices rebuilt from scores.csv.gz, {len(items)} checked')
    out = []
    for (variant, head, rows, y, units), item in zip(rebuilt, items):
        if variant != item['variant'] or head != item['head'] or not np.array_equal(y, item['y']) or \
                not np.array_equal(np.asarray(units), np.asarray(item['units'])):
            raise Refused(f'{spec.name}: slice {variant} {head} is not aligned with the checked slices')
        out.append(rows)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Lệnh chính
# ---------------------------------------------------------------------------------------------------------------

def _source_routes(evaluation, sources, y, headerless):
    rows = [{'Evaluation': evaluation, 'Variant': '', 'Slice': 'all', 'Subslice': '', 'Language': '', 'Source': '',
             **route_counts(y, headerless)}]
    sources = np.asarray(sources, dtype=str)
    for source in sorted(set(sources)):
        mask = sources == source
        rows.append({'Evaluation': evaluation, 'Variant': '', 'Slice': 'source', 'Subslice': '', 'Language': '',
                     'Source': source, **route_counts(np.asarray(y)[mask], np.asarray(headerless)[mask])})
    return rows


def _in_distribution_rows(head, y, units, arms, headerless, resamples, seed):
    """Toàn bộ dòng và tập con các dòng đi ngưỡng 2."""
    rows = []
    subsets = [('all', np.ones(len(y), dtype=bool)), ('threshold2_rows', np.asarray(headerless, dtype=bool))]
    for subset, mask in subsets:
        if not mask.any():
            continue
        part = {k: (v[0][mask], v[1][mask], v[2]) for k, v in arms.items()}
        counts = route_counts(np.asarray(y)[mask], np.asarray(headerless)[mask])
        for row in contrast_rows(np.asarray(y)[mask], np.asarray(units)[mask], part, COMPARISONS, resamples, seed):
            rows.append({**head, 'Subset': subset, 'Rows_threshold1': counts['n_threshold1'],
                         'Rows_threshold2': counts['n_threshold2'], **row})
    return rows


def run(output, augment_run=DEFAULT_AUGMENT_RUN, augment_export=None, external_augment=DEFAULT_EXTERNAL_AUGMENT,
        iap_run=DEFAULT_IAP_RUN, ephishllm_run=DEFAULT_EPHISHLLM_RUN, phishfuzzer_run=DEFAULT_PHISHFUZZER_RUN,
        workers=4, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED, gate_size=at.GATE_SAMPLE):
    """Trả về mã thoát: 0 xong, 2 từ chối (không ghi gì, trừ reread_failures.csv khi đọc lại lỗi)."""
    from evaluate import positive_scores
    started = time.time()
    output = Path(output)
    external_runs = {'ephishllm': {'augmented': Path(external_augment) / 'ephishllm', 'frozen': Path(ephishllm_run)},
                     'phishfuzzer': {'augmented': Path(external_augment) / 'phishfuzzer',
                                     'frozen': Path(phishfuzzer_run)}}
    claimed = False
    try:
        if int(resamples) < 1:
            raise Refused('the resamples argument of run() must be >= 1')
        inputs = [augment_run, iap_run, external_augment, ephishllm_run, phishfuzzer_run]
        at.check_output(output, inputs + ([augment_export] if augment_export else []))
        print('Checking the augmented and frozen IAP runs', flush=True)
        runs = {'augmented': at.load_run(augment_run), 'frozen': at.load_run(iap_run)}
        new, old = runs['augmented'], runs['frozen']
        if not (np.array_equal(new['meta'].RecordId.to_numpy(), old['meta'].RecordId.to_numpy()) and
                np.array_equal(new['y'], old['y']) and
                np.array_equal(new['meta']._group.astype(str).to_numpy(), old['meta']._group.astype(str).to_numpy())):
            raise Refused('the two runs have different test rows, labels or _group clusters')
        base = {arm: at.check_confusion(runs[arm], [MODEL])[MODEL] for arm in runs}
        threshold1 = float(base['augmented'][1])
        trained_from = new['manifest']['settings'].get('features_from')
        if not trained_from:
            raise Refused(f'{et.iap_manifest_path(augment_run)} records no settings.features_from')
        export = Path(augment_export or trained_from)
        if not export.is_dir():
            raise Refused(f'augmented export {export} not found (pass --augment-export)')
        if export.resolve() != Path(trained_from).resolve():
            raise Refused(f'{export} is not the export the augmented run was trained from (settings.features_from '
                          f'= {trained_from})')
        print(f'Checking the augmented export {export}', flush=True)
        export_record, copies = at.check_augment_export(export, new, old)
        export_manifest = load_json(export / at.FEATURE_EXPORT)
        index = route_index(export_manifest['feature_names'])
        metas = iap.load_metadata(export)
        if not np.array_equal(metas['test'].RecordId.to_numpy(), new['meta'].RecordId.to_numpy()):
            raise Refused(f'{export}/test_metadata.csv is not aligned with the test rows of {augment_run}')
        features = {split: np.load(export / f'features_{split}.npy', allow_pickle=False)
                    for split in ('validation', 'test')}
        y_validation = np.load(export / 'labels_validation.npy', allow_pickle=False).astype(int)
        val_texts, val_rows = at.read_lines(export / 'text_validation.jsonl.gz')
        n_val = len(metas['validation'])
        if not (len(features['validation']) == len(y_validation) == val_rows == n_val) or \
                not np.array_equal(metas['validation'].Class.to_numpy(dtype=int), y_validation):
            raise Refused(f'{export} validation features, labels, text and metadata are not aligned')
        if len(features['test']) != len(new['y']):
            raise Refused(f'{export}/features_test.npy is not aligned with the test rows')
        val_texts = [val_texts[i] for i in range(n_val)]

        print('Checking the external runs', flush=True)
        models = {'augmented': [MODEL], 'frozen': [MODEL]}
        externals, external_items, external_ids, zips = {}, {}, {}, {}
        for spec in at.EXTERNAL:
            externals[spec.name], external_items[spec.name] = at.load_external_pair(
                spec, external_runs[spec.name], models, runs)
            zips[spec.name] = check_emails_zip(external_runs[spec.name], spec.name)
            external_ids[spec.name] = slice_row_ids(external_runs[spec.name]['augmented'], spec,
                                                    external_items[spec.name])
            externals[spec.name]['emails.zip'] = zips[spec.name]

        print('Routing the 3a/3b emails (hdr_from_header_count from emails.zip)', flush=True)
        external_route = {}
        for spec in at.EXTERNAL:
            keys = sorted({(int(r), item['variant'][0], item['variant'][1])
                           for item, rows in zip(external_items[spec.name], external_ids[spec.name]) for r in rows})
            t0 = time.time()
            external_route[spec.name] = external_routes(external_runs[spec.name]['augmented'], keys, workers)
            print(f'  {spec.name}: {len(keys)} emails routed in {time.time() - t0:.0f} s', flush=True)

        # Bản sao validation và ngưỡng 2 (chỉ validation).
        t0 = time.time()
        copy, copy_texts, changed, errors, gate_record = build_validation_copy(
            output, metas['validation'], features['validation'], val_texts, workers, gate_size)
        reread_seconds = round(time.time() - t0, 1)
        print(f'validation: re-read and transformed in {reread_seconds} s; {int(changed.sum())} changed, '
              f'{sum(1 for e in errors if e)} errors', flush=True)
        t0 = time.time()
        X_copy = at.vectorize(new['path'], new['manifest'], copy, copy_texts, workers)
        model = et.load_iap_model(new['path'], new['manifest']['models'][MODEL])
        val_scores = positive_scores(model, X_copy)
        vectorize_seconds = round(time.time() - t0, 1)
        validation_checks = {'reread_seconds': reread_seconds, 'vectorize_seconds': vectorize_seconds}
        if 'data_X_validation.npy' in new['manifest']['artifacts'] and \
                (new['path'] / 'validation_metadata.csv').exists():
            # Chỉ ghi lại: vector dòng không đổi so với data_X_validation của run, và ngưỡng 1 chọn lại trên đó.
            from evaluate import select_threshold
            run_meta = pd.read_csv(new['path'] / 'validation_metadata.csv', usecols=['RecordId'], dtype=str,
                                   keep_default_na=False)
            if np.array_equal(run_meta.RecordId.to_numpy(), metas['validation'].RecordId.to_numpy()):
                X_val = np.load(new['path'] / 'data_X_validation.npy', allow_pickle=False)
                dim = int(new['manifest']['settings']['doc2vec_dim'])
                same = ~changed
                diff = np.abs(X_copy[same].astype(np.float64) - X_val[same].astype(np.float64))
                original_scores = positive_scores(model, X_val)
                reselected = select_threshold(y_validation, original_scores, MIN_PRECISION)['threshold']
                validation_checks.update({
                    'unchanged_rows': int(same.sum()),
                    'unchanged_doc2vec_max_abs_diff': float(diff[:, :dim].max()) if same.any() else None,
                    'unchanged_engineered_max_abs_diff': float(diff[:, dim:].max()) if same.any() else None,
                    'threshold1_reselected_on_data_X_validation': reselected,
                    'threshold1_reproduced': bool(reselected == threshold1)})
                del X_val, diff
        del model, X_copy
        val_headerless = headerless_mask(copy, index)
        decision2 = choose_threshold2(y_validation, val_scores, val_headerless)
        threshold2 = float(decision2['threshold'])
        manifest_decision = new['manifest']['models'][MODEL]
        thresholds = {
            'model': MODEL, 'route_rule': ROUTE_RULE,
            'threshold1': {'value': threshold1, 'source': f'{et.iap_manifest_path(new["path"]).as_posix()} '
                                                          f'models.{MODEL}.threshold (original v6 validation)',
                           **{k: manifest_decision.get(k) for k in ('precision', 'recall', 'f2', 'precision_target',
                                                                   'precision_target_met')}},
            'threshold2': {'value': threshold2, 'rule': THRESHOLD2_RULE, **decision2},
            'validation_copy': {'transform': VALIDATION_TRANSFORM, 'rows': int(n_val), 'changed': int(changed.sum()),
                                'errors': int(sum(1 for e in errors if e)),
                                'original_rows_without_from': int(headerless_mask(features['validation'],
                                                                                  index).sum())}}
        print(f'threshold 1 {threshold1!r}; threshold 2 {threshold2!r} (precision {decision2["precision"]:.4f}, '
              f'recall {decision2["recall"]:.4f}, target met {decision2["precision_target_met"]})', flush=True)

        # Mọi kiểm tra đã đạt, hai ngưỡng đã cố định: bắt đầu ghi.
        config = {
            'kind': KIND, 'version': VERSION, 'model': MODEL, 'route_rule': ROUTE_RULE,
            'thresholds': {'threshold1': threshold1, 'threshold2': threshold2},
            'threshold2_rule': THRESHOLD2_RULE, 'validation_transform': VALIDATION_TRANSFORM,
            'transform_rule': at.TRANSFORM_RULE, 'gate': gate_record,
            'runs': {arm: {'path': runs[arm]['path'].as_posix(), **et.iap_pins(runs[arm]['path']),
                           'selected_model': runs[arm]['manifest']['selected_model'],
                           'threshold': float(base[arm][1]), 'confusion': base[arm][2]} for arm in runs},
            'augment_export': export_record, 'external_runs': externals,
            'comparisons': [{'Comparison': c, 'new': a, 'baseline': b} for c, a, b in COMPARISONS],
            'bootstrap': {'resamples': int(resamples), 'seed': int(seed), 'v6_unit': 'test _group cluster',
                          'ephishllm_unit': 'row', 'phishfuzzer_unit': 'Original_ID cluster, Phishing and Valid rows',
                          'metrics': list(CONTRAST_METRICS),
                          'ranking_metrics_per_arm_repeated_on_each_row': list(RANKING_METRICS),
                          'mcnemar': 'exact two-sided binomial on labels of the two arms'},
            'workers': int(workers), 'code_sha256': code_hashes(), 'libraries': at.library_versions(),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED')}
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': at.git_commit(), 'caveats': CAVEATS})
        save_json(output / 'thresholds.json', thresholds)
        save_csv(output / 'validation_copy.csv', pd.DataFrame({
            'RecordId': metas['validation'].RecordId, 'Source': metas['validation'].Source, 'Class': y_validation,
            'changed': changed, 'error': errors, ROUTE_FEATURE: copy[:, index],
            'route': np.where(val_headerless, 'threshold2', 'threshold1'), 'score': val_scores}))
        routes = _source_routes('validation_original', metas['validation'].Source, y_validation,
                                headerless_mask(features['validation'], index))
        routes += _source_routes('validation_copy', metas['validation'].Source, y_validation, val_headerless)
        del copy, copy_texts

        y, units = new['y'], new['meta']._group.astype(str).to_numpy()
        print('(1) v6 test', flush=True)
        test_headerless = headerless_mask(features['test'], index)
        routes += _source_routes('v6_test', metas['test'].Source, y, test_headerless)
        arms = build_arms(base['augmented'][0], test_headerless, threshold1, threshold2,
                          (base['frozen'][0], base['frozen'][1]))
        in_distribution = pd.DataFrame(_in_distribution_rows({'Section': 'v6_test'}, y, units, arms, test_headerless,
                                                             int(resamples), int(seed)))
        save_csv(output / 'in_distribution.csv', in_distribution)

        print('(2) transformed test copies (augmented arms only)', flush=True)
        frames, checks = [], {}
        model = et.load_iap_model(new['path'], new['manifest']['models'][MODEL])
        for kind in at.TEST_TRANSFORMS:
            copy_features, texts, copy_changed, copy_errors = copies[kind]
            t0 = time.time()
            X = at.vectorize(new['path'], new['manifest'], copy_features, texts, workers)
            dim = int(new['manifest']['settings']['doc2vec_dim'])
            same = ~copy_changed
            diff = np.abs(X[same].astype(np.float64) - new['X'][same].astype(np.float64))
            checks[kind] = {'seconds': round(time.time() - t0, 1), 'unchanged_rows': int(same.sum()),
                            'unchanged_doc2vec_max_abs_diff': float(diff[:, :dim].max()) if same.any() else None,
                            'unchanged_engineered_max_abs_diff': float(diff[:, dim:].max()) if same.any() else None}
            scores = positive_scores(model, X)
            del X, diff
            headerless = headerless_mask(copy_features, index)
            routes += _source_routes(f'transformed_test:{kind}', metas['test'].Source, y, headerless)[:1]
            head = {'Section': 'transformed_test', 'Transform': kind, 'Changed_rows': int(copy_changed.sum()),
                    'Transform_errors': copy_errors}
            frames.append(pd.DataFrame(_in_distribution_rows(
                head, y, units, build_arms(scores, headerless, threshold1, threshold2), headerless, int(resamples),
                int(seed))))
            print(f'  {kind}: vectorized and scored in {time.time() - t0:.0f} s', flush=True)
        del model
        save_csv(output / 'transformed_test.csv', pd.concat(frames, ignore_index=True))

        print('(3) external sets', flush=True)
        frames = []
        for spec in at.EXTERNAL:
            route = external_route[spec.name]
            for item, rows in zip(external_items[spec.name], external_ids[spec.name]):
                variant = item['variant']
                headerless = np.array([route[(int(r), variant[0], variant[1])] == 0 for r in rows], dtype=bool)
                counts = route_counts(item['y'], headerless)
                label = f'{variant[0]}+{variant[1]}'
                routes.append({'Evaluation': spec.name, 'Variant': label, **item['head'], 'Source': '', **counts})
                augmented = item['arms'][('augmented', MODEL)]
                arms = build_arms(augmented[0], headerless, threshold1, threshold2, item['arms'][('frozen', MODEL)])
                head = {'Dataset': spec.name, 'Variant': label, 'Primary_variant': variant == spec.primary,
                        **item['head'], 'Unit': spec.unit, 'Rows_threshold1': counts['n_threshold1'],
                        'Rows_threshold2': counts['n_threshold2']}
                rows_out = contrast_rows(item['y'], item['units'], arms, COMPARISONS, int(resamples), int(seed))
                frames.append(pd.DataFrame([{**head, **row} for row in rows_out]))
        save_csv(output / 'external_contrasts.csv', pd.concat(frames, ignore_index=True))
        save_csv(output / 'routes.csv', pd.DataFrame(routes))

        code_now = code_hashes()
        state = load_json(output / CONFIG)
        state.update({'status': 'complete', 'finished': time.ctime(), 'seconds': round(time.time() - started, 1),
                      'validation_checks': validation_checks, 'vectorization_checks': checks,
                      'outputs_sha256': {name: file_sha256(output / name) for name in OUTPUTS},
                      'code_changed_during_run': sorted(f for f, h in code_now.items()
                                                        if h != config['code_sha256'][f])})
        save_json(output / CONFIG, state)
        summary = in_distribution[in_distribution.Subset == 'all']
        print(summary[['Comparison', 'Metric', 'New-value', 'Baseline-value', 'Delta', 'CI-low', 'CI-high']]
              .to_string(index=False), flush=True)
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
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Ngưỡng thứ hai cho email không có header From trên model IAP tăng '
                                                 'cường (xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_headerless_threshold')
    parser.add_argument('--augment-run', type=Path, default=DEFAULT_AUGMENT_RUN, help='Run IAP tăng cường (chỉ đọc)')
    parser.add_argument('--augment-export', type=Path, default=None,
                        help='Export build-export của run tăng cường (mặc định: settings.features_from của run)')
    parser.add_argument('--external-augment', type=Path, default=DEFAULT_EXTERNAL_AUGMENT,
                        help='Thư mục chứa ephishllm/ và phishfuzzer/ chấm bằng run tăng cường')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đóng băng (chỉ đọc)')
    parser.add_argument('--ephishllm-run', type=Path, default=DEFAULT_EPHISHLLM_RUN, help='Run 3a của run đóng băng')
    parser.add_argument('--phishfuzzer-run', type=Path, default=DEFAULT_PHISHFUZZER_RUN,
                        help='Run 3b của run đóng băng')
    parser.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                        help='Số tiến trình parse email / suy luận Doc2Vec (không đổi kết quả)')
    args = parser.parse_args(argv)
    # Vector Doc2Vec phụ thuộc hash seed của Python: luôn chạy với PYTHONHASHSEED=0.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    return run(args.output, args.augment_run, args.augment_export, args.external_augment, args.iap_run,
               args.ephishllm_run, args.phishfuzzer_run, args.workers)


if __name__ == '__main__':
    sys.exit(main())
