"""Ablation theo khối đầu vào trên tập test (Doc2Vec / feature kỹ thuật / kết hợp) cho RQ2.

Vector hoá lại bản xuất v6 đúng như thí nghiệm reference của E3 (runs/2026-11-09_dataset_ablation/reference:
seed 42, Doc2Vec 40 epoch, PYTHONHASHSEED=0), rồi với XGBoost, Random Forest, MLP và Logistic Regression ×
{combined, doc2vec_only, engineered_only} tune lưới ứng viên và ngưỡng riêng của từng ô trên validation và chấm tập
test (không đụng tới khi chọn) đúng một lần. Ô combined phải tái lập điểm test của reference E3, nếu không thì dừng
(exit 2) trước mọi ô một khối.

    python block_ablation.py --export runs/2026-11-08_features_v6 --reference runs/2026-11-09_dataset_ablation/reference --output runs/2026-11-28_block_ablation

Không lưu model; chỉ lưu mảng đã vector hoá (để chạy tiếp) và điểm test.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import dataset_ablation as da

BASE_DIR = Path(__file__).resolve().parent
VERSION = 1
SEED = 42  # seed của reference E3; phương sai theo seed lấy từ reference_seed43/44 của E3
CLASSIFIERS = ('XGBoost', 'Random Forest', 'MLP', 'Logistic Regression')
COMBINED = 'combined'
BLOCKS = ('doc2vec_only', 'engineered_only')
INPUTS = (COMBINED,) + BLOCKS
SPLITS = da.SPLITS
MARKER = 'block_ablation.json'
CONFIG = 'run_config.json'
SCORE_TOLERANCE = 1e-6
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
PAIRED_METRICS = ('ROC-AUC', 'Average-Precision', 'Recall', 'FPR')
CODE_FILES = ('block_ablation.py',) + da.CODE_FILES
LIBRARY_KEYS = ('python', 'numpy', 'pandas', 'sklearn', 'xgboost', 'gensim')


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): cấu hình khác, mảng đổi, reference sai hoặc không tái lập được reference."""


def file_sha256(path):
    return da.file_sha256(path)


def record_ids_sha256(frame):
    return hashlib.sha256('\n'.join(frame.RecordId).encode()).hexdigest()


def slug(name):
    return name.lower().replace(' ', '_')


def save_json(path, value):
    da.save_json(Path(path), value)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def input_columns(width, doc2vec_dim):
    """[start, stop) của từng đầu vào trong cùng một mảng: Doc2Vec ở đầu, feature kỹ thuật đã scale ở sau."""
    return {COMBINED: [0, int(width)], 'doc2vec_only': [0, int(doc2vec_dim)],
            'engineered_only': [int(doc2vec_dim), int(width)]}


def default_candidates(y_train, seed):
    from train import build_candidates
    return build_candidates(y_train, seed=seed)


def classifier_names(candidates):
    if candidates is None:
        return list(CLASSIFIERS)
    return list(candidates(np.array([0, 1]), SEED))


# ---------------------------------------------------------------- reference E3

def check_reference(reference, export_digest, epochs, test, classifiers):
    """Reference E3 phải hoàn tất, cùng bản xuất, cùng số epoch, PYTHONHASHSEED=0, cùng dòng test và điểm test
    khớp hash. Trả về (bản ghi experiment.json, {classifier: điểm float32}, thông tin để ghim)."""
    reference = Path(reference)
    path = reference / 'experiment.json'
    if not path.exists():
        raise Refused(f'Không có {path}')
    stored = load_json(path)
    problems = []
    if stored.get('status') != 'complete':
        problems.append(f'status {stored.get("status")!r}')
    if stored.get('definition') != da.EXPERIMENTS[da.REFERENCE] or stored.get('name') != da.REFERENCE:
        problems.append('không phải thí nghiệm reference (seed 42, đủ dữ liệu)')
    if stored.get('export_digest') != export_digest:
        problems.append('bản xuất khác')
    if stored.get('doc2vec_epochs') != epochs:
        problems.append(f'doc2vec_epochs {stored.get("doc2vec_epochs")} khác {epochs}')
    if stored.get('python_hash_seed') != '0':
        problems.append(f'python_hash_seed {stored.get("python_hash_seed")!r} khác \'0\'')
    if stored.get('test_record_ids_sha256') != record_ids_sha256(test):
        problems.append('dòng test khác metadata của bản xuất')
    scores_path = reference / 'test_scores.npz'
    if not scores_path.exists() or file_sha256(scores_path) != stored.get('test_scores_sha256'):
        problems.append('test_scores.npz thiếu hoặc lệch hash trong experiment.json')
    missing = [c for c in classifiers if c not in stored.get('models', {})]
    if missing:
        problems.append(f'thiếu classifier {missing}')
    if problems:
        raise Refused(f'Reference {reference} không dùng được: {"; ".join(problems)}')
    with np.load(scores_path, allow_pickle=False) as archive:
        missing = [c for c in classifiers if c not in archive.files]
        if missing:
            raise Refused(f'test_scores.npz của reference thiếu {missing}')
        scores = {c: np.asarray(archive[c]) for c in classifiers}
    if any(len(s) != len(test) for s in scores.values()):
        raise Refused('Số điểm test của reference khác số dòng test')
    overall_path = reference / 'test_overall.csv'
    if not overall_path.exists():
        raise Refused(f'Không có {overall_path}: cần TN/FP/FN/TP của reference cho phép kiểm tái lập')
    missing = [c for c in classifiers if c not in reference_confusions(reference, classifiers)]
    if missing:
        raise Refused(f'{overall_path} thiếu dòng Scope=all cho {missing}')
    pins = {'path': reference.as_posix(), 'experiment_sha256': file_sha256(path),
            'test_scores_sha256': stored['test_scores_sha256'],
            'test_overall_sha256': file_sha256(overall_path),
            'test_record_ids_sha256': stored['test_record_ids_sha256'],
            # Code/thư viện của reference so với hiện tại: chỉ ghi lại, phép kiểm tái lập mới là cổng chặn.
            'code_sha256': stored.get('environment', {}).get('code_sha256', {}),
            'libraries': {k: stored.get('environment', {}).get(k) for k in LIBRARY_KEYS}}
    return stored, scores, pins


# ---------------------------------------------------------------- cấu hình và thư mục output

def library_versions():
    env = da.environment_record()
    return {k: env[k] for k in LIBRARY_KEYS}, env


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def config_record(export, export_digest, reference_pins, epochs, classifiers, custom_candidates, libraries,
                  precision_target, doc2vec_dim, width):
    return {'kind': 'block_ablation', 'version': VERSION,
            'export': Path(export).as_posix(), 'export_digest': export_digest,
            'reference': reference_pins,
            'seed': SEED, 'doc2vec_epochs': int(epochs), 'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'classifiers': list(classifiers),
            'candidates': 'custom (test)' if custom_candidates else 'train.build_candidates',
            'inputs': input_columns(width, doc2vec_dim), 'precision_target': float(precision_target),
            'score_tolerance': SCORE_TOLERANCE,
            'bootstrap': {'resamples': BOOTSTRAP_RESAMPLES, 'seed': BOOTSTRAP_SEED, 'unit': 'test _group cluster'},
            'code_sha256': code_hashes(), 'libraries': libraries}


def _differences(old, new, prefix=''):
    keys = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            keys += _differences(a, b, f'{prefix}{key}.')
        elif a != b:
            keys.append(f'{prefix}{key}')
    return keys


def claim(output, export, config):
    """Chỉ ghi vào thư mục mới hoặc thư mục của chính script này với cùng bản xuất và cùng cấu hình. Mọi phép
    kiểm chạy trước khi ghi bất kỳ file nào. Trả về 'new' hoặc 'resume'."""
    output = Path(output)
    resolved, exported = output.resolve(), Path(export).resolve()
    if resolved == exported or exported in resolved.parents:
        raise Refused('--output phải nằm ngoài thư mục --export')
    for parent in resolved.parents:
        if any((parent / name).exists() for name in ('manifest.json', 'features_manifest.json', da.MARKER, MARKER,
                                                     'experiment.json')):
            raise Refused(f'--output không được nằm trong một run/ablation khác ({parent})')
    marker = output / MARKER
    if marker.exists():
        if load_json(marker).get('export_digest') != config['export_digest']:
            raise Refused(f'{output} thuộc bản xuất khác; dùng --output mới')
        if not (output / CONFIG).exists():
            raise Refused(f'{output} có marker nhưng thiếu {CONFIG}; dùng --output mới')
        stored = load_json(output / CONFIG).get('config', {})
        if stored != config:
            raise Refused(f'{output} được tạo với cấu hình khác (khác ở: {", ".join(_differences(stored, config))}); '
                          'dùng --output mới')
        return 'resume'
    if output.exists() and any(output.iterdir()):
        raise Refused(f'{output} không rỗng và không phải thư mục block ablation; dùng --output mới')
    output.mkdir(parents=True, exist_ok=True)
    save_json(marker, {'export_digest': config['export_digest'], 'export': config['export'],
                       'created': time.ctime()})
    save_json(output / CONFIG, {'config': config, 'status': 'running'})
    return 'new'


def acquire_lock(output):
    lock = Path(output) / 'lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise Refused(f'{lock} đã có: một tiến trình khác đang chạy, hoặc lần trước bị ngắt (xoá file nếu không còn '
                      'tiến trình nào chạy trên thư mục này)') from None
    with os.fdopen(fd, 'w') as handle:
        handle.write(f'pid={os.getpid()} started={time.ctime()}\n')
    return lock


def update_config(output, **values):
    path = Path(output) / CONFIG
    state = load_json(path)
    state.update(values)
    save_json(path, state)
    return state


# ---------------------------------------------------------------- vector hoá (một lần) và mảng

def _save_array(path, array):
    tmp = path.with_name(path.name + '.part')
    with open(tmp, 'wb') as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp, path)


def load_or_vectorize(output, export, manifest, metadata, epochs):
    """Mảng X/y của 3 tập: đọc lại (kiểm SHA-256) nếu đã có, không thì vector hoá như reference E3 và lưu."""
    import train as train_module
    folder = Path(output) / 'arrays'
    state = load_json(Path(output) / CONFIG)
    recorded = state.get('arrays')
    if recorded:
        arrays = {}
        for split in SPLITS:
            for prefix in ('X', 'y'):
                name = f'{prefix}_{split}.npy'
                path = folder / name
                if not path.exists() or file_sha256(path) != recorded.get(name):
                    raise Refused(f'Mảng {path} thiếu hoặc lệch SHA-256 đã ghi trong {CONFIG}; dùng --output mới')
            arrays[split] = (np.load(folder / f'X_{split}.npy', allow_pickle=False),
                             np.load(folder / f'y_{split}.npy', allow_pickle=False))
        print('Mảng đã vector hoá khớp SHA-256: bỏ qua bước vector hoá', flush=True)
        return arrays, state['vectorize']
    started = time.time()
    frames, _ = train_module.load_exported_features(export)
    for split in SPLITS:
        if not frames[split].RecordId.equals(metadata[split].RecordId):
            raise RuntimeError(f'Split {split} của bản xuất không khớp metadata')
    print(f'Vector hoá: Doc2Vec {epochs} epoch, seed {SEED}, PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED")}',
          flush=True)
    # Như dataset_ablation.run_experiment của reference: không bỏ dòng nào, cùng seed và số epoch.
    arrays, _, _, settings = train_module.vectorize(frames, manifest['preprocessing'], epochs=epochs, seed=SEED)
    del frames
    if settings['epochs'] != epochs:
        raise RuntimeError(f'vectorize train Doc2Vec {settings["epochs"]} epoch, cần {epochs}')
    folder.mkdir(exist_ok=True)
    hashes = {}
    for split in SPLITS:
        X, y = arrays[split]
        for prefix, value in (('X', X), ('y', y)):
            name = f'{prefix}_{split}.npy'
            _save_array(folder / name, value)
            hashes[name] = file_sha256(folder / name)
    info = {'doc2vec_dim': settings['doc2vec_dim'], 'width': int(arrays['train'][0].shape[1]),
            'feature_names': settings['feature_names'], 'split_counts': settings['split_counts'],
            'seconds': round(time.time() - started, 1)}
    update_config(output, arrays=hashes, vectorize=info)
    print(f'Vector hoá xong trong {(time.time() - started) / 3600:.2f} h', flush=True)
    return arrays, info


# ---------------------------------------------------------------- một ô (đầu vào × classifier)

def run_cell(output, name, classifier, arrays, columns, candidates, precision_target, arrays_sha256):
    """Tune lưới ứng viên của classifier trên validation với các cột của đầu vào, chọn ngưỡng trên validation,
    chấm test một lần. Ô đã xong (cùng khoá, điểm khớp hash) thì đọc lại."""
    import train as train_module
    from evaluate import positive_scores
    folder = Path(output) / 'cells' / name / slug(classifier)
    key = {'input': name, 'classifier': classifier, 'columns': list(columns), 'arrays_sha256': arrays_sha256}
    path = folder / 'cell.json'
    if path.exists():
        stored = load_json(path)
        if stored.get('status') == 'complete':
            if {k: stored.get(k) for k in key} != key:
                raise Refused(f'{folder} giữ một ô đã xong với định nghĩa khác; dùng --output mới')
            scores_path = folder / 'test_scores.npy'
            if not scores_path.exists() or file_sha256(scores_path) != stored['test_scores_sha256']:
                raise Refused(f'{scores_path} thiếu hoặc lệch hash trong cell.json; dùng --output mới')
            print(f'{name} / {classifier}: đã xong, bỏ qua', flush=True)
            return stored['decision'], np.load(scores_path, allow_pickle=False)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    save_json(path, {**key, 'status': 'running', 'started': time.ctime(started)})
    start, stop = columns
    X_train, y_train = arrays['train']
    X_val, y_val = arrays['validation']
    X_test, _ = arrays['test']
    options = candidates(y_train, SEED)
    if classifier not in options:
        raise RuntimeError(f'Không có ứng viên cho {classifier}')
    print(f'{name} / {classifier}: cột [{start}, {stop}), {len(options[classifier])} ứng viên', flush=True)
    winners, trials = train_module.tune_classifiers(X_train[:, start:stop], y_train, X_val[:, start:stop], y_val,
                                                    {classifier: options[classifier]}, precision_target)
    estimator, decision = winners[classifier]
    scores = positive_scores(estimator, X_test[:, start:stop])
    pd.DataFrame(trials).to_csv(folder / 'validation_results.csv', index=False)
    _save_array(folder / 'test_scores.npy', scores.astype(np.float64))
    decision = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in decision.items()}
    save_json(path, {**key, 'status': 'complete', 'decision': decision,
                     'parameters': {k: repr(v) for k, v in estimator.get_params(deep=False).items()},
                     'test_scores_sha256': file_sha256(folder / 'test_scores.npy'),
                     'seconds': round(time.time() - started, 1), 'started': time.ctime(started),
                     'finished': time.ctime()})
    print(f'{name} / {classifier}: xong trong {(time.time() - started) / 60:.1f} phút, ngưỡng '
          f'{decision["threshold"]:.6g}', flush=True)
    return decision, scores


# ---------------------------------------------------------------- kiểm tái lập reference

def reproduction_check(results, reference_record, reference_scores, reference_overall, classifiers):
    """Ô combined so với reference E3: |Δ điểm| lớn nhất, số nhãn đổi ở ngưỡng reference, ngưỡng và ứng viên
    được chọn, và TN/FP/FN/TP so với test_overall.csv của reference. Trả về (đạt?, chi tiết)."""
    from evaluate import classification_metrics
    details, passed = {}, True
    for classifier in classifiers:
        decision, scores = results[(COMBINED, classifier)]
        ref = reference_record['models'][classifier]
        ref_scores = reference_scores[classifier]
        threshold = float(ref['threshold'])
        # Reference lưu điểm float32: so nhãn ở cùng độ chính xác để không có nhãn đổi giả do làm tròn.
        ours32 = scores.astype(np.float32)
        flips = int(np.sum((ours32 >= threshold) != (ref_scores >= threshold)))
        diff = float(np.max(np.abs(scores - ref_scores.astype(np.float64)))) if len(scores) else 0.0
        metrics = classification_metrics(reference_overall['y'], scores, threshold)
        confusion = {k: int(metrics[k]) for k in ('TN', 'FP', 'FN', 'TP')}
        ref_confusion = reference_overall['confusion'].get(classifier)
        row = {'max_abs_score_diff': diff, 'label_flips_at_reference_threshold': flips,
               'threshold': decision['threshold'], 'reference_threshold': threshold,
               'threshold_equal': decision['threshold'] == threshold,
               'candidate': decision.get('candidate'), 'reference_candidate': ref.get('candidate'),
               'confusion_at_reference_threshold': confusion, 'reference_confusion': ref_confusion}
        row['passed'] = bool(diff <= SCORE_TOLERANCE and flips == 0 and row['threshold_equal']
                             and row['candidate'] == row['reference_candidate']
                             and ref_confusion == confusion)
        passed &= row['passed']
        details[classifier] = row
    return bool(passed), details


def reference_confusions(reference, classifiers):
    path = Path(reference) / 'test_overall.csv'
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame.Scope == 'all'].set_index('Model')
    return {c: {k: int(frame.loc[c, k]) for k in ('TN', 'FP', 'FN', 'TP')} for c in classifiers if c in frame.index}


# ---------------------------------------------------------------- chỉ số, bootstrap cụm và McNemar

class WeightedArm:
    """ROC-AUC, AP, recall và FPR (ở ngưỡng của arm) với trọng số mỗi dòng; trọng số nguyên = lặp dòng, như
    sklearn với sample_weight. Thứ tự điểm và các khối điểm hoà tính một lần, mỗi lần bootstrap chỉ là cumsum."""

    def __init__(self, y, scores, threshold):
        y = np.asarray(y)
        scores = np.asarray(scores, dtype=np.float64)
        self.order = np.argsort(-scores, kind='mergesort')
        ordered = scores[self.order]
        self.positive_sorted = (y[self.order] == 1).astype(np.float64)
        # Chỉ số cuối của mỗi khối điểm bằng nhau (như sklearn _binary_clf_curve).
        self.last = np.r_[np.flatnonzero(np.diff(ordered) != 0), len(ordered) - 1]
        predicted = scores >= threshold
        self.positive = (y == 1).astype(np.float64)
        self.true_positive = (predicted & (y == 1)).astype(np.float64)
        self.false_positive = (predicted & (y == 0)).astype(np.float64)

    def metrics(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        ordered = weights[self.order]
        tps = np.cumsum(ordered * self.positive_sorted)[self.last]
        fps = np.cumsum(ordered * (1.0 - self.positive_sorted))[self.last]
        positives, negatives = tps[-1], fps[-1]
        if positives <= 0 or negatives <= 0:
            return {m: float('nan') for m in PAIRED_METRICS}
        tpr = np.r_[0.0, tps / positives]
        fpr = np.r_[0.0, fps / negatives]
        auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
        flagged = tps + fps
        precision = np.divide(tps, flagged, out=np.ones_like(tps), where=flagged > 0)
        ap = float(np.sum(np.diff(tpr) * precision))
        return {'ROC-AUC': auc, 'Average-Precision': ap,
                'Recall': float(weights @ self.true_positive / positives),
                'FPR': float(weights @ self.false_positive / negatives)}


def cluster_weights(codes, clusters, rng):
    """Bốc lại cụm có hoàn lại (cùng số cụm); trọng số mỗi dòng = số lần cụm của nó được bốc."""
    counts = np.bincount(rng.integers(0, clusters, size=clusters), minlength=clusters)
    return counts[codes]


def mcnemar_exact(combined_only, block_only):
    """p hai phía chính xác của McNemar: nhị thức(n = b + c, 0,5) trên các dòng mà đúng một arm đúng."""
    from scipy.stats import binom
    n = int(combined_only) + int(block_only)
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * binom.cdf(min(int(combined_only), int(block_only)), n, 0.5)))


def paired_tests(test, results, classifiers, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """combined − khối cho ROC-AUC, AP, recall, FPR (mỗi arm ở ngưỡng validation của nó), khoảng 95% từ bootstrap
    cặp theo cụm _group của test (cùng các lần bốc cho mọi arm), và McNemar chính xác trên nhãn."""
    from evaluate import classification_metrics
    test = test.reset_index(drop=True)
    y = test.Class.to_numpy()
    codes, uniques = pd.factorize(test._group)
    clusters = len(uniques)
    arms = [(name, classifier) for classifier in classifiers for name in INPUTS]
    weighted = {arm: WeightedArm(y, results[arm][1], results[arm][0]['threshold']) for arm in arms}
    rng = np.random.default_rng(seed)
    draws = {arm: {m: np.empty(resamples) for m in PAIRED_METRICS} for arm in arms}
    for index in range(resamples):
        weights = cluster_weights(codes, clusters, rng)
        for arm in arms:
            values = weighted[arm].metrics(weights)
            for metric in PAIRED_METRICS:
                draws[arm][metric][index] = values[metric]
    rows = []
    for classifier in classifiers:
        full_c = classification_metrics(y, results[(COMBINED, classifier)][1],
                                        results[(COMBINED, classifier)][0]['threshold'])
        correct_c = (results[(COMBINED, classifier)][1] >= results[(COMBINED, classifier)][0]['threshold']) == (y == 1)
        for block in BLOCKS:
            decision, scores = results[(block, classifier)]
            full_b = classification_metrics(y, scores, decision['threshold'])
            correct_b = (scores >= decision['threshold']) == (y == 1)
            combined_only = int(np.sum(correct_c & ~correct_b))
            block_only = int(np.sum(~correct_c & correct_b))
            p_value = mcnemar_exact(combined_only, block_only)
            for metric in PAIRED_METRICS:
                deltas = draws[(COMBINED, classifier)][metric] - draws[(block, classifier)][metric]
                low, high = np.nanpercentile(deltas, [2.5, 97.5])
                rows.append({'Classifier': classifier, 'Block': block, 'Metric': metric,
                             'Combined': full_c[metric], 'Block-value': full_b[metric],
                             'Delta': full_c[metric] - full_b[metric], 'CI-low': float(low), 'CI-high': float(high),
                             'Bootstrap-resamples': resamples, 'Bootstrap-seed': seed, 'Clusters': clusters,
                             'Disagreements': combined_only + block_only, 'Combined-only-correct': combined_only,
                             'Block-only-correct': block_only, 'McNemar-p': p_value})
    return pd.DataFrame(rows)


def results_tables(test, results, classifiers, columns):
    """results_overall.csv (một dòng mỗi đầu vào × classifier) và results_by_group.csv (dataset_ablation.test_metrics)."""
    from evaluate import classification_metrics, validation_rank
    test = test.reset_index(drop=True)
    y = test.Class.to_numpy()
    overall, by_group = [], []
    for name in INPUTS:
        decisions = {c: results[(name, c)][0] for c in classifiers}
        best = max(decisions, key=lambda c: validation_rank(decisions[c]))
        for classifier in classifiers:
            decision, scores = results[(name, classifier)]
            overall.append({'Input': name, 'Classifier': classifier,
                            'Columns': f'{columns[name][0]}-{columns[name][1] - 1}',
                            'Candidate': decision['candidate'], 'Threshold': decision['threshold'],
                            'threshold_constraint_met': bool(decision['precision_target_met']),
                            'Validation-Precision': decision['precision'], 'Validation-Recall': decision['recall'],
                            'Validation-F2': decision['f2'], 'Validation-AP': decision['average_precision'],
                            'convergence_warning': bool(decision.get('convergence_warning', False)),
                            'Selected-on-validation-within-input': classifier == best,
                            **classification_metrics(y, scores, decision['threshold'])})
        _, groups, _ = da.test_metrics(test, {c: results[(name, c)][1] for c in classifiers}, decisions,
                                       da.EXPERIMENTS[da.REFERENCE])
        groups.insert(0, 'Input', name)
        by_group.append(groups.rename(columns={'Model': 'Classifier'}).drop(columns=['held_out']))
    return pd.DataFrame(overall), pd.concat(by_group, ignore_index=True)


# ---------------------------------------------------------------- chạy

def run(export, reference, output, epochs=None, candidates=None):
    """Chạy toàn bộ (hoặc tiếp tục). Trả về mã thoát: 0 xong, 2 từ chối. candidates(y_train, seed) -> dict ứng
    viên (mặc định train.build_candidates, giữ 4 classifier)."""
    import train as train_module
    started = time.time()
    epochs = train_module.DOC2VEC_EPOCHS if epochs is None else int(epochs)
    custom = candidates is not None
    candidates = candidates or default_candidates
    classifiers = classifier_names(None if not custom else candidates)
    output, export = Path(output), Path(export)
    lock = None
    try:
        export_digest = file_sha256(export / 'features_manifest.json')
        metadata, manifest = da.load_metadata(export)
        test = metadata['test'].reset_index(drop=True)
        record, reference_scores, pins = check_reference(reference, export_digest, epochs, test, classifiers)
        libraries, environment = library_versions()
        width = train_module.DOC2VEC_DIM + len(manifest['feature_names'])
        config = config_record(export, export_digest, pins, epochs, classifiers, custom, libraries,
                               train_module.MIN_VALIDATION_PRECISION, train_module.DOC2VEC_DIM, width)
        state = claim(output, export, config)
        lock = acquire_lock(output)
        print(f'{"Thư mục mới" if state == "new" else "Chạy tiếp"}: {output}', flush=True)
        update_config(output, status='running', environment=environment,
                      reference_code_differs={k: v for k, v in pins['code_sha256'].items()
                                              if k in config['code_sha256'] and config['code_sha256'][k] != v},
                      # Chỉ ghi lại; phép kiểm tái lập mới là cổng chặn.
                      reference_library_differs={k: {'reference': v, 'current': libraries[k]}
                                                 for k, v in pins['libraries'].items() if v != libraries[k]})
        arrays, info = load_or_vectorize(output, export, manifest, metadata, epochs)
        if arrays['train'][0].shape[1] != width or info['doc2vec_dim'] != train_module.DOC2VEC_DIM:
            raise Refused(f'Mảng có {arrays["train"][0].shape[1]} cột, cần {width}')
        if not np.array_equal(arrays['test'][1], test.Class.to_numpy()):
            raise Refused('Nhãn test của mảng không khớp metadata test')
        arrays_sha256 = load_json(output / CONFIG)['arrays']
        columns = config['inputs']
        precision = config['precision_target']
        results = {}
        for classifier in classifiers:
            results[(COMBINED, classifier)] = run_cell(output, COMBINED, classifier, arrays, columns[COMBINED],
                                                       candidates, precision, arrays_sha256)
        confusions = reference_confusions(reference, classifiers)
        passed, details = reproduction_check(results, record, reference_scores,
                                             {'y': test.Class.to_numpy(), 'confusion': confusions}, classifiers)
        update_config(output, reproduces_reference=passed, reproduction=details)
        for classifier, row in details.items():
            print(f'Tái lập reference, {classifier}: max |Δ điểm| {row["max_abs_score_diff"]:.3g}, '
                  f'{row["label_flips_at_reference_threshold"]} nhãn đổi, ngưỡng '
                  f'{"khớp" if row["threshold_equal"] else "KHÁC"} -> {"đạt" if row["passed"] else "KHÔNG ĐẠT"}',
                  flush=True)
        if not passed:
            update_config(output, status='reproduction_failed')
            raise Refused('Ô combined không tái lập reference E3; dừng trước mọi ô một khối (chi tiết trong '
                          f'{output / CONFIG}, khoá "reproduction")')
        for name in BLOCKS:
            for classifier in classifiers:
                results[(name, classifier)] = run_cell(output, name, classifier, arrays, columns[name], candidates,
                                                       precision, arrays_sha256)
        print('Tính chỉ số, bootstrap cụm và McNemar', flush=True)
        overall, by_group = results_tables(test, results, classifiers, columns)
        tests = paired_tests(test, results, classifiers)
        overall.to_csv(output / 'results_overall.csv', index=False)
        by_group.to_csv(output / 'results_by_group.csv', index=False)
        tests.to_csv(output / 'paired_tests.csv', index=False)
        np.savez(output / 'test_scores.npz', **{f'{name}__{c}': results[(name, c)][1]
                                               for name in INPUTS for c in classifiers})
        written = ('results_overall.csv', 'results_by_group.csv', 'paired_tests.csv', 'test_scores.npz')
        code_now = code_hashes()
        update_config(output, status='complete', test_record_ids_sha256=record_ids_sha256(test),
                      outputs_sha256={name: file_sha256(output / name) for name in written},
                      code_changed_during_run=sorted(f for f, h in code_now.items() if h != config['code_sha256'][f]),
                      test_used_for_selection=False, finished=time.ctime(),
                      seconds_this_invocation=round(time.time() - started, 1))
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(overall[['Input', 'Classifier', 'Threshold', 'Recall', 'Precision', 'FPR', 'ROC-AUC',
                           'Average-Precision']].to_string(index=False), flush=True)
        print(f'Xong: {output}', flush=True)
        return 0
    except Refused as exc:
        if lock is not None:  # thư mục đã là của script này (cấu hình khớp): ghi lý do từ chối
            if load_json(output / CONFIG).get('status') != 'reproduction_failed':
                update_config(output, status='refused', refusal=str(exc))
        print(f'Từ chối: {exc}', file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        if lock is not None:  # chỉ ghi khi thư mục đã là của script này
            try:
                update_config(output, status='failed', error=repr(exc), traceback=traceback.format_exc())
            except Exception:
                pass
        raise
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('phải >= 1')
    return number


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Ablation theo khối đầu vào (Doc2Vec / feature kỹ thuật / kết hợp) '
                                     'trên tập test, tái lập reference E3 (xem README).')
    parser.add_argument('--export', type=Path, required=True, help='Thư mục train.py --features-only (v6)')
    parser.add_argument('--reference', type=Path, required=True,
                        help='Thí nghiệm reference của E3, ví dụ runs/2026-11-09_dataset_ablation/reference')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_block_ablation')
    parser.add_argument('--doc2vec-epochs', type=positive_int, help=argparse.SUPPRESS)  # chỉ cho test
    args = parser.parse_args(argv)
    # Vector Doc2Vec phụ thuộc hash seed của Python: như reference E3, chạy với PYTHONHASHSEED=0.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    return run(args.export, args.reference, args.output, epochs=args.doc2vec_epochs)


if __name__ == '__main__':
    sys.exit(main())
