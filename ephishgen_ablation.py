"""Ablation bỏ từng nguồn (leave-one-source-out) cho baseline TF-IDF của E-PhishGen, cạnh ablation của IAP.

Pha 2 của kế hoạch benchmark (spec _bmad-output/implementation-artifacts/spec-ephishgen-ablation.md). Chạy 5 bộ phát
hiện TF-IDF × {LR, NB, RF, SVM (LinearSVC), MLP} của bước 1b (ephishgen_iap.py) trên đúng 18 thí nghiệm của
dataset_ablation.py: cùng dòng bị bỏ khỏi train và validation (dataset_ablation.removal_masks trên cùng export), cùng
tập test đầy đủ, cùng đối chứng ngẫu nhiên, seed 42/43/44. Ngưỡng từng model chọn trên validation còn lại của chính
thí nghiệm (evaluate.select_threshold), model được chọn theo evaluate.validation_rank; test không dùng cho lựa chọn
nào. Sau cùng chạy dataset_ablation.summarize trên thư mục mới và ghi bảng so sánh độ sụt với IAP.

    .venv311/Scripts/python.exe ephishgen_ablation.py --export runs/2026-11-08_features_v6 \
        --iap-ablation runs/2026-11-09_dataset_ablation --tfidf-run runs/2026-11-24_ephishgen_tfidf \
        --output runs/2026-11-25_ephishgen_ablation [--experiments reference without_nazario] [--workers 4]
    .venv311/Scripts/python.exe ephishgen_ablation.py ... --summarize   # chỉ tổng hợp lại, không train

Trước khi train: mọi thí nghiệm IAP phải hoàn tất, cùng definition, definition_version, export_digest, và split_counts
của chúng tôi phải bằng của IAP; run 1b phải hoàn tất với bước kiểm LinearSVC đạt. Subject/body được đọc lại từ email
thô vào thư mục mới (ephishgen_iap.run_reread, kiểm khoá dedup). Thư mục IAP chỉ được đọc (không bao giờ gọi
summarize trên nó). Không lưu model, chỉ lưu điểm test. Chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import dataset_ablation as da
import ephishgen_baseline as eb
import ephishgen_iap as iap
import replicate_ephishgen as rep

BASE_DIR = Path(__file__).resolve().parent
CODE_FILES = ('ephishgen_ablation.py', 'dataset_ablation.py', 'ephishgen_iap.py', 'ephishgen_baseline.py',
              'replicate_ephishgen.py', 'load_data.py', 'preprocess.py', 'evaluate.py', 'train.py')
DEFINITION_VERSION = 1  # Tăng khi đổi cách train/chấm: thư mục cũ không còn được coi là cùng cấu hình.
DETECTOR = 'ephishgen_tfidf'
SIDES = ('EPhishGen', 'IAP')
EXPERIMENT_FILES = ('validation_results.csv', 'test_overall.csv', 'test_by_group.csv', 'test_by_source.csv',
                    'test_scores.npz')
COMPARISON_FILES = ('comparison_by_group.csv', 'comparison_overall.csv', 'comparison_operating_points.csv')
DIAGNOSTIC_VIEW = 'diagnostic: threshold set on test scores'
DEVIATIONS = [
    'Detector: the phase-1b E-PhishGen TF-IDF pipeline (ephishgen_iap.py, deviations listed in its manifest) on the '
    'IAP v6 split, not the paper\'s model.',
    'Rows removed from train and validation come only from dataset_ablation.removal_masks over the same export; '
    'every experiment\'s split_counts were verified equal to the IAP experiment before training. The test set is the '
    'full IAP test split in every experiment.',
    'TF-IDF vocabularies and the numeric scaler are refit on each experiment\'s own train subset; thresholds come from '
    'evaluate.select_threshold on that experiment\'s validation subset (SVM: decision_function scores) and the '
    'selected model from evaluate.validation_rank. Test labels never choose anything.',
    'One configuration per family (notebook hyper-parameters), whereas IAP tunes a small grid per family on '
    'validation; SVM is LinearSVC because the 1b check passed.',
    'Seeds 43/44 change only the model seed (TF-IDF is deterministic), so the E-PhishGen seed band is model-seed '
    'noise only; the IAP seed runs also retrain Doc2Vec.',
    'Drops at validation thresholds mix the threshold shift caused by class-ratio changes with ranking quality; '
    'comparison_operating_points.csv sets thresholds on test scores to isolate ranking quality and is diagnostic '
    'only, not deployable performance.',
    'Subject/body were re-read from raw email into this run folder; fields_match_tfidf_run records whether each '
    'split\'s decompressed fields content equals the 1b run\'s (the .gz file hashes always differ because the gzip '
    'header stores a modification time).',
    'Library versions differ from the authors\' Colab environment (see environment).',
]


class DefinitionDrift(iap.ConfigMismatch):
    """Thí nghiệm IAP không cùng định nghĩa, export hoặc split_counts với thí nghiệm của chúng tôi."""


file_sha256 = iap.file_sha256
save_json = iap.save_json
save_csv = iap.save_csv


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def record_ids_digest(frame):
    return hashlib.sha256('\n'.join(frame.RecordId.astype(str)).encode()).hexdigest()


def loaded_code():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def git_state():
    def git(*args):
        result = subprocess.run(['git', *args], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit, changed = git('rev-parse', 'HEAD'), git('status', '--porcelain', '--', *CODE_FILES)
    except Exception:  # không có git: chỉ mất thông tin
        commit = changed = None
    return {'git_commit': commit, 'git_code_dirty': None if changed is None else bool(changed),
            'git_code_changes': changed.splitlines() if changed else []}


# ---------------------------------------------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------------------------------------------

def check_tfidf_run(tfidf_run):
    """Run 1b phải hoàn tất, bước kiểm LinearSVC đạt và linearsvc_check.csv khớp outputs_sha256 của manifest."""
    tfidf_run = Path(tfidf_run)
    manifest_path = tfidf_run / 'manifest.json'
    if not manifest_path.exists():
        raise iap.ConfigMismatch(f'{tfidf_run} is not an E-PhishGen IAP-split run (no manifest.json)')
    manifest = _load_json(manifest_path)
    if manifest.get('status') != 'complete':
        raise iap.ConfigMismatch(f'{manifest_path} does not say status complete')
    if not (manifest.get('linearsvc_check') or {}).get('passed'):
        raise iap.ConfigMismatch(f'{manifest_path}: the LinearSVC check did not pass, so SVM cannot be LinearSVC')
    check = tfidf_run / 'linearsvc_check.csv'
    expected = (manifest.get('outputs_sha256') or {}).get('linearsvc_check.csv')
    if not check.exists() or expected is None or file_sha256(check) != expected:
        raise iap.ConfigMismatch(f'{check} does not match the hash recorded in {manifest_path}')
    reread = manifest.get('reread') or {}
    return {'manifest_sha256': file_sha256(manifest_path), 'linearsvc_check_sha256': expected,
            'linearsvc_mean_abs_delta_f1': manifest['linearsvc_check'].get('mean_abs_delta_f1'),
            'fields_sha256': {split: (reread.get(split) or {}).get('sha256') for split in da.SPLITS},
            'export_sha256': (manifest.get('config') or {}).get('export_sha256')}


def check_iap_ablation(iap_dir, metadata, export_digest):
    """Kiểm mọi thí nghiệm IAP (18) trước khi train. Trả về (kế hoạch {tên: masks, drawn, counts}, pins hash).
    Sai một thí nghiệm là DefinitionDrift nêu tên thí nghiệm đó."""
    iap_dir = Path(iap_dir)
    if not (iap_dir / da.MARKER).exists():
        raise iap.ConfigMismatch(f'{iap_dir} is not a dataset ablation folder (no {da.MARKER})')
    test_digest = record_ids_digest(metadata['test'])
    plan, pins = {}, {}
    for name, definition in da.EXPERIMENTS.items():
        folder = iap_dir / name
        path = folder / 'experiment.json'
        if not path.exists():
            raise DefinitionDrift(f'IAP experiment {name}: {path} is missing')
        stored = _load_json(path)
        if stored.get('status') != 'complete':
            raise DefinitionDrift(f'IAP experiment {name} is not complete (status {stored.get("status")!r})')
        if (folder / 'lock').exists():
            raise DefinitionDrift(f'IAP experiment {name} is locked (another process may be writing it)')
        for key, expected in (('definition', definition), ('definition_version', da.DEFINITION_VERSION),
                              ('export_digest', export_digest)):
            if stored.get(key) != expected:
                raise DefinitionDrift(f'IAP experiment {name}: {key} differs ({stored.get(key)!r} vs {expected!r})')
        if stored.get('test_record_ids_sha256') != test_digest:
            raise DefinitionDrift(f'IAP experiment {name} was scored on other test rows than the export test split')
        missing = [f for f in EXPERIMENT_FILES[1:] if not (folder / f).exists()]
        if missing:
            raise DefinitionDrift(f'IAP experiment {name} lacks {missing}')
        scores_sha256 = file_sha256(folder / 'test_scores.npz')
        if scores_sha256 != stored.get('test_scores_sha256'):
            raise DefinitionDrift(f'IAP experiment {name}: test_scores.npz differs from test_scores_sha256')
        drawn = {}
        masks = da.removal_masks(metadata, definition, drawn)
        counts = da.split_counts(metadata, masks)
        if counts != stored.get('split_counts'):
            raise DefinitionDrift(f'IAP experiment {name}: split_counts differ (ours {counts}, IAP '
                                  f'{stored.get("split_counts")})')
        if (drawn or stored.get('random_control')) and drawn != stored.get('random_control'):
            raise DefinitionDrift(f'IAP experiment {name}: random_control differs (ours {drawn}, IAP '
                                  f'{stored.get("random_control")})')
        plan[name] = {'masks': masks, 'drawn': drawn, 'counts': counts}
        pins[name] = {'experiment_json_sha256': file_sha256(path), 'test_scores_sha256': scores_sha256,
                      'test_overall_sha256': file_sha256(folder / 'test_overall.csv'),
                      'test_by_group_sha256': file_sha256(folder / 'test_by_group.csv')}
    return plan, pins


def config_record(export_hashes, export_digest, iap_pins, tfidf, min_precision):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    return {'kind': 'ephishgen_ablation', 'definition_version': DEFINITION_VERSION,
            'ablation_definition_version': da.DEFINITION_VERSION,
            'experiments': {name: definition for name, definition in da.EXPERIMENTS.items()},
            'models': list(eb.MODELS), 'svm': 'LinearSVC', 'linearsvc_params': iap.LINEARSVC_PARAMS,
            'min_validation_precision': float(min_precision),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'export_sha256': {**export_hashes, 'features_manifest.json': export_digest},
            'iap_ablation_sha256': iap_pins,
            'tfidf_run': {'manifest_sha256': tfidf['manifest_sha256'],
                          'linearsvc_check_sha256': tfidf['linearsvc_check_sha256']},
            'code_sha256': loaded_code(), 'versions': iap.library_versions(),
            'upstream': {'repo': eb.UPSTREAM_REPO, 'commit': eb.UPSTREAM_COMMIT, 'paper': eb.PAPER}}


def check_summarize_config(output, config):
    """--summarize: thư mục phải là run này với cùng export, thí nghiệm IAP và run 1b (code có thể đã đổi sau đó)."""
    marker = Path(output) / iap.MARKER
    if not marker.exists():
        raise iap.ConfigMismatch(f'{output} is not an E-PhishGen ablation folder (no {iap.MARKER})')
    stored = _load_json(marker)
    keys = ('kind', 'export_sha256', 'iap_ablation_sha256', 'tfidf_run', 'experiments')
    changed = [k for k in keys if stored.get(k) != config.get(k)]
    if changed:
        raise iap.ConfigMismatch(f'{output} was run with other inputs ({", ".join(changed)} differ)')


def refuse_overlapping_output(output, *inputs):
    resolved = Path(output).resolve()
    for folder in inputs:
        folder = Path(folder).resolve()
        if resolved == folder or folder in resolved.parents:
            raise iap.ConfigMismatch(f'--output must not be (inside) the input folder {folder}')


def gzip_content_sha256(path):
    import gzip
    digest = hashlib.sha256()
    with gzip.open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def compare_fields(output, tfidf_run, tfidf, reread):
    """Mỗi split: fields của run này có cùng nội dung với run 1b không. So nội dung đã giải nén, vì header gzip ghi
    mtime nên hash file .gz luôn khác giữa hai lần đọc lại. Thiếu file 1b hoặc file không khớp hash manifest 1b: None."""
    result = {}
    for split in da.SPLITS:
        theirs = Path(tfidf_run) / f'fields_{split}.jsonl.gz'
        expected = tfidf['fields_sha256'].get(split)
        if not theirs.exists() or expected is None or file_sha256(theirs) != expected:
            result[split] = {'content_identical': None, 'file_sha256_identical': reread[split]['sha256'] == expected,
                             'note': '1b fields file missing or not matching its manifest hash'}
            continue
        ours_content = gzip_content_sha256(Path(output) / f'fields_{split}.jsonl.gz')
        theirs_content = gzip_content_sha256(theirs)
        result[split] = {'content_identical': ours_content == theirs_content,
                         'file_sha256_identical': reread[split]['sha256'] == expected,
                         'content_sha256': ours_content, 'tfidf_run_content_sha256': theirs_content}
    return result


def stale_experiment_locks(output):
    return [str(Path(output) / name / 'lock') for name in da.EXPERIMENTS if (Path(output) / name / 'lock').exists()]


# ---------------------------------------------------------------------------------------------------------------
# Một thí nghiệm
# ---------------------------------------------------------------------------------------------------------------

def definition_record(name, export_digest):
    """Khoá của thí nghiệm, cùng tên khoá với dataset_ablation.definition_record (doc2vec_epochs = None)."""
    return {'name': name, 'definition': da.EXPERIMENTS[name], 'definition_version': da.DEFINITION_VERSION,
            'export_digest': export_digest, 'doc2vec_epochs': None,
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'source_groups': {**da.SOURCE_GROUPS, 'nazario_pattern': da.NAZARIO_SOURCE.pattern},
            'positive_groups': list(da.POSITIVE_GROUPS), 'legitimate_groups': list(da.LEGITIMATE_GROUPS),
            'detector': DETECTOR, 'detector_definition_version': DEFINITION_VERSION}


def fit_and_score(frames, labels, seed):
    """Fit mỗi biến thể ColumnTransformer một lần trên train của thí nghiệm (NB: tfidf_only, còn lại tfidf_numeric),
    rồi 5 model; trả về {model: điểm validation/test và thông tin}. Không giữ model."""
    from sklearn.exceptions import ConvergenceWarning
    models = iap.build_models(seed, svm_linear=True)
    variants = {name: iap._variant(model) for name, model in models.items()}
    results = {}
    for variant in ('tfidf_only', 'tfidf_numeric'):
        names = [n for n in iap.TRAIN_ORDER if variants[n] == variant]
        started = time.time()
        transformer = eb.build_transformer(models[names[0]])
        X_train = transformer.fit_transform(frames['train'])
        X_val, X_test = transformer.transform(frames['validation']), transformer.transform(frames['test'])
        vocabulary = {step: len(transformer.named_transformers_[step].vocabulary_)
                      for step in ('subject_tfidf', 'text_tfidf')}
        transform_seconds = round(time.time() - started, 1)
        print(f'  {variant}: {X_train.shape[1]} features {vocabulary}, {transform_seconds} s', flush=True)
        for name in names:
            model = models[name]
            started = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)  # 'penalty' của LR (giữ như notebook)
                model.fit(X_train, labels['train'])
            fitted = time.time()
            val_scores, kind = iap.model_scores(model, X_val)
            test_scores, _ = iap.model_scores(model, X_test)
            results[name] = {'validation_scores': val_scores, 'test_scores': test_scores, 'score': kind,
                             'estimator': repr(model), 'variant': variant, 'n_features': int(X_train.shape[1]),
                             'vocabulary': vocabulary,
                             'convergence_warnings': [str(w.message) for w in caught
                                                      if issubclass(w.category, ConvergenceWarning)],
                             'seconds': {'transform': transform_seconds, 'fit': round(fitted - started, 1),
                                         'score': round(time.time() - fitted, 1)}}
            print(f'  {name}: fit {results[name]["seconds"]["fit"]} s', flush=True)
            models[name] = model = None
        del X_train, X_val, X_test, transformer
    return {name: results[name] for name in eb.MODELS}


def choose_thresholds(y_val, results, min_precision):
    """Ngưỡng của từng model chỉ từ nhãn và điểm validation của thí nghiệm; thêm average precision (validation) như
    train.tune_classifiers để validation_rank chọn model."""
    from sklearn.metrics import average_precision_score
    from evaluate import select_threshold
    decisions = {}
    for name, result in results.items():
        scores = result['validation_scores']
        decision = select_threshold(y_val, scores, min_precision)
        decision['average_precision'] = float(average_precision_score(y_val, scores))
        decision['convergence_warning'] = bool(result['convergence_warnings'])
        decisions[name] = decision
    return decisions


def run_experiment(name, plan, features, labels, metadata, export_digest, output, code_at_start, min_precision):
    """Chạy một thí nghiệm (khoá thư mục toàn run đang được giữ). Đã xong cùng định nghĩa thì bỏ qua."""
    from evaluate import validation_rank
    definition = da.EXPERIMENTS[name]
    folder = Path(output) / name
    folder.mkdir(parents=True, exist_ok=True)
    record = definition_record(name, export_digest)
    if da.experiment_state(folder, record, ignore_lock=True) == 'complete':
        print(f'{name}: complete, skipped', flush=True)
        return 'complete'
    try:
        fd = os.open(folder / 'lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'{folder / "lock"} exists: a previous process stopped without releasing it; delete it')
    os.write(fd, f'pid={os.getpid()} started={time.ctime()}\n'.encode())
    os.close(fd)
    started = time.time()
    try:
        if loaded_code() != code_at_start:
            raise RuntimeError('Code files changed after this process started; restart it so results match the code')
        environment = {'versions': iap.library_versions(), 'code_sha256': code_at_start, **git_state()}
        save_json(folder / 'experiment.json', {**record, 'status': 'running', 'started': time.ctime(started),
                                               'environment': environment})
        masks, counts, drawn = plan['masks'], plan['counts'], plan['drawn']
        subset = {split: features[split].loc[~masks[split]].reset_index(drop=True) for split in da.SPLITS}
        y = {split: labels[split][~masks[split]] for split in da.SPLITS}
        test = metadata['test'].reset_index(drop=True)
        if masks['test'].any() or not np.array_equal(y['test'], test.Class.to_numpy()):
            raise RuntimeError('Test rows are not the full, aligned test split')
        print(f'{name}: train {counts["train"]["kept"]}, validation {counts["validation"]["kept"]}', flush=True)
        results = fit_and_score(subset, y, definition['seed'])
        decisions = choose_thresholds(y['validation'], results, min_precision)
        selected = max(decisions, key=lambda model: validation_rank(decisions[model]))
        scores = {model: result['test_scores'] for model, result in results.items()}
        overall, by_group, by_source = da.test_metrics(test, scores, decisions, definition)
        validation = pd.DataFrame([{'Model': model, 'candidate': 0, **decisions[model],
                                    'Estimator': results[model]['estimator'].split('(')[0],
                                    'Score': results[model]['score'], 'Variant': results[model]['variant'],
                                    'n_features': results[model]['n_features']} for model in eb.MODELS])
        save_csv(folder / 'validation_results.csv', validation)
        save_csv(folder / 'test_overall.csv', overall)
        save_csv(folder / 'test_by_group.csv', by_group)
        save_csv(folder / 'test_by_source.csv', by_source)
        tmp = folder / 'test_scores.part.npz'
        np.savez(tmp, **{model: s.astype(np.float32) for model, s in scores.items()})
        os.replace(tmp, folder / 'test_scores.npz')
        finished = time.time()
        save_json(folder / 'experiment.json', {
            **record, 'status': 'complete', 'selected_model': selected,
            'models': {model: {**decision, 'threshold_constraint_met': bool(decision['precision_target_met']),
                               'score': results[model]['score'], 'estimator': results[model]['estimator'],
                               'variant': results[model]['variant'], 'n_features': results[model]['n_features'],
                               'vocabulary': results[model]['vocabulary'],
                               'convergence_warnings': results[model]['convergence_warnings'],
                               'seconds': results[model]['seconds']}
                       for model, decision in decisions.items()},
            'held_out_groups': da.held_out_groups(definition), 'split_counts': counts,
            'split_counts_match_iap': True,
            **({'random_control': drawn} if drawn else {}),
            'test_record_ids_sha256': record_ids_digest(test),
            'test_scores_sha256': file_sha256(folder / 'test_scores.npz'),
            'environment': environment,
            'code_changed_during_run': sorted(f for f, h in loaded_code().items() if h != code_at_start[f]),
            'seconds': {'total': round(finished - started, 1)},
            'started': time.ctime(started), 'finished': time.ctime(finished)})
        print(f'{name}: complete in {(finished - started) / 60:.1f} min, selected {selected}', flush=True)
        return 'complete'
    except Exception as exc:
        save_json(folder / 'experiment.json', {**record, 'status': 'failed', 'error': repr(exc),
                                               'traceback': traceback.format_exc(), 'started': time.ctime(started)})
        raise
    finally:
        (folder / 'lock').unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------
# So sánh với IAP
# ---------------------------------------------------------------------------------------------------------------

def side_tables(folder, completed):
    """test_overall.csv và test_by_group.csv của các thí nghiệm đã xong một phía, kèm cờ model chọn trên validation."""
    overall, by_group = [], []
    for name, stored in completed.items():
        for kind, store in (('test_overall.csv', overall), ('test_by_group.csv', by_group)):
            frame = pd.read_csv(Path(folder) / name / kind)
            frame.insert(0, 'Experiment', name)
            frame['Selected-on-validation'] = frame.Model == stored['selected_model']
            store.append(frame)
    return pd.concat(overall, ignore_index=True), pd.concat(by_group, ignore_index=True)


def overall_long(overall):
    return overall.melt(id_vars=['Experiment', 'Model', 'Scope', 'Selected-on-validation'],
                        value_vars=list(da.COMPARED), var_name='Metric', value_name='Value')


def side_view(frame, keys, value, family, prefix):
    """Một phía, mỗi Experiment × keys: giá trị của họ cố định (model reference chọn trên validation), delta so với
    reference của chính phía đó (trống ở dòng reference), khoảng min/max qua các seed reference và cờ nằm ngoài
    (trống ở chính các seed, hoặc khi có ít hơn 2 seed), cùng model chính thí nghiệm chọn trên validation."""
    fixed = frame[frame.Model == family]
    out = fixed[['Experiment'] + keys + [value]].copy()
    reference = fixed[fixed.Experiment == da.REFERENCE][keys + [value]].rename(columns={value: '_reference'})
    out = out.merge(reference, on=keys, how='left')
    seeds = fixed[fixed.Experiment.isin(da.SEED_RUNS)]
    if seeds.Experiment.nunique() > 1:
        band = seeds.groupby(keys)[value].agg(_min='min', _max='max').reset_index()
        out = out.merge(band, on=keys, how='left')
    else:
        out['_min'] = out['_max'] = np.nan
    own = out.Experiment.isin(da.SEED_RUNS).to_numpy()
    out['_delta'] = (out[value] - out['_reference']).mask(out.Experiment == da.REFERENCE)
    outside = pd.Series(pd.NA, index=out.index, dtype='boolean')
    valid = ~own & out['_min'].notna().to_numpy() & out[value].notna().to_numpy()
    outside[valid] = ((out[value] < out['_min']) | (out[value] > out['_max']))[valid]
    out['_outside'] = outside
    selected = frame[frame['Selected-on-validation'].astype(bool)][['Experiment'] + keys + ['Model', value]]
    out = out.merge(selected.rename(columns={'Model': '_selected', value: '_selected_value'}),
                    on=['Experiment'] + keys, how='left')
    out.insert(1 + len(keys), '_family', family)
    columns = {'_family': f'{prefix}_fixed_family', value: f'{prefix}_{value}', '_delta': f'{prefix}_delta',
               '_min': f'{prefix}_seed_min', '_max': f'{prefix}_seed_max', '_outside': f'{prefix}_outside_seed_range',
               '_selected': f'{prefix}_selected_model', '_selected_value': f'{prefix}_selected_{value}'}
    return out[['Experiment'] + keys + list(columns)].rename(columns=columns)


def build_comparison(ours, theirs, keys, value, families, descriptors=()):
    """Ghép hai phía (chỉ các thí nghiệm đã xong ở phía E-PhishGen); Drop_gap = delta E-PhishGen − delta IAP, mỗi
    delta so với reference và họ cố định của chính phía đó. descriptors: cột mô tả lấy từ phía E-PhishGen."""
    left = side_view(ours, keys, value, families['EPhishGen'], 'EPhishGen')
    right = side_view(theirs, keys, value, families['IAP'], 'IAP')
    merged = left.merge(right, on=['Experiment'] + keys, how='left')
    if descriptors:
        info = ours[ours.Model == families['EPhishGen']][['Experiment'] + keys + list(descriptors)]
        merged = info.merge(merged, on=['Experiment'] + keys, how='right')
    merged['Drop_gap'] = merged['EPhishGen_delta'] - merged['IAP_delta']
    order = {name: i for i, name in enumerate(da.EXPERIMENTS)}
    merged = merged.assign(_order=merged.Experiment.map(order)).sort_values(['_order'] + keys, kind='stable')
    return merged.drop(columns='_order').reset_index(drop=True)


def write_comparison(output, iap_dir, test_metadata):
    """comparison_by_group.csv, comparison_overall.csv, comparison_operating_points.csv. Thư mục IAP chỉ được đọc."""
    output = Path(output)
    ours_completed = da._completed(output)
    if da.REFERENCE not in ours_completed:
        return {'skipped': True, 'reason': 'the E-PhishGen reference experiment is not complete'}
    iap_completed = da._completed(iap_dir)
    families = {'EPhishGen': ours_completed[da.REFERENCE]['selected_model'],
                'IAP': iap_completed[da.REFERENCE]['selected_model']}
    ours_overall, ours_group = side_tables(output, ours_completed)
    iap_overall, iap_group = side_tables(iap_dir, iap_completed)
    by_group = build_comparison(ours_group, iap_group, ['Group'], 'Rate', families,
                                descriptors=('Class', 'held_out', 'Rate-name', 'Count'))
    held = {name: ','.join(stored.get('held_out_groups', [])) for name, stored in ours_completed.items()}
    overall = build_comparison(overall_long(ours_overall), overall_long(iap_overall), ['Scope', 'Metric'], 'Value',
                               families)
    overall.insert(1, 'held_out_groups', overall.Experiment.map(held))
    ours_points = da.operating_points(output, ours_completed, test_metadata)
    iap_points = da.operating_points(iap_dir, iap_completed, test_metadata)
    ours_points = ours_points[ours_points['Primary-view'].astype(bool)]
    iap_points = iap_points[iap_points['Primary-view'].astype(bool)]
    points = build_comparison(ours_points, iap_points, ['Operating-point', 'Target', 'Group'], 'Rate', families,
                              descriptors=('Class', 'held_out', 'Rate-name', 'Support'))
    points.insert(0, 'View', DIAGNOSTIC_VIEW)
    save_csv(output / 'comparison_by_group.csv', by_group)
    save_csv(output / 'comparison_overall.csv', overall)
    save_csv(output / 'comparison_operating_points.csv', points)
    print('Comparison written: ' + ', '.join(COMPARISON_FILES), flush=True)
    return {'skipped': False, 'fixed_families': families, 'experiments': sorted(ours_completed, key=list(
        da.EXPERIMENTS).index)}


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def experiment_statuses(output):
    statuses = {}
    for name in da.EXPERIMENTS:
        path = Path(output) / name / 'experiment.json'
        statuses[name] = _load_json(path).get('status', '?') if path.exists() else 'pending'
    return statuses


def load_reread_metadata(export, metadata):
    """Metadata cho run_reread (RecordId, Location, _dedup_key dạng str như ephishgen_iap.load_metadata), phải cùng
    thứ tự và nhãn với metadata của dataset_ablation.load_metadata."""
    metas = iap.load_metadata(export)
    for split in da.SPLITS:
        ours = metadata[split]
        if not (metas[split].RecordId.to_numpy() == ours.RecordId.astype(str).to_numpy()).all() or \
                not np.array_equal(metas[split].Class.to_numpy(), ours.Class.to_numpy()):
            raise iap.ConfigMismatch(f'{split}_metadata.csv is read differently by the two loaders')
    return metas


def build_all_features(output, metas):
    features = {}
    for split in da.SPLITS:
        subjects, texts = iap.load_fields(output, split, metas[split])
        features[split] = iap.build_features(subjects, texts)
        del subjects, texts
        print(f'  {split}: features built ({len(features[split])} rows)', flush=True)
    return features


def summarize_all(output, iap_dir, test_metadata):
    """dataset_ablation.summarize trên thư mục này rồi bảng so sánh; trả về (tên file đã ghi, thông tin so sánh)."""
    if not da._completed(output):
        return [], {'skipped': True, 'reason': 'no completed experiment'}
    written = da.summarize(output, test_metadata)
    info = write_comparison(output, iap_dir, test_metadata)
    if info['skipped']:
        print(f'Comparison skipped: {info["reason"]}', flush=True)
        for name in COMPARISON_FILES:
            (Path(output) / name).unlink(missing_ok=True)
    else:
        written = written + list(COMPARISON_FILES)
    return written, info


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Ablation bỏ từng nguồn cho baseline TF-IDF của E-PhishGen (xem README)')
    parser.add_argument('--export', type=Path, required=True, help='Thư mục train.py --features-only (split v6)')
    parser.add_argument('--iap-ablation', type=Path, required=True, help='Thư mục ablation IAP đã xong (chỉ đọc)')
    parser.add_argument('--tfidf-run', type=Path, required=True, help='Run 1b ephishgen_iap.py đã xong (chỉ đọc)')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_ephishgen_ablation/')
    parser.add_argument('--experiments', nargs='+', metavar='NAME', choices=list(da.EXPERIMENTS),
                        help='Chỉ chạy các thí nghiệm này (mặc định: cả 18)')
    parser.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                        help='Số tiến trình parse email khi đọc lại (không đổi kết quả)')
    parser.add_argument('--summarize', action='store_true', help='Chỉ tổng hợp và so sánh các thí nghiệm đã xong')
    args = parser.parse_args(argv)
    if args.summarize and args.experiments:
        parser.error('--experiments only applies to training runs')
    # Như dataset_ablation: mọi thí nghiệm chạy với PYTHONHASHSEED=0.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    if not args.summarize:
        try:
            eb.require_nltk()
        except RuntimeError as exc:
            print(f'Error: {exc}', file=sys.stderr)
            return 3
    import train
    output = Path(args.output)
    try:
        refuse_overlapping_output(output, args.export, args.iap_ablation, args.tfidf_run)
        export_hashes = iap.check_export(args.export)
        export_digest = file_sha256(Path(args.export) / 'features_manifest.json')
        metadata, _ = da.load_metadata(args.export)
        tfidf = check_tfidf_run(args.tfidf_run)
        print('Checking the IAP ablation experiments', flush=True)
        plan, iap_pins = check_iap_ablation(args.iap_ablation, metadata, export_digest)
        config = config_record(export_hashes, export_digest, iap_pins, tfidf, train.MIN_VALIDATION_PRECISION)
        if args.summarize:
            check_summarize_config(output, config)
            state = 'summarize'
        else:
            state = iap.claim_output(output, config)
        lock = rep.acquire_lock(output)
    except (iap.ConfigMismatch, FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    started = time.time()
    manifest_path = output / 'manifest.json'
    manifest = None  # None: chưa có gì để ghi (ví dụ từ chối vì khoá cũ), không ghi đè manifest trước
    failed = []
    try:
        stale = stale_experiment_locks(output)
        if stale:
            print(f'Refused: stale experiment lock(s) from a stopped process: {", ".join(stale)}; delete them if no '
                  'process is running on this folder', file=sys.stderr)
            return 2
        previous = _load_json(manifest_path) if manifest_path.exists() else {}
        environment = {**iap.library_versions(), **git_state(), 'cpu_count': os.cpu_count(), 'workers': args.workers}
        manifest = {'status': 'incomplete', 'config': config,
                    'inputs': {'export': str(args.export), 'iap_ablation': str(args.iap_ablation),
                               'tfidf_run': str(args.tfidf_run)},
                    'environment': environment, 'tfidf_run': tfidf, 'deviations': DEVIATIONS}
        if args.summarize and 'config' in previous:
            # Cấu hình/môi trường là của lần train; code và thư viện lúc tổng hợp ghi riêng.
            manifest.update({'config': previous['config'], 'environment': previous.get('environment'),
                             'summarize_environment': {**environment, 'code_sha256': config['code_sha256'],
                                                       'versions': config['versions']}})
        for key in ('reread', 'fields_match_tfidf_run'):
            if key in previous:
                manifest[key] = previous[key]
        print(f'{state} run in {output}', flush=True)
        if not args.summarize:
            metas = load_reread_metadata(args.export, metadata)
            print('Re-reading raw email by Location', flush=True)
            manifest['reread'] = iap.run_reread(output, metas, args.workers)
            if 'fields_match_tfidf_run' not in manifest:  # so một lần (giải nén khoảng 1 GB)
                manifest['fields_match_tfidf_run'] = compare_fields(output, args.tfidf_run, tfidf, manifest['reread'])
            print('Fields content identical to the 1b run: '
                  f'{ {s: v["content_identical"] for s, v in manifest["fields_match_tfidf_run"].items()} }', flush=True)
            selected = args.experiments or list(da.EXPERIMENTS)
            records = {name: definition_record(name, export_digest) for name in selected}
            pending = [n for n in selected
                       if da.experiment_state(output / n, records[n], ignore_lock=True) != 'complete']
            print(f'{len(selected) - len(pending)} of {len(selected)} selected experiments already complete',
                  flush=True)
            if pending:
                labels = {split: metadata[split].Class.to_numpy(dtype=int) for split in da.SPLITS}
                print('Building cleaned features for every row', flush=True)
                features = build_all_features(output, metas)
                for name in selected:
                    try:
                        run_experiment(name, plan[name], features, labels, metadata, export_digest, output,
                                       config['code_sha256'], train.MIN_VALIDATION_PRECISION)
                    except da.DefinitionMismatch:
                        raise
                    except Exception as exc:  # một thí nghiệm lỗi không được dừng cả hàng đợi dài
                        failed.append(name)
                        print(f'{name}: FAILED ({exc!r}); see {output / name / "experiment.json"}', flush=True)
                del features
            if failed:
                print(f'Failed experiments: {", ".join(failed)}', flush=True)
        written, comparison = summarize_all(output, args.iap_ablation, metadata['test'])
        statuses = experiment_statuses(output)
        manifest.update({'experiments': statuses, 'failed_this_invocation': failed, 'comparison': comparison,
                         'outputs_sha256': {name: file_sha256(output / name) for name in written
                                            if name.endswith('.csv')}})
        any_failed = bool(failed) or any(s == 'failed' for s in statuses.values())
        if any_failed:
            manifest['status'] = 'incomplete'
        elif all(s == 'complete' for s in statuses.values()) and not comparison.get('skipped', True):
            manifest['status'] = 'complete'
        else:
            manifest['status'] = 'partial'
        print(f'Status: {manifest["status"]} ({sum(s == "complete" for s in statuses.values())} of '
              f'{len(statuses)} experiments complete)', flush=True)
        return 1 if any_failed else 0
    except (iap.RereadFailed, iap.ConfigMismatch, da.DefinitionMismatch) as exc:
        manifest = manifest if manifest is not None else {'config': config}
        manifest.update({'status': 'refused', 'refusal': str(exc)})
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:  # lỗi ngoài dự kiến (ví dụ khi tổng hợp): ghi lại thay vì để manifest cũ
        manifest = manifest if manifest is not None else {'config': config}
        manifest.update({'status': 'error', 'error': repr(exc), 'traceback': traceback.format_exc()})
        try:
            manifest['experiments'] = experiment_statuses(output)
        except Exception:  # không đọc được trạng thái: vẫn ghi lỗi chính
            pass
        print(f'Error: {exc!r}', file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    finally:
        if manifest is not None:
            manifest['last_invocation'] = {'mode': state, 'experiments': args.experiments,
                                           'started': time.ctime(started), 'finished': time.ctime(),
                                           'seconds': round(time.time() - started, 1)}
            save_json(manifest_path, manifest)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    sys.exit(main())
