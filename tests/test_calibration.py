"""Test offline cho calibration.py: Brier/ECE/log loss so với tính tay, bin rỗng, lát một lớp, Platt/isotonic chỉ fit
trên validation và bản JSON tái tạo đúng sklearn, rồi chạy toàn bộ trên một thế giới tổng hợp (export, hai run IAP
nhỏ, run DistilBERT, run E-PhishGen, run 3a/3b đóng băng/tăng cường/DistilBERT có results.csv dựng bằng chính
external_test/phishfuzzer_test/distilbert_external). Kiểm mọi dòng từ chối của bảng I/O trong spec (exit 2, không ghi
gì)."""
import hashlib
import json
import pickle
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import calibration as cal  # noqa: E402
import distilbert_external as dx  # noqa: E402
import external_test as et  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402
import preprocess  # noqa: E402

DIM = 4
N_SPLIT = 240
SOURCES = (('EPVME', 1), ('phishing_pot', 1), ('20051114.mbox', 1), ('enron', 0), ('CEAS_08.csv', 0),
           ('trec07p', 0), ('enron', 0), ('trec07p', 0))
IAP_THRESHOLDS = {'iap': {'MLP': 0.5, 'XGBoost': 0.45}, 'augment': {'MLP': 0.4}}
PRIMARY_MODELS = {'IAP': 'MLP', 'EPhishGen': 'MLP'}
RESAMPLES = 30


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flip_last_byte(path):
    content = bytearray(Path(path).read_bytes())
    content[-1] ^= 1
    Path(path).write_bytes(bytes(content))


def write_json(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# ---------------------------------------------------------------------------------------------------------------
# Thế giới tổng hợp
# ---------------------------------------------------------------------------------------------------------------

def split_meta(split):
    rows = []
    for i in range(N_SPLIT):
        source, cls = SOURCES[i % len(SOURCES)]
        rows.append({'RecordId': f'{split[0]}{i}', 'Source': source, 'Location': f'x:{split}:{i}', 'Class': cls,
                     '_dedup_key': f'k{split}{i}', '_group': f'{split}{i // 3}'})
    return pd.DataFrame(rows)


def build_export(root):
    export = Path(root) / 'export'
    export.mkdir(parents=True)
    files = {}
    for split in ('train', 'validation', 'test'):
        split_meta(split).to_csv(export / f'{split}_metadata.csv', index=False)
        files[f'{split}_metadata.csv'] = sha256(export / f'{split}_metadata.csv')
    write_json(export / 'features_manifest.json', {'files': files})
    return export


def build_iap_run(root, name, seed, models):
    """Run IAP tổng hợp vượt et.check_iap_static, validation/test là đúng các dòng của export."""
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    from evaluate import classification_metrics, positive_scores
    import pipeline_cache
    rng = np.random.default_rng(seed)
    run = Path(root) / name
    model_dir = run / 'dumped_models' / 'classification'
    model_dir.mkdir(parents=True)
    names = list(preprocess.BASELINE_FEATURE_NAMES)
    width = DIM + len(names)
    arrays = {}
    for split in ('validation', 'test'):
        meta = split_meta(split)
        y = meta.Class.to_numpy()
        X = rng.normal(size=(N_SPLIT, width)).astype(np.float32)
        X[:, 0] += 1.2 * y
        X[:, 1] += 0.8 * y
        arrays[split] = (X, y)
        np.save(run / f'data_X_{split}.npy', X, allow_pickle=False)
        np.save(run / f'data_y_{split}.npy', y.astype(np.int64), allow_pickle=False)
        meta.to_csv(run / f'{split}_metadata.csv', index=False)
    X_fit = rng.normal(size=(400, width)).astype(np.float32)
    y_fit = (rng.random(400) < 0.3).astype(int)
    X_fit[:, 0] += 2.5 * y_fit
    fitted = {}
    for model in models:
        if model == 'MLP':
            fitted[model] = MLPClassifier(hidden_layer_sizes=(5,), max_iter=300, random_state=seed).fit(X_fit, y_fit)
        else:
            fitted[model] = XGBClassifier(n_estimators=10, max_depth=2, n_jobs=1, random_state=0).fit(X_fit, y_fit)
        with open(model_dir / f'{model}.pkl', 'wb') as handle:
            pickle.dump(fitted[model], handle)
    X, y = arrays['test']
    thresholds = IAP_THRESHOLDS[name]
    pd.DataFrame([{'Model': m, **classification_metrics(y, positive_scores(fitted[m], X), thresholds[m]),
                   'Threshold': thresholds[m]} for m in models]).to_csv(run / 'evaluation_results.csv', index=False)
    artifacts = ['data_X_validation.npy', 'data_y_validation.npy', 'validation_metadata.csv', 'data_X_test.npy',
                 'data_y_test.npy', 'test_metadata.csv'] + [f'dumped_models/classification/{m}.pkl' for m in models]
    manifest = {'status': 'complete', 'schema_version': 2, 'selected_model': 'MLP', 'test_used_for_selection': False,
                'models': {m: {'file': f'{m}.pkl', 'threshold': thresholds[m]} for m in models},
                'settings': {'lemmatization': False, 'doc2vec_dim': DIM, 'feature_names': names,
                             'preprocessing': {'signature': pipeline_cache.preprocessing_signature()[0]}},
                'artifacts': {a: sha256(run / a) for a in artifacts}}
    write_json(model_dir / 'run_manifest.json', manifest)
    return run


def rehash_iap(run):
    path = et.iap_manifest_path(run)
    manifest = read_json(path)
    manifest['artifacts'] = {a: sha256(Path(run) / a) for a in manifest['artifacts']}
    write_json(path, manifest)


def build_distilbert_run(root):
    """Run 4a tổng hợp: margin quá tự tin (lệch hiệu chỉnh), ngưỡng = select_threshold trên validation."""
    from evaluate import classification_metrics, select_threshold
    rng = np.random.default_rng(21)
    run = Path(root) / 'distilbert'
    run.mkdir(parents=True)
    frames = {}
    for split in ('validation', 'test'):
        meta = split_meta(split)
        y = meta.Class.to_numpy()
        margin = 6.0 * (2 * y - 1) * rng.random(N_SPLIT) + rng.normal(0, 3, N_SPLIT)
        frame = meta[['RecordId', 'Source', 'Class']].copy()
        frame['DistilBERT'] = expit(margin)
        frame['DistilBERT_margin'] = margin
        frame.to_csv(run / f'{split}_scores.csv.gz', index=False, compression='gzip')
        frames[split] = pd.read_csv(run / f'{split}_scores.csv.gz', float_precision='round_trip')
    val, test = frames['validation'], frames['test']
    threshold = float(select_threshold(val.Class.to_numpy(), val.DistilBERT.to_numpy(), 0.9)['threshold'])
    pd.DataFrame([{'Model': 'DistilBERT', **classification_metrics(test.Class.to_numpy(), test.DistilBERT.to_numpy(),
                                                                   threshold), 'Threshold': threshold}]
                 ).to_csv(run / 'evaluation_results.csv', index=False)
    pd.DataFrame([{'Model': 'DistilBERT', 'threshold': threshold}]).to_csv(run / 'validation_results.csv', index=False)
    write_distilbert_config(run, {'config': {'kind': 'distilbert_baseline'}, 'status': 'complete',
                                  'test_used_for_selection': False, 'selected_epoch': 2,
                                  'threshold': {'threshold': threshold}})
    return run


def write_distilbert_config(run, state=None):
    path = Path(run) / 'run_config.json'
    state = state if state is not None else read_json(path)
    state['outputs_sha256'] = {n: sha256(Path(run) / n) for n in ('validation_scores.csv.gz', 'test_scores.csv.gz',
                                                                  'evaluation_results.csv', 'validation_results.csv')}
    write_json(path, state)


def build_ephishgen_run(root, export):
    from evaluate import classification_metrics, select_threshold
    rng = np.random.default_rng(31)
    run = Path(root) / 'tfidf'
    (run / 'scores').mkdir(parents=True)
    arrays = {}
    for split in ('validation', 'test'):
        y = split_meta(split).Class.to_numpy()
        arrays[split] = np.clip(0.35 * y + rng.normal(0.35, 0.18, N_SPLIT), 0, 1)
    np.savez(run / 'scores' / 'MLP.npz', validation_scores=arrays['validation'], test_scores=arrays['test'])
    write_json(run / 'scores' / 'MLP.json', {'model': 'MLP', 'sha256': sha256(run / 'scores' / 'MLP.npz')})
    meta = split_meta('test')
    frame = meta[['RecordId', 'Source', 'Class']].copy()
    frame['MLP'] = arrays['test']
    frame.to_csv(run / 'test_scores.csv.gz', index=False, compression='gzip')
    y_val = split_meta('validation').Class.to_numpy()
    threshold = float(select_threshold(y_val, arrays['validation'], 0.9)['threshold'])
    pd.DataFrame([{'Model': 'MLP', 'threshold': threshold}]).to_csv(run / 'validation_results.csv', index=False)
    pd.DataFrame([{'Model': 'MLP', **classification_metrics(meta.Class.to_numpy(), arrays['test'], threshold),
                   'Threshold': threshold}]).to_csv(run / 'evaluation_results.csv', index=False)
    export_hashes = read_json(Path(export) / 'features_manifest.json')['files']
    write_json(run / 'manifest.json', {'status': 'complete', 'config': {'export_sha256': export_hashes}})
    rehash_ephishgen(run)
    return run, threshold


def rehash_ephishgen(run):
    manifest = read_json(Path(run) / 'manifest.json')
    manifest['outputs_sha256'] = {n: sha256(Path(run) / n) for n in ('validation_results.csv',
                                                                     'evaluation_results.csv', 'test_scores.csv.gz')}
    write_json(Path(run) / 'manifest.json', manifest)


def ephishllm_rows(n=120):
    languages = np.array(['en', 'en', 'it', 'de', 'fr'])[np.arange(n) % 5]
    return pd.DataFrame({'row': np.arange(n), 'type': (np.arange(n) % 2).astype(int), 'Language': languages,
                         'Slice': [et.language_slice(lang) for lang in languages]})


def phishfuzzer_rows():
    plan = [('Phishing', 'manual')] * 10 + [('Valid', 'manual')] * 10 + [('Spam', 'manual')] * 3 + \
        [('Spam', 'warranted')] * 2
    rows = []
    for number, (kind_type, family) in enumerate(plan, start=1):
        lang = 'de' if number % 4 == 0 else 'en'
        rows.append({'No.': number, 'kind': 'seed', 'Original_ID': number, 'Type': kind_type, 'seed_family': family,
                     'Language': lang, 'Lang': pf.language_slice(lang), 'Entity_Type': '', 'Length_Type': ''})
    number = 100
    for seed in list(rows):
        if seed['seed_family'] != 'manual':
            continue
        for entity, length in (('well_known', 'short'), ('fabricated', 'medium'), ('well_known', 'long')):
            rows.append({**seed, 'No.': number, 'kind': 'rephrased', 'Original_ID': seed['No.'],
                         'Entity_Type': entity, 'Length_Type': length})
            number += 1
    return pd.DataFrame(rows)


def variant_frames(dataset, columns, seed):
    """scores.csv.gz cho mọi biến thể: mỗi cột điểm là nhiễu + tín hiệu nhãn, biến thể chính tách tốt hơn."""
    rng = np.random.default_rng(seed)
    if dataset == 'ephishllm':
        kept, variants, axis, primary = ephishllm_rows(), et.VARIANTS, 'placeholder', et.PRIMARY_VARIANT
        y = kept.type.to_numpy()
    else:
        kept, variants, axis, primary = phishfuzzer_rows(), pf.VARIANTS, 'url', pf.PRIMARY_VARIANT
        y = (kept.Type == 'Phishing').to_numpy(dtype=int)
    noise = {c: rng.normal(0.3, 0.2, size=len(kept)) for c in columns}
    parts = []
    for variant in variants:
        part = kept.copy()
        part[axis], part['header'] = variant
        shift = 0.25 * y * (variant == primary)
        for column in columns:
            if column == 'DistilBERT_margin':
                part[column] = 5.0 * (noise['DistilBERT'] - 0.3) + 4.0 * y + 3.0 * shift
            elif column == 'DistilBERT':
                part[column] = expit(5.0 * (noise['DistilBERT'] - 0.3) + 4.0 * y + 3.0 * shift)
            else:
                part[column] = np.clip(0.35 * y + noise[column] + shift, 0, 1)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def write_external_run(run, dataset, frame, thresholds, iap_run):
    run.mkdir(parents=True)
    frame.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    table = (et if dataset == 'ephishllm' else pf).results_table(frame, thresholds, PRIMARY_MODELS)
    et.save_csv(run / 'results.csv', table)
    kept = int(frame.groupby([frame.columns[4 if dataset == 'ephishllm' else 9], 'header']).size().iloc[0])
    write_json(run / 'manifest.json', {
        'status': 'complete', 'config': {'kind': 'external_test', 'dataset': dataset,
                                         'iap_run_sha256': et.iap_pins(iap_run)},
        'thresholds': thresholds, 'primary_models': PRIMARY_MODELS, 'overlap': {'kept': kept}})
    rehash_external(run)


def rehash_external(run):
    manifest = read_json(Path(run) / 'manifest.json')
    manifest['outputs_sha256'] = {n: sha256(Path(run) / n) for n in ('scores.csv.gz', 'results.csv')}
    write_json(Path(run) / 'manifest.json', manifest)


def build_externals(root, world):
    ephishgen_t = world['ephishgen_threshold']
    frozen_t = {'IAP': dict(IAP_THRESHOLDS['iap']), 'EPhishGen': {'MLP': ephishgen_t}}
    augment_t = {'IAP': dict(IAP_THRESHOLDS['augment']), 'EPhishGen': {'MLP': ephishgen_t}}
    distil_t = read_json(world['distilbert_run'] / 'run_config.json')['threshold']['threshold']
    out = {'external_augment': Path(root) / 'ext_aug', 'distilbert_external': Path(root) / 'distil_ext'}
    distil_state = {'config': {'kind': dx.KIND, 'distilbert_run': {
        'run_config_sha256': sha256(world['distilbert_run'] / 'run_config.json'), 'threshold': distil_t},
        'datasets': {}}, 'status': 'complete', 'outputs_sha256': {}}
    for index, dataset in enumerate(('ephishllm', 'phishfuzzer')):
        frozen = Path(root) / f'{dataset}_frozen'
        write_external_run(frozen, dataset, variant_frames(dataset, ['IAP:MLP', 'IAP:XGBoost', 'EPhishGen:MLP'],
                                                           50 + index), frozen_t, world['iap_run'])
        out[f'{dataset}_run'] = frozen
        write_external_run(out['external_augment'] / dataset, dataset,
                           variant_frames(dataset, ['IAP:MLP', 'EPhishGen:MLP'], 60 + index), augment_t,
                           world['augment_run'])
        sub = out['distilbert_external'] / dataset
        sub.mkdir(parents=True)
        frame = variant_frames(dataset, ['DistilBERT', 'DistilBERT_margin'], 70 + index)
        frame.to_csv(sub / 'scores.csv.gz', index=False, compression='gzip')
        data = dx.EphishllmData if dataset == 'ephishllm' else dx.PhishfuzzerData
        et.save_csv(sub / 'results.csv', data.results(frame, distil_t))
        distil_state['config']['datasets'][dataset] = {'manifest_sha256': sha256(frozen / 'manifest.json')}
    write_json(out['distilbert_external'] / 'run_config.json', distil_state)
    rehash_distil_external(out['distilbert_external'])
    return out


def rehash_distil_external(run):
    state = read_json(Path(run) / 'run_config.json')
    state['outputs_sha256'] = {f'{d}/{f}': sha256(Path(run) / d / f) for d in ('ephishllm', 'phishfuzzer')
                               for f in ('scores.csv.gz', 'results.csv')}
    write_json(Path(run) / 'run_config.json', state)


def repoint_distil_external(world, dataset):
    """Run DistilBERT ngoài vẫn trỏ đúng manifest 3a/3b sau khi manifest đó bị sửa (chỉ phép kiểm sau bắt được)."""
    path = world['distilbert_external'] / 'run_config.json'
    state = read_json(path)
    state['config']['datasets'][dataset]['manifest_sha256'] = sha256(world[f'{dataset}_run'] / 'manifest.json')
    write_json(path, state)


WORLD_KEYS = ('export', 'iap_run', 'augment_run', 'distilbert_run', 'tfidf_run', 'ephishllm_run', 'phishfuzzer_run',
              'external_augment', 'distilbert_external')


def build_world(root):
    root = Path(root)
    root.mkdir(parents=True)
    world = {'root': root, 'export': build_export(root)}
    world['iap_run'] = build_iap_run(root, 'iap', 5, ('MLP', 'XGBoost'))
    world['augment_run'] = build_iap_run(root, 'augment', 6, ('MLP',))
    world['distilbert_run'] = build_distilbert_run(root)
    world['tfidf_run'], world['ephishgen_threshold'] = build_ephishgen_run(root, world['export'])
    world.update(build_externals(root, world))
    return world


def copy_world(world, target):
    shutil.copytree(world['root'], target)
    return {**world, 'root': Path(target),
            **{k: Path(target) / Path(world[k]).relative_to(world['root']) for k in WORLD_KEYS}}


def run_world(world, output, **overrides):
    kwargs = {k: world[k] for k in WORLD_KEYS}
    kwargs['resamples'] = RESAMPLES
    kwargs.update(overrides)
    with mock.patch.object(cal, 'git_commit', return_value=None):
        return quiet(cal.run, output, **kwargs)


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class MetricsTest(unittest.TestCase):
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.15, 0.85, 0.95])

    def test_values_against_hand_computation(self):
        m = cal.point_metrics(self.y, self.p)
        self.assertAlmostEqual(m['Brier'], (0.0025 + 0.0225 + 0.7225 + 0.0225 + 0.0025) / 5, places=12)
        # bin 1: 0.05 (gap 0.05); bin 2: 0.15, 0.15 (mean 0.15, frac 0.5); bin 9: 0.85; bin 10: 0.95
        self.assertAlmostEqual(m['ECE'], (1 * 0.05 + 2 * 0.35 + 1 * 0.15 + 1 * 0.05) / 5, places=12)
        expected_loss = -np.mean(np.log([0.95, 0.85, 0.15, 0.85, 0.95]))
        self.assertAlmostEqual(m['Log_loss'], expected_loss, places=12)
        self.assertEqual((m['n'], m['n_positive'], m['Empty_bins']), (5, 3, 6))
        self.assertAlmostEqual(m['Positive_rate'], 0.6)
        self.assertAlmostEqual(m['Mean_score'], self.p.mean())
        self.assertAlmostEqual(m['ROC-AUC'], 5.5 / 6)  # 6 cặp, một cặp hoà (0.15, 0.15)

    def test_bin_edges_and_empty_bins(self):
        np.testing.assert_array_equal(cal.bin_index([0.0, 0.0999, 0.1, 0.5, 0.95, 1.0]), [0, 0, 1, 5, 9, 9])
        bins = cal.reliability_bins(self.y, self.p)
        self.assertEqual(len(bins), cal.N_BINS)
        self.assertEqual(bins.Count.tolist(), [1, 2, 0, 0, 0, 0, 0, 0, 1, 1])
        empty = bins[bins.Count == 0]
        self.assertTrue(empty.Mean_score.isna().all() and empty.Positive_fraction.isna().all())
        self.assertTrue(empty.Abs_gap.isna().all())
        row = bins[bins.Bin == 2].iloc[0]
        self.assertAlmostEqual(row.Mean_score, 0.15)
        self.assertAlmostEqual(row.Positive_fraction, 0.5)
        self.assertEqual((row.Low, row.High), (0.1, 0.2))
        # ECE from the bins table (non-empty only) equals the metric
        full = bins[bins.Count > 0]
        self.assertAlmostEqual((full.Count * full.Abs_gap).sum() / 5, cal.point_metrics(self.y, self.p)['ECE'])
        # clipping only for log loss: a perfect 0/1 score gives log loss of EPS order, not inf
        self.assertLess(cal.point_metrics([0, 1], [0.0, 1.0])['Log_loss'], 1e-12)
        self.assertAlmostEqual(cal.point_metrics([1], [0.0])['Log_loss'], -np.log(1e-15), places=6)

    def test_single_class_slice_reports_brier_ece_and_nan_auc(self):
        m = cal.point_metrics([1, 1, 1], [0.9, 0.7, 0.95])
        self.assertTrue(np.isnan(m['ROC-AUC']))
        self.assertAlmostEqual(m['Brier'], (0.01 + 0.09 + 0.0025) / 3)
        self.assertAlmostEqual(m['ECE'], (0.3 + 0.1 + 0.05) / 3)

    def test_integer_weights_equal_repeated_rows(self):
        weights = np.array([2, 0, 1, 3, 1])
        brier, ece = cal.weighted_brier_ece(self.y, self.p, cal.bin_index(self.p), weights)
        repeated = cal.point_metrics(np.repeat(self.y, weights), np.repeat(self.p, weights))
        self.assertAlmostEqual(brier, repeated['Brier'], places=12)
        self.assertAlmostEqual(ece, repeated['ECE'], places=12)


class CalibratorTest(unittest.TestCase):
    def synthetic(self, n=800, seed=0):
        rng = np.random.default_rng(seed)
        y = (rng.random(n) < 0.3).astype(int)
        z = 4.0 * (2 * y - 1) + rng.normal(0, 3, n)  # over-confident
        return y, expit(z), z

    def test_platt_and_isotonic_json_reproduce_sklearn(self):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        y, p, z = self.synthetic()
        spec = {'key': 'm', 'platt_input': 'logit'}
        fitted = cal.fit_calibrators(spec, {'p': p}, y)
        reference = LogisticRegression(C=np.inf, max_iter=1000).fit(cal.logit(p).reshape(-1, 1), y)
        self.assertAlmostEqual(fitted['platt']['coef'], float(reference.coef_[0, 0]), places=8)
        self.assertAlmostEqual(fitted['platt']['intercept'], float(reference.intercept_[0]), places=8)
        y2, p2, z2 = self.synthetic(seed=1)
        np.testing.assert_allclose(cal.apply_platt(fitted['platt'], cal.logit(p2)),
                                   reference.predict_proba(cal.logit(p2).reshape(-1, 1))[:, 1], atol=1e-12)
        iso = IsotonicRegression(out_of_bounds='clip').fit(p, y)
        outside = np.r_[p2, -0.5, 1.5, 0.0, 1.0]
        np.testing.assert_allclose(cal.apply_isotonic(fitted['isotonic'], outside), iso.predict(outside), atol=1e-12)
        self.assertEqual(json.loads(json.dumps(fitted)), fitted)  # pure JSON, no pickle
        # recalibration on the fitting data lowers Brier and ECE (in-sample diagnostics)
        sample = fitted['validation_in_sample']
        self.assertLess(sample['platt']['Brier'], sample['raw']['Brier'])
        self.assertLess(sample['isotonic']['ECE'], sample['raw']['ECE'])

    def test_distilbert_platt_uses_the_margin(self):
        y, p, z = self.synthetic()
        p_saturated = np.where(z > 30, 1.0, p)
        fitted = cal.fit_calibrators({'key': 'd', 'platt_input': 'margin'}, {'p': p_saturated, 'z': z}, y)
        self.assertIn('margin', fitted['platt']['input'])
        from sklearn.linear_model import LogisticRegression
        reference = LogisticRegression(C=np.inf, max_iter=1000).fit(z.reshape(-1, 1), y)
        self.assertAlmostEqual(fitted['platt']['coef'], float(reference.coef_[0, 0]), places=8)

    def test_bootstrap_deltas_share_resamples(self):
        y, p, z = self.synthetic(n=300)
        units = np.arange(300) // 3
        draws, clusters = cal.bootstrap_draws(y, units, {'a': p, 'b': p}, resamples=50, seed=0)
        self.assertEqual(clusters, 100)
        np.testing.assert_array_equal(draws['a']['Brier'], draws['b']['Brier'])  # same weights for every arm
        again, _ = cal.bootstrap_draws(y, units, {'a': p}, resamples=50, seed=0)
        np.testing.assert_array_equal(again['a']['ECE'], draws['a']['ECE'])  # deterministic


# ---------------------------------------------------------------------------------------------------------------
# Chạy toàn bộ và từ chối
# ---------------------------------------------------------------------------------------------------------------

class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='cal_'))
        cls.world = build_world(cls.tmp / 'world')
        cls.output = cls.tmp / 'out'
        cls.calls = []
        real_platt, real_isotonic = cal.fit_platt, cal.fit_isotonic

        def platt(x, y, name):
            cls.calls.append(('platt', np.array(x), np.array(y)))
            return real_platt(x, y, name)

        def isotonic(p, y):
            cls.calls.append(('isotonic', np.array(p), np.array(y)))
            return real_isotonic(p, y)

        with mock.patch.object(cal, 'fit_platt', side_effect=platt), \
                mock.patch.object(cal, 'fit_isotonic', side_effect=isotonic):
            cls.code, cls.log = run_world(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        return copy_world(self.world, self.tmp / name)

    def assert_refused(self, world, name, pattern=None):
        output = world['root'] / 'out'
        code, log = run_world(world, output)
        self.assertEqual(code, 2, f'{name}: {log}')
        self.assertIn('Refused', log)
        if pattern:
            self.assertRegex(log, pattern)
        self.assertFalse(output.exists(), f'{name}: output was written')
        return log

    def validation_scores(self):
        """Điểm validation của mỗi model, tính độc lập từ thế giới."""
        from evaluate import positive_scores
        out = {}
        for key, run, model in (('IAP MLP', 'iap_run', 'MLP'), ('IAP XGBoost', 'iap_run', 'XGBoost'),
                                ('Augmented MLP', 'augment_run', 'MLP')):
            X = np.load(self.world[run] / 'data_X_validation.npy')
            out[key] = positive_scores(et.load_iap_model(self.world[run], {'file': f'{model}.pkl'}), X)
        frame = pd.read_csv(self.world['distilbert_run'] / 'validation_scores.csv.gz', float_precision='round_trip')
        out['DistilBERT'] = frame.DistilBERT_margin.to_numpy()
        with np.load(self.world['tfidf_run'] / 'scores' / 'MLP.npz') as archive:
            out['E-PhishGen MLP'] = archive['validation_scores']
        return out

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        for name in cal.OUTPUT_FILES + (cal.CONFIG,):
            self.assertTrue((self.output / name).exists(), name)
        plots = sorted(p.name for p in (self.output / cal.PLOT_DIR).iterdir())
        self.assertEqual(plots, sorted(['reliability_v6_test_all.png', 'reliability_ephishllm_all.png',
                                        'reliability_ephishllm_en.png', 'reliability_ephishllm_non_en.png',
                                        'reliability_phishfuzzer_manual_seed.png',
                                        'reliability_phishfuzzer_rephrased.png']))
        state = read_json(self.output / cal.CONFIG)
        self.assertEqual(state['status'], 'complete')
        self.assertFalse(state['fitted_on_test_or_external'])
        self.assertEqual(state['calibrators'], read_json(self.output / 'calibrators.json'))
        self.assertEqual(state['calibrators_sha256'], sha256(self.output / 'calibrators.json'))
        for name, digest in state['outputs_sha256'].items():
            self.assertEqual(digest, sha256(self.output / name), name)
        self.assertEqual(set(state['config']['code_sha256']), set(cal.CODE_FILES))
        self.assertEqual(state['config']['iap_run']['run_manifest.json'],
                         sha256(et.iap_manifest_path(self.world['iap_run'])))
        self.assertEqual(state['code_changed_during_run'], [])
        self.assertEqual(state['config']['bootstrap']['resamples'], RESAMPLES)

    def test_table_shapes_and_single_class_slices(self):
        calibration = pd.read_csv(self.output / 'calibration.csv', keep_default_na=False, na_values=[''])
        slices = {('v6_test', s) for s in ('all', 'epvme', 'phishing_pot', 'nazario', 'enron', 'ceas', 'trec')}
        slices |= {('ephishllm', s) for s in ('all', 'en', 'non_en')}
        slices |= {('phishfuzzer', s) for s in ('manual_seed', 'rephrased')}
        self.assertEqual(set(zip(calibration.Evaluation, calibration.Slice)), slices)
        self.assertEqual(len(calibration), len(slices) * len(cal.MODELS) * 3)
        deltas = pd.read_csv(self.output / 'deltas.csv')
        self.assertEqual(len(deltas), len(slices) * len(cal.MODELS) * 2)
        bins = pd.read_csv(self.output / 'reliability_bins.csv')
        self.assertEqual(len(bins), len(calibration) * cal.N_BINS)
        groups = calibration[(calibration.Evaluation == 'v6_test') & (calibration.Slice != 'all')]
        self.assertTrue(groups['ROC-AUC'].isna().all())
        self.assertTrue(groups.Brier.notna().all() and groups.ECE.notna().all())
        self.assertTrue(set(groups.Positive_rate) <= {0.0, 1.0})
        rest = calibration[~calibration.index.isin(groups.index)]
        self.assertTrue(rest['ROC-AUC'].notna().all())
        self.assertTrue((calibration['Brier-CI-low'] <= calibration['Brier-CI-high']).all())
        # every ECE equals its bins table with empty bins excluded
        for (model, evaluation, slice_name, name), part in bins.groupby(['Model', 'Evaluation', 'Slice',
                                                                          'Calibration']):
            row = calibration[(calibration.Model == model) & (calibration.Evaluation == evaluation) &
                              (calibration.Slice == slice_name) & (calibration.Calibration == name)].iloc[0]
            full = part[part.Count > 0]
            self.assertEqual(int(part.Count.sum()), int(row.n))
            self.assertEqual(int((part.Count == 0).sum()), int(row.Empty_bins))
            self.assertAlmostEqual((full.Count * full.Abs_gap).sum() / row.n, row.ECE, places=10)
        # deltas = calibrated - raw
        merged = deltas.merge(calibration[calibration.Calibration == 'raw'][['Model', 'Evaluation', 'Slice', 'Brier']],
                              on=['Model', 'Evaluation', 'Slice'])
        np.testing.assert_allclose(merged['Raw-Brier'], merged.Brier)
        np.testing.assert_allclose(merged['Delta-Brier'], merged['Calibrated-Brier'] - merged['Raw-Brier'])
        fuzz = calibration[calibration.Evaluation == 'phishfuzzer']
        self.assertTrue((fuzz.Unit == 'Original_ID cluster').all())
        rephrased = fuzz[fuzz.Slice == 'rephrased']
        self.assertTrue((rephrased.Clusters < rephrased.n).all())

    def test_raw_values_follow_the_stored_scores(self):
        from evaluate import positive_scores
        calibration = pd.read_csv(self.output / 'calibration.csv').set_index(['Model', 'Evaluation', 'Slice',
                                                                               'Calibration'])
        y = split_meta('test').Class.to_numpy()
        X = np.load(self.world['iap_run'] / 'data_X_test.npy')
        p = positive_scores(et.load_iap_model(self.world['iap_run'], {'file': 'MLP.pkl'}), X)
        expected = cal.point_metrics(y, p)
        row = calibration.loc[('IAP MLP', 'v6_test', 'all', 'raw')]
        for key in ('Brier', 'ECE', 'Log_loss', 'ROC-AUC'):
            self.assertAlmostEqual(row[key], expected[key], places=12)
        # 3b manual_seed: Phishing ∪ Valid seeds of the frozen E-PhishGen column, primary variant
        scores = pd.read_csv(self.world['phishfuzzer_run'] / 'scores.csv.gz', keep_default_na=False)
        part = scores[(scores.url == 'urls') & (scores.header == 'sender') & (scores.kind == 'seed') &
                      (scores.seed_family == 'manual') & (scores.Type != 'Spam')]
        expected = cal.point_metrics((part.Type == 'Phishing').astype(int), part['EPhishGen:MLP'])
        row = calibration.loc[('E-PhishGen MLP', 'phishfuzzer', 'manual_seed', 'raw')]
        self.assertEqual(int(row.n), 20)
        self.assertAlmostEqual(row.Brier, expected['Brier'], places=12)

    def test_calibrators_fitted_only_on_validation_and_applied_unchanged(self):
        self.assertEqual(len(self.calls), 2 * len(cal.MODELS))
        y_val = split_meta('validation').Class.to_numpy()
        validation = self.validation_scores()
        calibrators = read_json(self.output / 'calibrators.json')
        for index, spec in enumerate(cal.MODELS):
            (kind_p, x, y_p), (kind_i, p, y_i) = self.calls[2 * index], self.calls[2 * index + 1]
            self.assertEqual((kind_p, kind_i), ('platt', 'isotonic'))
            np.testing.assert_array_equal(y_p, y_val)
            np.testing.assert_array_equal(y_i, y_val)
            if spec['platt_input'] == 'margin':
                np.testing.assert_array_equal(x, validation[spec['key']])
            else:
                np.testing.assert_array_equal(x, cal.logit(validation[spec['key']]))
                np.testing.assert_array_equal(p, validation[spec['key']])
            self.assertEqual(calibrators[spec['key']]['validation_rows'], N_SPLIT)
        # applied unchanged: recalibrated 3a scores = JSON calibrator on raw 3a scores
        calibration = pd.read_csv(self.output / 'calibration.csv').set_index(['Model', 'Evaluation', 'Slice',
                                                                               'Calibration'])
        scores = pd.read_csv(self.world['ephishllm_run'] / 'scores.csv.gz')
        part = scores[(scores.placeholder == 'strip') & (scores.header == 'bare')].sort_values('row')
        raw = part['IAP:XGBoost'].to_numpy()
        y = part.type.to_numpy()
        for name, values in (('platt', cal.apply_platt(calibrators['IAP XGBoost']['platt'], cal.logit(raw))),
                             ('isotonic', cal.apply_isotonic(calibrators['IAP XGBoost']['isotonic'], raw))):
            self.assertAlmostEqual(calibration.loc[('IAP XGBoost', 'ephishllm', 'all', name)].Brier,
                                   cal.point_metrics(y, values)['Brier'], places=12)
        distil = pd.read_csv(self.world['distilbert_external'] / 'ephishllm' / 'scores.csv.gz')
        part = distil[(distil.placeholder == 'strip') & (distil.header == 'bare')].sort_values('row')
        values = cal.apply_platt(calibrators['DistilBERT']['platt'], part.DistilBERT_margin.to_numpy())
        self.assertAlmostEqual(calibration.loc[('DistilBERT', 'ephishllm', 'all', 'platt')].ECE,
                               cal.point_metrics(part.type.to_numpy(), values)['ECE'], places=12)

    def test_misaligned_scores_are_refused(self):
        world = self.fresh('distil_order')
        run = world['distilbert_run']
        frame = pd.read_csv(run / 'test_scores.csv.gz', float_precision='round_trip')
        frame.iloc[[0, 1]] = frame.iloc[[1, 0]].to_numpy()
        frame.to_csv(run / 'test_scores.csv.gz', index=False, compression='gzip')
        write_distilbert_config(run)
        self.assert_refused(world, 'distilbert order', 'not aligned')
        world = self.fresh('iap_order')
        path = world['augment_run'] / 'validation_metadata.csv'
        meta = pd.read_csv(path)
        meta.iloc[[0, 3]] = meta.iloc[[3, 0]].to_numpy()
        meta.to_csv(path, index=False)
        rehash_iap(world['augment_run'])
        self.assert_refused(world, 'iap validation order', 'not aligned')
        world = self.fresh('npz_order')
        run = world['tfidf_run']
        with np.load(run / 'scores' / 'MLP.npz') as archive:
            arrays = {k: archive[k] for k in archive.files}
        arrays['validation_scores'] = arrays['validation_scores'][::-1].copy()
        np.savez(run / 'scores' / 'MLP.npz', **arrays)
        write_json(run / 'scores' / 'MLP.json', {'model': 'MLP', 'sha256': sha256(run / 'scores' / 'MLP.npz')})
        self.assert_refused(world, '1b validation order', 'not aligned')
        world = self.fresh('external_rows')
        run = world['external_augment'] / 'ephishllm'
        frame = pd.read_csv(run / 'scores.csv.gz', keep_default_na=False)
        frame = frame[frame.row != 7]
        frame.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
        et.save_csv(run / 'results.csv', et.results_table(frame, read_json(run / 'manifest.json')['thresholds'],
                                                          PRIMARY_MODELS))
        manifest = read_json(run / 'manifest.json')
        manifest['overlap']['kept'] -= 1
        write_json(run / 'manifest.json', manifest)
        rehash_external(run)
        self.assert_refused(world, 'kept rows', 'keeps different rows')

    def test_stored_result_mismatches_are_refused(self):
        world = self.fresh('iap_confusion')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'XGBoost', 'TN'] += 1
        frame.to_csv(path, index=False)
        self.assert_refused(world, 'iap confusion', 'evaluation_results.csv')
        world = self.fresh('distil_confusion')
        path = world['distilbert_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame['FP'] += 1
        frame.to_csv(path, index=False)
        write_distilbert_config(world['distilbert_run'])
        self.assert_refused(world, 'distilbert confusion', 'evaluation_results.csv')
        world = self.fresh('ephishgen_confusion')
        path = world['tfidf_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame['FN'] += 1
        frame.to_csv(path, index=False)
        rehash_ephishgen(world['tfidf_run'])
        self.assert_refused(world, '1b confusion', 'evaluation_results.csv')
        for name, target in (('iap_hash', ('iap_run', 'data_X_validation.npy')),
                             ('tfidf_hash', ('tfidf_run', 'test_scores.csv.gz')),
                             ('distil_hash', ('distilbert_run', 'validation_scores.csv.gz')),
                             ('npz_hash', ('tfidf_run', 'scores/MLP.npz')),
                             ('frozen_hash', ('phishfuzzer_run', 'scores.csv.gz')),
                             ('augment_hash', ('external_augment', 'ephishllm/scores.csv.gz')),
                             ('distil_ext_hash', ('distilbert_external', 'phishfuzzer/results.csv'))):
            world = self.fresh(name)
            flip_last_byte(world[target[0]] / target[1])
            self.assert_refused(world, name, 'hash|changed since training')

    def test_other_input_refusals_write_nothing(self):
        world = self.fresh('status')
        state = read_json(world['distilbert_run'] / 'run_config.json')
        state['status'] = 'running'
        write_json(world['distilbert_run'] / 'run_config.json', state)
        self.assert_refused(world, 'distilbert status', 'not a complete')
        world = self.fresh('wrong_iap')
        manifest = read_json(world['external_augment'] / 'phishfuzzer' / 'manifest.json')
        manifest['config']['iap_run_sha256'] = et.iap_pins(world['iap_run'])
        write_json(world['external_augment'] / 'phishfuzzer' / 'manifest.json', manifest)
        self.assert_refused(world, 'external scored by another IAP run', 'iap_run_sha256')
        world = self.fresh('distil_threshold')
        state = read_json(world['distilbert_external'] / 'run_config.json')
        state['config']['distilbert_run']['threshold'] = 0.5
        write_json(world['distilbert_external'] / 'run_config.json', state)
        self.assert_refused(world, 'distilbert external threshold', 'not scored with the DistilBERT run')
        world = self.fresh('cell')
        run = world['ephishllm_run']
        results = pd.read_csv(run / 'results.csv', float_precision='round_trip')
        mask = ((results.Detector == 'IAP') & (results.Model == 'XGBoost') & (results.placeholder == 'strip') &
                (results.header == 'bare') & (results.Slice == 'en'))
        results.loc[mask, 'ROC-AUC'] = results.loc[mask, 'ROC-AUC'] + 0.01
        et.save_csv(run / 'results.csv', results)
        rehash_external(run)
        state = read_json(world['distilbert_external'] / 'run_config.json')  # vẫn trỏ đúng manifest 3a mới
        state['config']['datasets']['ephishllm']['manifest_sha256'] = sha256(run / 'manifest.json')
        write_json(world['distilbert_external'] / 'run_config.json', state)
        self.assert_refused(world, 'results cell', 'not aligned')
        world = self.fresh('frozen_manifest')
        manifest = read_json(world['phishfuzzer_run'] / 'manifest.json')
        manifest['note'] = 'edited'
        write_json(world['phishfuzzer_run'] / 'manifest.json', manifest)
        self.assert_refused(world, 'distilbert external built from another 3b run', 'not built from')
        world = self.fresh('export')
        path = world['export'] / 'test_metadata.csv'
        meta = pd.read_csv(path)
        meta.loc[0, 'Source'] = 'unknown_corpus'
        meta.to_csv(path, index=False)
        manifest = read_json(world['export'] / 'features_manifest.json')
        manifest['files']['test_metadata.csv'] = sha256(path)
        write_json(world['export'] / 'features_manifest.json', manifest)
        self.assert_refused(world, 'unknown source', 'unknown_corpus')
        output = world['root'] / 'out_zero'
        code, log = run_world(world, output, resamples=0)
        self.assertEqual(code, 2, log)
        self.assertFalse(output.exists())

    def test_delta_intervals_follow_the_paired_bootstrap(self):
        from evaluate import positive_scores
        deltas = pd.read_csv(self.output / 'deltas.csv', float_precision='round_trip')
        row = deltas[(deltas.Model == 'IAP XGBoost') & (deltas.Evaluation == 'v6_test') & (deltas.Slice == 'all') &
                     (deltas.Calibration == 'platt')].iloc[0]
        calibrators = read_json(self.output / 'calibrators.json')
        spec = next(m for m in cal.MODELS if m['key'] == 'IAP XGBoost')
        X = np.load(self.world['iap_run'] / 'data_X_test.npy')
        scores = {'p': positive_scores(et.load_iap_model(self.world['iap_run'], {'file': 'XGBoost.pkl'}), X)}
        arms = {name: cal.apply_calibration(calibrators['IAP XGBoost'], spec, scores, name) for name in ('raw', 'platt')}
        meta = pd.read_csv(self.world['export'] / 'test_metadata.csv', keep_default_na=False)
        draws, clusters = cal.bootstrap_draws(meta.Class.to_numpy(), meta._group.to_numpy(), arms, RESAMPLES, 0)
        self.assertEqual(int(row.Clusters), clusters)
        for metric in ('Brier', 'ECE'):
            low, high = np.percentile(draws['platt'][metric] - draws['raw'][metric], [2.5, 97.5])
            self.assertAlmostEqual(row[f'Delta-{metric}-CI-low'], low, places=12)
            self.assertAlmostEqual(row[f'Delta-{metric}-CI-high'], high, places=12)
            self.assertEqual(bool(row[f'Delta-{metric}-CI_excludes_0']), bool(low > 0 or high < 0))
            self.assertEqual(int(row[f'Valid-resamples-{metric}']), RESAMPLES)
        self.assertTrue(read_json(self.output / 'calibrators.json')['IAP XGBoost']['platt']['positive_slope'])

    def test_remaining_guards_are_refused(self):
        world = self.fresh('distil_epoch')  # validation scores no longer re-select the recorded threshold
        path = world['distilbert_run'] / 'validation_scores.csv.gz'
        frame = pd.read_csv(path, float_precision='round_trip')
        for column in ('DistilBERT', 'DistilBERT_margin'):
            frame[column] = frame[column].to_numpy()[::-1]
        frame.to_csv(path, index=False, compression='gzip')
        write_distilbert_config(world['distilbert_run'])
        self.assert_refused(world, 'distilbert validation threshold', 'not the selected epoch')
        world = self.fresh('distil_expit')
        path = world['distilbert_run'] / 'test_scores.csv.gz'
        frame = pd.read_csv(path, float_precision='round_trip')
        frame.loc[0, 'DistilBERT'] = min(frame.loc[0, 'DistilBERT'] + 1e-6, 1.0) if frame.loc[0, 'DistilBERT'] < 0.5 \
            else frame.loc[0, 'DistilBERT'] - 1e-6
        frame.to_csv(path, index=False, compression='gzip')
        write_distilbert_config(world['distilbert_run'])
        self.assert_refused(world, 'distilbert v6 expit', r'test_scores\.csv\.gz: DistilBERT is not expit')
        world = self.fresh('distil_ext_expit')
        path = world['distilbert_external'] / 'ephishllm' / 'scores.csv.gz'
        frame = pd.read_csv(path, keep_default_na=False, float_precision='round_trip')
        first = frame.index[(frame.placeholder == 'strip') & (frame.header == 'bare')][0]
        frame.loc[first, 'DistilBERT'] = frame.loc[first, 'DistilBERT'] * 0.999
        frame.to_csv(path, index=False, compression='gzip')
        rehash_distil_external(world['distilbert_external'])
        self.assert_refused(world, 'distilbert 3a expit', r'scores\.csv\.gz: DistilBERT is not expit\(margin\)')
        world = self.fresh('manifest_threshold')
        manifest = read_json(world['phishfuzzer_run'] / 'manifest.json')
        manifest['thresholds']['IAP']['XGBoost'] = 0.3
        write_json(world['phishfuzzer_run'] / 'manifest.json', manifest)
        repoint_distil_external(world, 'phishfuzzer')
        self.assert_refused(world, '3b threshold', 'IAP XGBoost threshold 0.3 differs from its source run')
        world = self.fresh('other_export')
        manifest = read_json(world['tfidf_run'] / 'manifest.json')
        manifest['config']['export_sha256']['test_metadata.csv'] = '0' * 64
        write_json(world['tfidf_run'] / 'manifest.json', manifest)
        self.assert_refused(world, '1b export', 'was run on a different export')
        world = self.fresh('kept_count')
        manifest = read_json(world['ephishllm_run'] / 'manifest.json')
        manifest['overlap']['kept'] += 1
        write_json(world['ephishllm_run'] / 'manifest.json', manifest)
        repoint_distil_external(world, 'ephishllm')
        self.assert_refused(world, 'kept count', r'120 primary rows, manifest keeps 121')

    def test_calibrator_json_mismatch_is_refused(self):
        world = self.fresh('json_mismatch')
        real = cal.apply_isotonic
        with mock.patch.object(cal, 'apply_isotonic', side_effect=lambda record, p: real(record, p) + 1e-6):
            self.assert_refused(world, 'calibrator JSON', 'JSON form of the isotonic calibrator differs')

    def test_non_empty_output_is_refused(self):
        world = self.fresh('nonempty')
        output = world['root'] / 'busy'
        output.mkdir()
        (output / 'keep.txt').write_text('x', encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('not empty', log)
        self.assertEqual(sorted(p.name for p in output.iterdir()), ['keep.txt'])
        inside = world['iap_run'] / 'calibration'
        code, log = run_world(world, inside)
        self.assertEqual(code, 2, log)
        self.assertFalse(inside.exists())

    def test_crash_after_claim_marks_the_run_failed(self):
        world = self.fresh('crash')
        output = world['root'] / 'out'
        with mock.patch.object(cal, 'plot_reliability', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                run_world(world, output)
        state = read_json(output / cal.CONFIG)
        self.assertEqual(state['status'], 'failed')
        self.assertIn('boom', state['error'])


if __name__ == '__main__':
    unittest.main()
