"""Test offline cho group_importance.py: bản đồ nhóm trên 134 cột thật, hoán vị tất định và xáo đồng thời, Δ và
khoảng tin cậy trên model tổng hợp (một nhóm quyết định, một nhóm nhiễu, một nhóm hằng), và chạy toàn bộ trên một run
IAP tổng hợp (Doc2Vec 4 chiều + 134 cột, MLP và XGBoost nhỏ) cùng hai run 3a/3b tổng hợp có results.csv dựng bằng
chính external_test/phishfuzzer_test. Kiểm mọi dòng từ chối của bảng I/O trong spec (exit 2, không ghi gì)."""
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

import external_test as et  # noqa: E402
import group_importance as gi  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402
import preprocess  # noqa: E402

DIM = 4
N_TEST = 360
IAP_THRESHOLDS = {'MLP': 0.5, 'XGBoost': 0.45}
EXT_THRESHOLDS = {'IAP': {'MLP': 0.4123456789012345}, 'EPhishGen': {'MLP': 0.4567890123456789}}
PRIMARY_MODELS = {'IAP': 'MLP', 'EPhishGen': 'MLP'}
SOURCES = (('EPVME', 1), ('phishing_pot', 1), ('20051114.mbox', 1), ('enron', 0), ('CEAS_08.csv', 0),
           ('trec07p', 0))
RESAMPLES = 30
SEEDS = 2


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


class ColumnModel:
    """Model tổng hợp chỉ đọc cột 0 và 1 (nhóm 'signal'); các cột khác không ảnh hưởng điểm."""
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        z = 3.0 * X[:, 0] + 0.5 * X[:, 1]
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------------------------------------------------------
# Thế giới tổng hợp
# ---------------------------------------------------------------------------------------------------------------

def build_iap_run(root):
    """Run IAP tổng hợp vượt et.check_iap_static: X = Doc2Vec(4) ⊕ 134 cột, nhóm attachment hằng trên test."""
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    from evaluate import classification_metrics, positive_scores
    import pipeline_cache
    rng = np.random.default_rng(5)
    run = Path(root) / 'iap'
    model_dir = run / 'dumped_models' / 'classification'
    model_dir.mkdir(parents=True)
    names = list(preprocess.BASELINE_FEATURE_NAMES)
    width = DIM + len(names)
    rows = []
    for i in range(N_TEST):
        source, cls = SOURCES[i % len(SOURCES)]
        rows.append({'RecordId': f'r{i}', 'Source': source, 'Class': cls, '_group': i // 3})
    meta = pd.DataFrame(rows)
    y = meta.Class.to_numpy()
    X = rng.normal(size=(N_TEST, width)).astype(np.float32)
    X[:, 0] += 1.5 * y  # doc2vec
    X[:, DIM + names.index('num_urls')] += 1.5 * y  # url
    X[:, DIM + names.index('hdr_null_return_path')] += 1.0 * y  # header
    _, groups = gi.group_map(names, DIM)
    X[:, groups['attachment']] = 0.25  # nhóm hằng trên test
    mlp = MLPClassifier(hidden_layer_sizes=(6,), max_iter=400, random_state=0).fit(X, y)
    xgb = XGBClassifier(n_estimators=15, max_depth=2, n_jobs=1, random_state=0).fit(X, y)
    for name, model in (('MLP', mlp), ('XGBoost', xgb)):
        with open(model_dir / f'{name}.pkl', 'wb') as handle:
            pickle.dump(model, handle)
    np.save(run / 'data_X_test.npy', X, allow_pickle=False)
    np.save(run / 'data_y_test.npy', y.astype(np.int64), allow_pickle=False)
    meta.to_csv(run / 'test_metadata.csv', index=False)
    pd.DataFrame([{'Model': name, **classification_metrics(y, positive_scores(model, X), IAP_THRESHOLDS[name]),
                   'Threshold': IAP_THRESHOLDS[name]} for name, model in (('XGBoost', xgb), ('MLP', mlp))]
                 ).to_csv(run / 'evaluation_results.csv', index=False)
    artifacts = ['data_X_test.npy', 'data_y_test.npy', 'test_metadata.csv',
                 'dumped_models/classification/MLP.pkl', 'dumped_models/classification/XGBoost.pkl']
    manifest = {'status': 'complete', 'schema_version': 2, 'selected_model': 'MLP', 'test_used_for_selection': False,
                'models': {name: {'file': f'{name}.pkl', 'threshold': t} for name, t in IAP_THRESHOLDS.items()},
                'settings': {'lemmatization': False, 'doc2vec_dim': DIM, 'feature_names': names,
                             'preprocessing': {'signature': pipeline_cache.preprocessing_signature()[0]}},
                'artifacts': {a: sha256(run / a) for a in artifacts}}
    (model_dir / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return run


def external_scores(rng, y, shift):
    return np.clip(0.5 * y + rng.normal(0.25, 0.2, size=len(y)) + shift, 0, 1)


def write_external_manifest(run, dataset):
    outputs = {name: sha256(run / name) for name in ('scores.csv.gz', 'results.csv')}
    (run / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'config': {'kind': 'external_test', 'dataset': dataset}, 'thresholds': EXT_THRESHOLDS,
        'primary_models': PRIMARY_MODELS, 'outputs_sha256': outputs}), encoding='utf-8')


def build_ephishllm_run(root):
    """Run 3a tổng hợp: biến thể envelope và link_url nâng điểm IAP, E-PhishGen giống hệt giữa header."""
    rng = np.random.default_rng(11)
    run = Path(root) / 'ephishllm'
    run.mkdir(parents=True)
    n = 120
    languages = np.array(['en', 'en', 'it', 'de', 'fr'])[np.arange(n) % 5]
    y = (np.arange(n) % 2).astype(int)
    noise = {d: rng.normal(0.25, 0.2, size=n) for d in ('IAP', 'EPhishGen')}
    parts = []
    for placeholder, header in et.VARIANTS:
        part = pd.DataFrame({'row': np.arange(n), 'type': y, 'Language': languages,
                             'Slice': [et.language_slice(lang) for lang in languages], 'placeholder': placeholder,
                             'header': header})
        shift = 0.3 * y * (header == 'envelope') + 0.2 * y * (placeholder == 'link_url')
        part['IAP:MLP'] = np.clip(0.4 * y + noise['IAP'] + shift, 0, 1)
        part['EPhishGen:MLP'] = np.clip(0.4 * y + noise['EPhishGen'] + 0.05 * (placeholder == 'link_url'), 0, 1)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    et.save_csv(run / 'results.csv', et.results_table(scores, EXT_THRESHOLDS, PRIMARY_MODELS))
    write_external_manifest(run, 'ephishllm')
    return run


def build_phishfuzzer_run(root):
    """Run 3b tổng hợp: seed Manual (phishing/hợp lệ/spam), seed spam Warranted, 3 biến thể mỗi seed Manual."""
    rng = np.random.default_rng(13)
    run = Path(root) / 'phishfuzzer'
    run.mkdir(parents=True)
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
    kept = pd.DataFrame(rows)
    y = (kept.Type == 'Phishing').to_numpy(dtype=int)
    noise = {d: rng.normal(0.25, 0.2, size=len(kept)) for d in ('IAP', 'EPhishGen')}
    parts = []
    for u, h in pf.VARIANTS:
        part = kept[pf.ROW_COLUMNS].copy()
        part['url'], part['header'] = u, h
        shift = 0.3 * y * ((u, h) == pf.PRIMARY_VARIANT)
        part['IAP:MLP'] = np.clip(0.4 * y + noise['IAP'] + shift, 0, 1)
        part['EPhishGen:MLP'] = np.clip(0.4 * y + noise['EPhishGen'], 0, 1)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    et.save_csv(run / 'results.csv', pf.results_table(scores, EXT_THRESHOLDS, PRIMARY_MODELS))
    write_external_manifest(run, 'phishfuzzer')
    return run


def build_world(root):
    root = Path(root)
    root.mkdir(parents=True)
    return {'root': root, 'iap_run': build_iap_run(root), 'ephishllm_run': build_ephishllm_run(root),
            'phishfuzzer_run': build_phishfuzzer_run(root)}


def copy_world(world, target):
    shutil.copytree(world['root'], target)
    return {**world, 'root': Path(target),
            **{k: Path(target) / Path(world[k]).relative_to(world['root'])
               for k in ('iap_run', 'ephishllm_run', 'phishfuzzer_run')}}


def rehash_iap(world):
    """Ghi lại hash artifact trong run_manifest sau khi sửa một artifact (chỉ phép kiểm ngữ nghĩa bắt được)."""
    path = et.iap_manifest_path(world['iap_run'])
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['artifacts'] = {a: sha256(world['iap_run'] / a) for a in manifest['artifacts']}
    path.write_text(json.dumps(manifest), encoding='utf-8')


def edit_external_manifest(run, change):
    path = Path(run) / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding='utf-8')


def run_world(world, output, **overrides):
    kwargs = {'iap_run': world['iap_run'], 'ephishllm_run': world['ephishllm_run'],
              'phishfuzzer_run': world['phishfuzzer_run'], 'seeds': SEEDS, 'resamples': RESAMPLES}
    kwargs.update(overrides)
    with mock.patch.object(gi, 'git_commit', return_value=None):
        return quiet(gi.run, output, **kwargs)


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class GroupMapTest(unittest.TestCase):
    def test_every_engineered_column_belongs_to_exactly_one_group(self):
        names = list(preprocess.BASELINE_FEATURE_NAMES)
        frame, groups = gi.group_map(names, 100)
        self.assertEqual(len(frame), 234)
        self.assertEqual(frame.Column.tolist(), list(range(234)))
        engineered = frame[frame.Column >= 100]
        self.assertEqual(engineered.Feature.tolist(), names)
        self.assertTrue(set(engineered.Group) <= set(gi.ENGINEERED_GROUPS))
        self.assertEqual(engineered.Group.value_counts().to_dict(), gi.EXPECTED_SIZES)
        self.assertTrue((engineered.Union == gi.ENGINEERED_ALL).all())
        self.assertEqual(groups['doc2vec'].tolist(), list(range(100)))
        self.assertEqual(groups['engineered_all'].tolist(), list(range(100, 234)))
        union = np.sort(np.concatenate([groups[g] for g in gi.ENGINEERED_GROUPS]))
        self.assertEqual(union.tolist(), list(range(100, 234)))  # partition: no overlap, nothing missing
        self.assertEqual(list(groups), list(gi.GROUP_ORDER))
        # Design Notes: extras map whole, mime_* belongs to header.
        lookup = dict(zip(engineered.Feature, engineered.Group))
        self.assertEqual(lookup['mime_signature_count'], 'header')
        self.assertEqual(lookup['link_punycode_count'], 'url')
        self.assertEqual(lookup['html_css_injection_count'], 'html')
        self.assertEqual(lookup['attachment_pdf_uri_count'], 'attachment')
        self.assertEqual(lookup['attachment_scan_error_count'], 'attachment')
        self.assertEqual(lookup['subject_is_reply_or_fwd'], 'content')

    def test_unmapped_duplicated_or_double_assigned_columns_are_refused(self):
        names = list(preprocess.BASELINE_FEATURE_NAMES)
        with self.assertRaisesRegex(gi.Refused, 'belong to no group'):
            gi.group_map(names + ['brand_new_feature'], 100)
        with self.assertRaisesRegex(gi.Refused, 'more than once'):
            gi.group_map(names + [names[0]], 100)
        with self.assertRaisesRegex(gi.Refused, 'not columns of the run'):
            gi.group_map(names[:-1], 100)
        twice = {**gi.FEATURE_GROUPS, 'url': gi.FEATURE_GROUPS['url'] + ('char_length',)}
        with self.assertRaisesRegex(gi.Refused, 'assigned to both'):
            gi.group_map(names, 100, feature_groups=twice)
        unknown_extra = list(preprocess.BASELINE_EXTRA_FEATURES) + [('_new_block', ('x',))]
        with self.assertRaisesRegex(gi.Refused, 'no group assignment'):
            gi.group_map(names + ['x'], 100, extra_features=unknown_extra)
        moved = {**gi.FEATURE_GROUPS, 'content': gi.FEATURE_GROUPS['content'][1:],
                 'url': gi.FEATURE_GROUPS['url'] + ('char_length',)}
        with self.assertRaisesRegex(gi.Refused, 'sizes'):
            gi.group_map(names, 100, feature_groups=moved)


class PermutationTest(unittest.TestCase):
    def test_permutation_is_deterministic_and_shuffles_the_group_jointly(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 6)).astype(np.float32)
        order = gi.permutation_indices(50, 3)
        np.testing.assert_array_equal(order, gi.permutation_indices(50, 3))
        self.assertFalse(np.array_equal(order, gi.permutation_indices(50, 4)))
        self.assertEqual(sorted(order.tolist()), list(range(50)))
        columns = np.array([1, 4])
        out = gi.permute_columns(X, columns, order)
        np.testing.assert_array_equal(out[:, columns], X[order][:, columns])  # one row permutation for the group
        np.testing.assert_array_equal(out[:, [0, 2, 3, 5]], X[:, [0, 2, 3, 5]])  # other columns untouched
        for c in columns:
            np.testing.assert_array_equal(np.sort(out[:, c]), np.sort(X[:, c]))  # marginals kept
        self.assertEqual(out.dtype, X.dtype)
        self.assertFalse(np.shares_memory(out, X))

    def synthetic(self, n=600):
        rng = np.random.default_rng(1)
        y = (rng.random(n) < 0.4).astype(int)
        X = rng.normal(size=(n, 5))
        X[:, 0] += 2.5 * y
        X[:, 4] = 7.0  # constant group
        sources = np.where(y == 1, np.where(np.arange(n) % 2, 'A', 'B'), 'C')
        units = np.arange(n) // 2
        groups = {'signal': np.array([0, 1]), 'noise': np.array([2, 3]), 'constant': np.array([4])}
        return X, y, sources, units, groups

    def tables(self, resamples=200):
        X, y, sources, units, groups = self.synthetic()
        result = gi.score_permutations(ColumnModel(), X, groups, [0, 1, 2],
                                       scorer=lambda m, data: m.predict_proba(data)[:, 1])
        overall, by_source = gi.permutation_tables(y, units, {'source': sources}, {'Synthetic': (0.5, result)},
                                                   groups, [0, 1, 2], resamples=resamples, seed=0)
        return result, overall.set_index(['Group', 'Metric']), by_source.set_index(['Group', 'Source'])

    def test_decisive_group_drops_with_ci_and_noise_group_is_exactly_zero(self):
        _, overall, by_source = self.tables()
        for metric in ('ROC-AUC', 'Average-Precision', 'Recall'):
            row = overall.loc[('signal', metric)]
            self.assertLess(row.Delta, -0.1)
            self.assertLess(row['CI-high'], 0)
            self.assertTrue(row.CI_excludes_0)
            self.assertLessEqual(row['CI-low'], row.Delta)
            self.assertLessEqual(row['Delta-seed-min'], row.Delta)
            self.assertGreaterEqual(row['Delta-seed-max'], row.Delta)
        self.assertGreater(overall.loc[('signal', 'FPR')].Delta, 0.05)
        for metric in gi.METRICS:
            row = overall.loc[('noise', metric)]
            self.assertEqual(row.Delta, 0.0)
            self.assertEqual((row['CI-low'], row['CI-high']), (0.0, 0.0))
            self.assertFalse(row.CI_excludes_0)
            self.assertFalse(row.Constant_on_test)
        self.assertEqual(by_source.loc[('signal', 'A')].Metric, 'Recall')
        self.assertEqual(by_source.loc[('signal', 'C')].Metric, 'FPR')
        self.assertLess(by_source.loc[('signal', 'A')]['CI-high'], 0)
        self.assertLess(by_source.loc[('signal', 'B')]['CI-high'], 0)
        self.assertGreater(by_source.loc[('signal', 'C')]['CI-low'], 0)
        self.assertEqual(by_source.loc[('noise', 'A')].Delta, 0.0)
        self.assertEqual(int(by_source.loc[('signal', 'C')].n), int((self.synthetic()[1] == 0).sum()))

    def test_point_estimate_is_the_seed_mean_of_full_data_differences(self):
        from evaluate import classification_metrics
        result, overall, _ = self.tables(resamples=5)
        X, y, *_ = self.synthetic()
        base = classification_metrics(y, result['base'], 0.5)
        deltas = [classification_metrics(y, result['permuted'][('signal', s)], 0.5)['ROC-AUC'] - base['ROC-AUC']
                  for s in (0, 1, 2)]
        self.assertAlmostEqual(overall.loc[('signal', 'ROC-AUC')].Delta, float(np.mean(deltas)), places=12)
        self.assertAlmostEqual(overall.loc[('signal', 'ROC-AUC')]['Delta-seed-sd'], float(np.std(deltas, ddof=1)),
                               places=12)

    def test_constant_group_delta_is_exactly_zero_with_a_note(self):
        result, overall, by_source = self.tables(resamples=20)
        self.assertTrue(result['constant']['constant'])
        self.assertFalse(result['constant']['signal'])
        for s in (0, 1, 2):
            self.assertIs(result['permuted'][('constant', s)], result['base'])
        for metric in gi.METRICS:
            row = overall.loc[('constant', metric)]
            self.assertEqual((row.Delta, row['Delta-seed-min'], row['Delta-seed-max']), (0.0, 0.0, 0.0))
            self.assertEqual((row['CI-low'], row['CI-high']), (0.0, 0.0))
            self.assertTrue(row.Constant_on_test)
            self.assertEqual(row.Note, gi.CONSTANT_NOTE)
        self.assertEqual(by_source.loc[('constant', 'A')].Delta, 0.0)
        self.assertEqual(by_source.loc[('constant', 'A')].Note, gi.CONSTANT_NOTE)


# ---------------------------------------------------------------------------------------------------------------
# Chạy toàn bộ và từ chối
# ---------------------------------------------------------------------------------------------------------------

class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='gi_'))
        cls.world = build_world(cls.tmp / 'world')
        cls.output = cls.tmp / 'out'
        (cls.code, cls.log) = run_world(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        return copy_world(self.world, self.tmp / name)

    def assert_refused(self, world, name, pattern=None, output=None):
        output = output or (world['root'] / 'out')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('Refused', log)
        if pattern:
            self.assertRegex(log, pattern)
        self.assertFalse(output.exists(), f'{name}: output was written')
        return log

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        for name in gi.OUTPUT_FILES + (gi.CONFIG,):
            self.assertTrue((self.output / name).exists(), name)
        state = json.loads((self.output / gi.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'complete')
        config = state['config']
        self.assertEqual(config['permutation']['seeds'], list(range(SEEDS)))
        self.assertEqual(config['bootstrap']['resamples'], RESAMPLES)
        self.assertEqual(set(config['code_sha256']), set(gi.CODE_FILES))
        self.assertEqual(config['iap_run']['run_manifest.json'],
                         sha256(et.iap_manifest_path(self.world['iap_run'])))
        self.assertEqual(config['external_runs']['ephishllm']['outputs_sha256']['scores.csv.gz'],
                         sha256(self.world['ephishllm_run'] / 'scores.csv.gz'))
        self.assertEqual(config['groups']['attachment']['constant_on_test'], True)
        for name in gi.OUTPUT_FILES:
            self.assertEqual(state['outputs_sha256'][name], sha256(self.output / name))
        self.assertEqual(state['code_changed_during_run'], [])

    def test_cluster_units_are_pinned(self):
        meta = pd.read_csv(self.world['iap_run'] / 'test_metadata.csv')
        clusters = int(meta._group.nunique())
        self.assertLess(clusters, N_TEST)
        overall = pd.read_csv(self.output / 'permutation_overall.csv')
        self.assertTrue((overall.Clusters == clusters).all())
        state = json.loads((self.output / gi.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['config']['iap_run']['test_clusters'], clusters)
        self.assertEqual(state['config']['groups']['url']['columns'],
                         pd.read_csv(self.output / 'groups.csv').query('Group == "url"').Column.tolist())
        contrasts = pd.read_csv(self.output / 'variant_contrasts.csv')
        llm = contrasts[contrasts.Dataset == 'ephishllm']
        self.assertTrue((llm.Clusters == llm.n).all())
        scores = pd.read_csv(self.world['phishfuzzer_run'] / 'scores.csv.gz', keep_default_na=False)
        part = scores[(scores.url == 'urls') & (scores.header == 'sender') & (scores.Type != 'Spam')]
        expected = {'manual_seed': part[(part.kind == 'seed') & (part.seed_family == 'manual')],
                    'rephrased': part[part.kind == 'rephrased']}
        fuzz = contrasts[contrasts.Dataset == 'phishfuzzer']
        for name, rows in expected.items():
            cell = fuzz[fuzz.Slice == name]
            self.assertTrue((cell.Clusters == rows.Original_ID.nunique()).all(), name)
            self.assertTrue((cell.n == len(rows)).all(), name)
        rephrased = fuzz[fuzz.Slice == 'rephrased']
        self.assertTrue((rephrased.Clusters < rephrased.n).all())

    def test_tables_shape_and_constant_group(self):
        groups = pd.read_csv(self.output / 'groups.csv')
        self.assertEqual(len(groups), DIM + 134)
        overall = pd.read_csv(self.output / 'permutation_overall.csv')
        self.assertEqual(len(overall), len(gi.CLASSIFIERS) * len(gi.GROUP_ORDER) * len(gi.METRICS))
        constant = overall[overall.Group == 'attachment']
        self.assertTrue((constant.Delta == 0).all() and constant.Constant_on_test.all())
        self.assertTrue((constant.Note == gi.CONSTANT_NOTE).all())
        self.assertTrue((overall[overall.Group != 'attachment'].Note.isna()).all())
        # Gốc chưa hoán vị = evaluation_results.csv
        stored = pd.read_csv(self.world['iap_run'] / 'evaluation_results.csv').set_index('Model')
        for _, row in overall[overall.Metric == 'ROC-AUC'].iterrows():
            self.assertAlmostEqual(row.Original, stored.loc[row.Classifier, 'ROC-AUC'], places=12)
        by_source = pd.read_csv(self.output / 'permutation_by_source.csv', keep_default_na=False)
        self.assertEqual(set(by_source.Level), set(gi.SOURCE_LEVELS))
        self.assertTrue({'Seeds', 'Bootstrap-seed'} <= set(by_source.columns))
        groups_level = by_source[(by_source.Level == 'dataset_group') & (by_source.Classifier == 'MLP') &
                                 (by_source.Group == 'doc2vec')].set_index('Source')
        self.assertEqual(set(groups_level.index), {'epvme', 'phishing_pot', 'nazario', 'enron', 'ceas', 'trec'})
        self.assertEqual(groups_level.loc['epvme', 'Metric'], 'Recall')
        self.assertEqual(groups_level.loc['enron', 'Metric'], 'FPR')
        self.assertEqual(int(groups_level.n.sum()), N_TEST)

    def test_variant_contrasts_follow_results_csv(self):
        contrasts = pd.read_csv(self.output / 'variant_contrasts.csv')
        self.assertEqual(len(contrasts[contrasts.Dataset == 'ephishllm']), 2 * 3 * 3 * 3)
        self.assertEqual(len(contrasts[contrasts.Dataset == 'phishfuzzer']), 2 * 3 * 2 * 3)
        metric_column = {'ROC-AUC': 'ROC-AUC', 'Recall': 'recall', 'FPR': 'FPR'}
        detector = {'IAP MLP': 'IAP', 'E-PhishGen MLP': 'EPhishGen'}
        for dataset, run, keys in (('ephishllm', self.world['ephishllm_run'], ('placeholder', 'header', 'Slice')),
                                   ('phishfuzzer', self.world['phishfuzzer_run'], ('url', 'header', 'Slice'))):
            results = pd.read_csv(run / 'results.csv')
            if dataset == 'phishfuzzer':
                results = results[(results.Subslice == 'all') & (results.Language == 'all')]
            part = contrasts[contrasts.Dataset == dataset]
            for _, row in part.iterrows():
                cell = results[(results.Detector == detector[row.Detector]) & (results.Model == 'MLP') &
                               (results.Slice == row.Slice) & (results.header == row.header)]
                axis = keys[0]
                variant = cell[cell[axis] == row[axis]]
                primary_values = gi.EphishllmSpec.primary if dataset == 'ephishllm' else gi.PhishfuzzerSpec.primary
                primary = results[(results.Detector == detector[row.Detector]) & (results.Model == 'MLP') &
                                  (results.Slice == row.Slice) & (results[axis] == primary_values[0]) &
                                  (results.header == primary_values[1])]
                self.assertEqual(len(variant), 1)
                self.assertEqual(len(primary), 1)
                expected = float(variant[metric_column[row.Metric]].iat[0]) - \
                    float(primary[metric_column[row.Metric]].iat[0])
                self.assertAlmostEqual(row.Delta, expected, places=12)
                self.assertLessEqual(row['CI-low'], row['CI-high'])
        # E-PhishGen 3a: header không đổi điểm -> Δ = 0, CI [0, 0], Scores_identical
        same = contrasts[(contrasts.Dataset == 'ephishllm') & (contrasts.Detector == 'E-PhishGen MLP') &
                         (contrasts.placeholder == 'strip')]
        self.assertTrue(same.Scores_identical.all())
        self.assertTrue(((same.Delta == 0) & (same['CI-low'] == 0) & (same['CI-high'] == 0)).all())
        # IAP 3a envelope nâng recall rõ rệt: CI loại trừ 0
        env = contrasts[(contrasts.Dataset == 'ephishllm') & (contrasts.Detector == 'IAP MLP') &
                        (contrasts.Variant == 'strip+envelope') & (contrasts.Slice == 'all') &
                        (contrasts.Metric == 'Recall')].iloc[0]
        self.assertGreater(env.Delta, 0)
        self.assertTrue(env.CI_excludes_0)
        fuzz = contrasts[contrasts.Dataset == 'phishfuzzer']
        self.assertTrue((fuzz.Unit == 'Original_ID cluster').all())
        self.assertTrue((fuzz.n == fuzz.n_legitimate + fuzz.n_phishing).all())  # spam excluded

    def test_tampered_inputs_are_refused_and_nothing_written(self):
        world = self.fresh('tamper_iap')
        flip_last_byte(world['iap_run'] / 'data_X_test.npy')
        self.assert_refused(world, 'iap artifact', 'data_X_test.npy')
        world = self.fresh('tamper_3a')
        flip_last_byte(world['ephishllm_run'] / 'scores.csv.gz')
        self.assert_refused(world, '3a scores', r'ephishllm.scores\.csv\.gz')
        world = self.fresh('tamper_3b')
        with open(world['phishfuzzer_run'] / 'results.csv', 'a', encoding='utf-8') as handle:
            handle.write('\n')
        self.assert_refused(world, '3b results', r'phishfuzzer.results\.csv')

    def test_feature_list_or_group_map_problems_are_refused(self):
        world = self.fresh('features')
        path = et.iap_manifest_path(world['iap_run'])
        manifest = json.loads(path.read_text(encoding='utf-8'))
        names = manifest['settings']['feature_names']
        names[0], names[1] = names[1], names[0]
        path.write_text(json.dumps(manifest), encoding='utf-8')
        self.assert_refused(world, 'feature list', 'feature_names')
        world = self.fresh('unmapped')
        missing = {**gi.FEATURE_GROUPS, 'content': gi.FEATURE_GROUPS['content'][1:]}
        with mock.patch.object(gi, 'FEATURE_GROUPS', missing):
            self.assert_refused(world, 'unmapped', 'belong to no group')
        twice = {**gi.FEATURE_GROUPS, 'html': gi.FEATURE_GROUPS['html'] + ('num_urls',)}
        with mock.patch.object(gi, 'FEATURE_GROUPS', twice):
            self.assert_refused(world, 'duplicated', 'assigned to both')

    def test_baseline_mismatches_are_refused(self):
        world = self.fresh('confusion')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'XGBoost', 'TN'] += 1
        frame.to_csv(path, index=False)
        self.assert_refused(world, 'confusion', 'evaluation_results.csv')
        world = self.fresh('cell')
        run = world['phishfuzzer_run']
        results = pd.read_csv(run / 'results.csv', float_precision='round_trip')
        mask = ((results.Detector == 'IAP') & (results.Model == 'MLP') & (results.url == 'body_only') &
                (results.header == 'bare') & (results.Slice == 'manual_seed') & (results.Subslice == 'all') &
                (results.Language == 'all'))
        self.assertEqual(int(mask.sum()), 1)
        results.loc[mask, 'recall'] = results.loc[mask, 'recall'] + 0.01
        et.save_csv(run / 'results.csv', results)
        write_external_manifest(run, 'phishfuzzer')  # hash khớp: chỉ phép so ô bắt được
        self.assert_refused(world, 'variant cell', 'not aligned')

    def test_other_input_refusals_write_nothing(self):
        world = self.fresh('status')
        edit_external_manifest(world['ephishllm_run'], lambda m: m.update(status='running'))
        self.assert_refused(world, 'status', 'status complete')
        world = self.fresh('dataset')
        edit_external_manifest(world['phishfuzzer_run'], lambda m: m['config'].update(dataset='ephishllm'))
        self.assert_refused(world, 'dataset', 'belongs to dataset')
        world = self.fresh('primary')
        edit_external_manifest(world['ephishllm_run'], lambda m: m['primary_models'].update(EPhishGen='NB'))
        self.assert_refused(world, 'primary', 'not MLP')
        world = self.fresh('threshold')
        run = world['ephishllm_run']
        results = pd.read_csv(run / 'results.csv', float_precision='round_trip')
        results.loc[(results.Detector == 'IAP') & (results.Model == 'MLP'), 'threshold'] = 0.3
        et.save_csv(run / 'results.csv', results)
        write_external_manifest(run, 'ephishllm')
        self.assert_refused(world, 'threshold', 'threshold differs')
        world = self.fresh('source')
        path = world['iap_run'] / 'test_metadata.csv'
        meta = pd.read_csv(path)
        meta.loc[0, 'Source'] = 'unknown_corpus'
        meta.to_csv(path, index=False)
        rehash_iap(world)
        self.assert_refused(world, 'source', 'unknown_corpus')
        world = self.fresh('length')
        path = world['iap_run'] / 'test_metadata.csv'
        pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
        rehash_iap(world)
        self.assert_refused(world, 'length', 'differ in length')
        world = self.fresh('class')
        path = world['iap_run'] / 'test_metadata.csv'
        meta = pd.read_csv(path)
        meta.loc[0, 'Class'] = 1 - meta.loc[0, 'Class']
        meta.to_csv(path, index=False)
        rehash_iap(world)
        self.assert_refused(world, 'class', 'Class differs')
        world = self.fresh('settings')
        for override in ({'seeds': 0}, {'resamples': 0}):
            output = world['root'] / f'out_{next(iter(override))}'
            code, log = run_world(world, output, **override)
            self.assertEqual(code, 2, log)
            self.assertFalse(output.exists())

    def test_crash_after_claim_marks_the_run_failed(self):
        world = self.fresh('crash')
        output = world['root'] / 'out'
        with mock.patch.object(gi, 'variant_contrasts', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                run_world(world, output)
        state = json.loads((output / gi.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'failed')
        self.assertIn('boom', state['error'])

    def test_non_empty_output_is_refused(self):
        world = self.fresh('nonempty')
        output = world['root'] / 'busy'
        output.mkdir()
        (output / 'keep.txt').write_text('x', encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertEqual(sorted(p.name for p in output.iterdir()), ['keep.txt'])
        empty = world['root'] / 'empty'
        empty.mkdir()
        code, log = run_world(world, empty)
        self.assertEqual(code, 0, log)
        self.assertTrue((empty / gi.CONFIG).exists())


if __name__ == '__main__':
    unittest.main()
