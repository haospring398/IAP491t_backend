"""Test offline cho headerless_threshold.py: quy tắc định tuyến, dòng có header From giữ nguyên nhãn, chọn ngưỡng 2
(và nhánh F2 khi không đạt precision 0,9), mọi dòng từ chối của bảng I/O trong spec, và giá trị khoảng tin cậy cặp /
McNemar. Thế giới tổng hợp dùng lại các hàm dựng của tests/test_augment_training.py (corpus .eml, export, build-export,
hai run IAP nhỏ, các run 3a/3b có results.csv dựng bằng chính external_test/phishfuzzer_test) cộng emails.zip."""
import gzip
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import augment_training as at  # noqa: E402
import block_ablation as ba  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
import external_test as et  # noqa: E402
import headerless_threshold as ht  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402
import test_augment_training as tat  # noqa: E402

RESAMPLES = 40
SIZES = {'train': 16, 'validation': 12, 'test': 12}
VALIDATION_GATE = 4


def write_emails(run, keys, builder):
    """emails.zip cho mọi khoá (row, trục, header) và ghi hash vào outputs_sha256 của manifest.json."""
    et.write_emails_zip(Path(run) / 'emails.zip', {k: builder(*k) for k in keys})
    tat.edit_json(Path(run) / 'manifest.json',
                  lambda m: m['outputs_sha256'].update({'emails.zip': tat.sha256(Path(run) / 'emails.zip')}))


def ephishllm_eml(row, placeholder, header):
    return et.build_eml(f'Notice {row}', f'Body {row} {placeholder} text', header)


def phishfuzzer_eml(row, url, header):
    return pf.build_eml(f'Offer {row}', f'Body {row} {url}', header,
                        pf.FALLBACK_SENDER if header == 'sender' else None)


def email_keys(run, axis, row_column):
    scores = pd.read_csv(Path(run) / 'scores.csv.gz', dtype=str, keep_default_na=False)
    return sorted({(int(r), a, h) for r, a, h in zip(scores[row_column], scores[axis], scores.header)})


def read_jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def mlp_scores(run, features, texts):
    """Điểm MLP của run trên feature thô + text sạch (at.vectorize trong tiến trình, như run() với workers=1)."""
    import pickle
    from evaluate import positive_scores
    manifest = json.loads(et.iap_manifest_path(run).read_text(encoding='utf-8'))
    X = at.vectorize(run, manifest, np.asarray(features), list(texts), workers=1)
    with open(Path(run) / 'dumped_models' / 'classification' / 'MLP.pkl', 'rb') as handle:
        return positive_scores(pickle.load(handle), X)


def run_ht(paths, output, **kwargs):
    with mock.patch.object(at, 'git_commit', return_value=None):
        return tat.quiet(ht.run, output, paths['augment_run'], paths['augment_export'], paths['external_augment'],
                         paths['iap_run'], paths['ephishllm_run'], paths['phishfuzzer_run'], workers=1,
                         resamples=RESAMPLES, gate_size=VALIDATION_GATE, **kwargs)


class RouteAndThresholdTest(unittest.TestCase):
    def test_route_index_and_mask(self):
        from preprocess import BASELINE_FEATURE_NAMES
        index = ht.route_index()
        self.assertEqual(BASELINE_FEATURE_NAMES[index], 'hdr_from_header_count')
        features = np.zeros((4, len(BASELINE_FEATURE_NAMES)), dtype=np.float32)
        features[:, index] = [0, 1, 2, 0]
        np.testing.assert_array_equal(ht.headerless_mask(features, index), [True, False, False, True])
        with self.assertRaises(ht.Refused):
            ht.route_index(['a', 'b'])

    def test_threshold2_uses_only_routed_rows(self):
        from evaluate import select_threshold
        rng = np.random.default_rng(1)
        y = np.array([0, 1] * 50)
        scores = np.clip(0.5 * y + rng.normal(0.25, 0.2, 100), 0, 1)
        headerless = np.arange(100) % 3 != 0
        decision = ht.choose_threshold2(y, scores, headerless)
        expected = select_threshold(y[headerless], scores[headerless], 0.9)
        self.assertEqual(decision['threshold'], expected['threshold'])
        self.assertEqual(decision['precision_target_met'], expected['precision_target_met'])
        self.assertEqual(decision['validation_rows'], int(headerless.sum()))

    def test_threshold2_infeasible_falls_back_to_f2(self):
        y = np.array([1, 0, 0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.9, 0.8, 0.7, 0.6, 0.2, 0.95])
        headerless = np.array([True] * 6 + [False])  # the From row (best positive) is ignored
        decision = ht.choose_threshold2(y, scores, headerless)
        self.assertFalse(decision['precision_target_met'])
        self.assertLess(decision['precision'], 0.9)
        self.assertEqual(decision['validation_rows'], 6)

    def test_threshold2_needs_both_classes(self):
        with self.assertRaisesRegex(ht.Refused, 'both classes'):
            ht.choose_threshold2(np.array([0, 1, 1]), np.array([0.1, 0.5, 0.6]), np.array([False, True, True]))


class ContrastRowsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = np.array([0, 1] * 20)
        self.units = np.repeat(np.arange(10), 4)
        self.scores = np.clip(0.4 * self.y + rng.normal(0.3, 0.2, 40), 0, 1)
        self.frozen = np.clip(0.3 * self.y + rng.normal(0.3, 0.2, 40), 0, 1)
        self.headerless = np.arange(40) % 2 == 0

    def test_values_match_a_hand_computation(self):
        resamples, seed = 200, 3
        arms = ht.build_arms(self.scores, self.headerless, 0.45, 0.6, (self.frozen, 0.4))
        rows = ht.contrast_rows(self.y, self.units, arms, ht.COMPARISONS, resamples, seed)
        self.assertEqual(len(rows), 2 * len(ht.CONTRAST_METRICS))
        labels = {k: v[1] for k, v in arms.items()}

        def rates(predicted, weights):
            pos, neg = self.y == 1, self.y == 0
            tp, fp = weights[predicted & pos].sum(), weights[predicted & neg].sum()
            return {'Recall': tp / weights[pos].sum(), 'FPR': fp / weights[neg].sum(),
                    'Precision': tp / (tp + fp) if tp + fp else float('nan')}

        codes, uniques = pd.factorize(pd.Series(self.units))
        rng = np.random.default_rng(seed)
        draws = {k: {m: [] for m in ht.CONTRAST_METRICS} for k in labels}
        for _ in range(resamples):
            weights = ba.cluster_weights(codes, len(uniques), rng).astype(float)
            for k in labels:
                for m, v in rates(labels[k], weights).items():
                    draws[k][m].append(v)
        for row in rows:
            new, old = row['New-arm'], row['Baseline-arm']
            m = row['Metric']
            full_new, full_old = rates(labels[new], np.ones(40)), rates(labels[old], np.ones(40))
            self.assertAlmostEqual(row['Delta'], full_new[m] - full_old[m], places=12)
            deltas = np.asarray(draws[new][m]) - np.asarray(draws[old][m])
            low, high = np.percentile(deltas[np.isfinite(deltas)], [2.5, 97.5])
            self.assertAlmostEqual(row['CI-low'], low, places=12)
            self.assertAlmostEqual(row['CI-high'], high, places=12)
            correct_new = labels[new] == (self.y == 1)
            correct_old = labels[old] == (self.y == 1)
            b, c = int((correct_new & ~correct_old).sum()), int((~correct_new & correct_old).sum())
            self.assertEqual((row['New-only-correct'], row['Baseline-only-correct']), (b, c))
            self.assertAlmostEqual(row['McNemar-p'], ba.mcnemar_exact(b, c))
            self.assertEqual(row['Clusters'], 10)
            ranks = ht.ranking(self.y, arms[new][0])
            self.assertEqual(row['New-ROC-AUC'], ranks['ROC-AUC'])
        # Hai arm tăng cường có cùng ROC-AUC/AP (cùng điểm).
        single = [r for r in rows if r['Comparison'] == 'two_minus_single'][0]
        self.assertEqual(single['New-ROC-AUC'], single['Baseline-ROC-AUC'])

    def test_disagreements_only_on_routed_rows(self):
        arms = ht.build_arms(self.scores, self.headerless, 0.45, 0.6)
        rows = ht.contrast_rows(self.y, self.units, arms, ht.COMPARISONS, 20, 0)
        self.assertEqual({r['Comparison'] for r in rows}, {'two_minus_single'})  # no frozen arm
        flips = arms[ht.TWO][1] != arms[ht.SINGLE][1]
        self.assertFalse(flips[~self.headerless].any())
        self.assertEqual(rows[0]['Disagreements'], int(flips.sum()))

    def test_identical_arms_give_zero(self):
        arms = ht.build_arms(self.scores, np.zeros(40, dtype=bool), 0.45, 0.6)
        for row in ht.contrast_rows(self.y, self.units, arms, ht.COMPARISONS, 30, 0):
            self.assertEqual((row['Delta'], row['CI-low'], row['CI-high'], row['Disagreements']), (0.0, 0.0, 0.0, 0))
            self.assertEqual(row['McNemar-p'], 1.0)


class HeaderlessRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='headerless_'))
        with mock.patch.dict(tat.SPLIT_SIZES, SIZES):
            world = tat.build_source_export(cls.tmp / 'source')
        root = cls.tmp / 'world'
        root.mkdir()
        paths = tat.compare_paths(root)
        code, log = tat.run_build(world, paths['augment_export'])
        assert code == 0, log
        frozen = tat.build_iap_run(root, 'frozen', world['export'], 'MLP')
        augmented = tat.build_iap_run(root, 'augmented', paths['augment_export'], 'MLP')
        rng = np.random.default_rng(3)
        tat.build_ephishllm(paths['ephishllm_run'], frozen, 0.0, rng)
        tat.build_phishfuzzer(paths['phishfuzzer_run'], frozen, 0.0, rng)
        tat.build_ephishllm(paths['external_augment'] / 'ephishllm', augmented, 0.3, rng)
        tat.build_phishfuzzer(paths['external_augment'] / 'phishfuzzer', augmented, 0.3, rng)
        for run in (paths['ephishllm_run'], paths['external_augment'] / 'ephishllm'):
            write_emails(run, email_keys(run, 'placeholder', 'row'), ephishllm_eml)
        for run in (paths['phishfuzzer_run'], paths['external_augment'] / 'phishfuzzer'):
            write_emails(run, email_keys(run, 'url', 'No.'), phishfuzzer_eml)
        cls.world, cls.root, cls.paths = world, root, paths
        cls.output = cls.tmp / 'out'
        cls.code, cls.log = run_ht(paths, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        """Bản sao của thế giới (như CompareTest.fresh): features_from và hash ghim của run 3a/3b tăng cường."""
        target = self.tmp / name
        shutil.copytree(self.root, target)
        paths = tat.compare_paths(target)
        tat.edit_json(et.iap_manifest_path(paths['augment_run']),
                      lambda m: m['settings'].update(features_from=str(paths['augment_export'])))
        for dataset in ('ephishllm', 'phishfuzzer'):
            tat.edit_json(paths['external_augment'] / dataset / 'manifest.json',
                          lambda m: m['config'].update(iap_run_sha256=et.iap_pins(paths['augment_run'])))
        return paths

    def assert_refused(self, paths, pattern, **kwargs):
        output = self.tmp / f'out_{len(list(self.tmp.iterdir()))}'
        code, log = run_ht(paths, output, **kwargs)
        self.assertEqual(code, 2, log)
        self.assertRegex(log, pattern)
        self.assertFalse(output.exists(), log)
        return log

    # ------------------------------------------------------------------------------------------- full run
    def test_full_run_outputs_and_thresholds(self):
        self.assertEqual(self.code, 0, self.log)
        state = json.loads((self.output / ht.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'complete')
        for name in ht.OUTPUTS:
            self.assertEqual(tat.sha256(self.output / name), state['outputs_sha256'][name], name)
        self.assertEqual(state['config']['route_rule'], ht.ROUTE_RULE)
        self.assertIn('python_hash_seed', state['config'])
        thresholds = json.loads((self.output / 'thresholds.json').read_text(encoding='utf-8'))
        self.assertEqual(thresholds['threshold1']['value'], tat.IAP_THRESHOLDS['MLP'])
        self.assertEqual(state['config']['thresholds']['threshold1'], tat.IAP_THRESHOLDS['MLP'])
        self.assertIn('precision_target_met', thresholds['threshold2'])
        # Ngưỡng 2 = select_threshold trên các dòng của bản sao validation đi ngưỡng 2.
        from evaluate import select_threshold
        copy = pd.read_csv(self.output / 'validation_copy.csv', keep_default_na=False, float_precision='round_trip')
        self.assertEqual(len(copy), SIZES['validation'])
        routed = (copy.route == 'threshold2').to_numpy()
        np.testing.assert_array_equal(routed, copy['hdr_from_header_count'].to_numpy() == 0)
        self.assertTrue(routed.all())  # strip_headers removes From from every synthetic message
        expected = select_threshold(copy.Class.to_numpy()[routed], copy.score.to_numpy()[routed], 0.9)
        self.assertEqual(thresholds['threshold2']['value'], expected['threshold'])
        self.assertEqual(state['config']['thresholds']['threshold2'], expected['threshold'])
        self.assertEqual(state['config']['gate']['checked'], VALIDATION_GATE)

    def test_v6_routes_follow_the_export_feature(self):
        features = np.load(self.paths['augment_export'] / 'features_test.npy')
        index = ht.route_index()
        headerless = features[:, index] == 0
        self.assertTrue(headerless.any() and (~headerless).any())
        routes = pd.read_csv(self.output / 'routes.csv', keep_default_na=False)
        row = routes[(routes.Evaluation == 'v6_test') & (routes.Slice == 'all')].iloc[0]
        self.assertEqual((row.n_threshold2, row.n_threshold1), (int(headerless.sum()), int((~headerless).sum())))
        stripped = routes[(routes.Evaluation == 'transformed_test:strip_headers')].iloc[0]
        self.assertEqual(stripped.n_threshold2, SIZES['test'])
        links = routes[(routes.Evaluation == 'transformed_test:strip_links')].iloc[0]
        self.assertEqual(links.n_threshold2, int(headerless.sum()))
        # v6: hai ngưỡng chỉ đổi nhãn ở dòng không có From; Rows_threshold2 khớp.
        frame = pd.read_csv(self.output / 'in_distribution.csv')
        self.assertEqual(set(frame.Comparison), {'two_minus_single', 'two_minus_frozen'})
        self.assertEqual(set(frame.Subset), {'all', 'threshold2_rows'})
        self.assertTrue((frame[frame.Subset == 'all'].Rows_threshold2 == int(headerless.sum())).all())
        from evaluate import positive_scores
        import pickle
        X = np.load(self.paths['augment_run'] / 'data_X_test.npy')
        with open(self.paths['augment_run'] / 'dumped_models' / 'classification' / 'MLP.pkl', 'rb') as handle:
            scores = positive_scores(pickle.load(handle), X)
        t2 = json.loads((self.output / 'thresholds.json').read_text(encoding='utf-8'))['threshold2']['value']
        flips = int(((scores >= 0.5) != np.where(headerless, scores >= t2, scores >= 0.5)).sum())
        row = frame[(frame.Subset == 'all') & (frame.Comparison == 'two_minus_single') & (frame.Metric == 'Recall')]
        self.assertEqual(int(row.Disagreements.iat[0]), flips)
        transformed = pd.read_csv(self.output / 'transformed_test.csv')
        self.assertEqual(list(transformed.Transform.unique()), list(at.TEST_TRANSFORMS))
        self.assertEqual(set(transformed.Comparison), {'two_minus_single'})

    def test_external_routes_and_unchanged_from_rows(self):
        routes = pd.read_csv(self.output / 'routes.csv', keep_default_na=False)
        ext = routes[routes.Evaluation.isin(['ephishllm', 'phishfuzzer'])]
        with_from = ext.Variant.str.endswith('+envelope') | ext.Variant.str.endswith('+sender')
        self.assertTrue(with_from.any() and (~with_from).any())
        self.assertTrue((ext[with_from].n_threshold1 == ext[with_from].n).all())
        self.assertTrue((ext[~with_from].n_threshold2 == ext[~with_from].n).all())
        frame = pd.read_csv(self.output / 'external_contrasts.csv', keep_default_na=False)
        self.assertEqual(sorted(frame.Dataset.unique()), ['ephishllm', 'phishfuzzer'])
        self.assertNotIn('spam', set(frame.Slice))
        same = frame[(frame.Comparison == 'two_minus_single') &
                     (frame.Variant.str.endswith('+envelope') | frame.Variant.str.endswith('+sender'))]
        self.assertTrue(len(same))
        self.assertTrue((same.Disagreements.astype(int) == 0).all())
        self.assertTrue((same.Delta.astype(float).fillna(0) == 0).all())
        # Arm đóng băng bằng ô results.csv của run 3a đóng băng.
        results = pd.read_csv(self.paths['ephishllm_run'] / 'results.csv')
        cell = results[(results.Detector == 'IAP') & (results.Model == 'MLP') & (results.placeholder == 'strip') &
                       (results.header == 'bare') & (results.Slice == 'en')]
        row = frame[(frame.Dataset == 'ephishllm') & (frame.Variant == 'strip+bare') & (frame.Slice == 'en') &
                    (frame.Comparison == 'two_minus_frozen') & (frame.Metric == 'Recall')]
        self.assertAlmostEqual(float(row['Baseline-value'].iat[0]), float(cell['recall'].iat[0]))
        self.assertAlmostEqual(float(row['Baseline-ROC-AUC'].iat[0]), float(cell['ROC-AUC'].iat[0]))
        self.assertTrue(frame[frame.Primary_variant.astype(str) == 'True'].Variant.isin(
            ['strip+bare', 'urls+sender']).all())

    def test_from_rows_match_independent_results(self):
        """Dòng có From: arm hai ngưỡng bằng ô results.csv của run 3a/3b tăng cường (biến thể envelope/sender) và bằng
        TN/FP/FN/TP tính lại từ data_X_test ở ngưỡng 1."""
        import pickle
        from evaluate import positive_scores
        frame = pd.read_csv(self.output / 'external_contrasts.csv', keep_default_na=False)
        checks = [('ephishllm', 'strip+envelope', {'placeholder': 'strip', 'header': 'envelope', 'Slice': 'all'}),
                  ('phishfuzzer', 'urls+sender', {'url': 'urls', 'header': 'sender', 'Slice': 'manual_seed',
                                                  'Language': 'all'})]
        for dataset, variant, cell in checks:
            results = pd.read_csv(self.paths['external_augment'] / dataset / 'results.csv', keep_default_na=False)
            mask = (results.Detector == 'IAP') & (results.Model == 'MLP')
            for key, value in cell.items():
                mask &= results[key].astype(str) == value
            self.assertEqual(int(mask.sum()), 1, (dataset, cell))
            selected = (frame.Dataset == dataset) & (frame.Variant == variant) & (frame.Slice == cell['Slice']) & \
                (frame.Comparison == 'two_minus_single') & (frame['New-arm'] == ht.TWO)
            if 'Language' in cell:
                selected &= frame.Language == cell['Language']
            for metric, column in (('Recall', 'recall'), ('FPR', 'FPR')):
                row = frame[selected & (frame.Metric == metric)]
                self.assertEqual(len(row), 1)
                self.assertAlmostEqual(float(row['New-value'].iat[0]), float(results[mask][column].iat[0]),
                                       places=12)
        features = np.load(self.paths['augment_export'] / 'features_test.npy')
        has_from = features[:, ht.route_index()] != 0
        X = np.load(self.paths['augment_run'] / 'data_X_test.npy')
        y = np.load(self.paths['augment_run'] / 'data_y_test.npy')
        with open(self.paths['augment_run'] / 'dumped_models' / 'classification' / 'MLP.pkl', 'rb') as handle:
            scores = positive_scores(pickle.load(handle), X)
        t2 = json.loads((self.output / 'thresholds.json').read_text(encoding='utf-8'))['threshold2']['value']
        two = ht.two_threshold_labels(scores, ~has_from, tat.IAP_THRESHOLDS['MLP'], t2)
        expected = (scores >= tat.IAP_THRESHOLDS['MLP'])[has_from]
        self.assertTrue(has_from.any())
        np.testing.assert_array_equal(two[has_from], expected)

    def test_v6_frozen_baseline_equals_evaluation_results(self):
        stored = pd.read_csv(self.paths['iap_run'] / 'evaluation_results.csv')
        stored = stored[stored.Model == 'MLP'].iloc[0]
        frame = pd.read_csv(self.output / 'in_distribution.csv')
        for metric in ('Recall', 'FPR'):
            row = frame[(frame.Subset == 'all') & (frame.Comparison == 'two_minus_frozen') & (frame.Metric == metric)]
            self.assertAlmostEqual(float(row['Baseline-value'].iat[0]), float(stored[metric]), places=12)

    def test_validation_copy_scores_recomputed_independently(self):
        from evaluate import select_threshold
        export = self.paths['augment_export']
        meta = pd.read_csv(export / 'validation_metadata.csv')
        features, texts = [], []
        for location in meta.Location:
            raw = Path(location.rsplit(':', 2)[0]).read_bytes()
            transformed, _ = at.transform_email(raw, 'strip_headers')
            text, vector, error = at.extract(transformed)
            self.assertIsNone(error)
            features.append(vector)
            texts.append(text)
        recomputed = mlp_scores(self.paths['augment_run'], np.stack(features), texts)
        copy = pd.read_csv(self.output / 'validation_copy.csv', keep_default_na=False, float_precision='round_trip')
        np.testing.assert_array_equal(copy.score.to_numpy(), recomputed)
        routed = np.stack(features)[:, ht.route_index()] == 0
        expected = select_threshold(meta.Class.to_numpy()[routed], recomputed[routed], 0.9)['threshold']
        t2 = json.loads((self.output / 'thresholds.json').read_text(encoding='utf-8'))['threshold2']['value']
        self.assertEqual(t2, expected)
        original = mlp_scores(self.paths['augment_run'], np.load(export / 'features_validation.npy'),
                              read_jsonl(export / 'text_validation.jsonl.gz'))
        changed = copy.changed.astype(str).eq('True').to_numpy()
        self.assertTrue(changed.any() and (~changed).any())
        self.assertTrue((recomputed[changed] != original[changed]).all())
        np.testing.assert_array_equal(recomputed[~changed], original[~changed])

    def test_transformed_strip_headers_values_recomputed(self):
        folder = self.paths['augment_export'] / 'test_transformed' / 'strip_headers'
        features = np.load(folder / 'features.npy')
        scores = mlp_scores(self.paths['augment_run'], features, read_jsonl(folder / 'text.jsonl.gz'))
        y = np.load(self.paths['augment_run'] / 'data_y_test.npy').astype(int)
        t1 = tat.IAP_THRESHOLDS['MLP']
        t2 = json.loads((self.output / 'thresholds.json').read_text(encoding='utf-8'))['threshold2']['value']
        headerless = features[:, ht.route_index()] == 0
        single = scores >= t1
        two = np.where(headerless, scores >= t2, scores >= t1)
        frame = pd.read_csv(self.output / 'transformed_test.csv')
        part = frame[(frame.Transform == 'strip_headers') & (frame.Subset == 'all')]

        def rate(labels, cls):
            return float(labels[y == cls].mean())

        for metric, cls in (('Recall', 1), ('FPR', 0)):
            row = part[part.Metric == metric].iloc[0]
            self.assertAlmostEqual(row['New-value'], rate(two, cls), places=12)
            self.assertAlmostEqual(row['Baseline-value'], rate(single, cls), places=12)
            self.assertEqual(int(row.Disagreements), int((two != single).sum()))

    def test_routing_reads_the_eml_bytes(self):
        """Một member envelope không có header From (byte trái với nhãn biến thể) phải đi ngưỡng 2."""
        paths = self.fresh('bytes')
        target = None
        for run in (paths['ephishllm_run'], paths['external_augment'] / 'ephishllm'):
            keys = email_keys(run, 'placeholder', 'row')
            target = next(k for k in keys if k[1:] == ('strip', 'envelope'))

            def builder(row, placeholder, header, target=target):
                if (row, placeholder, header) == target:
                    return et.build_eml(f'Notice {row}', f'Body {row} {placeholder} text', 'bare')
                return ephishllm_eml(row, placeholder, header)

            write_emails(run, keys, builder)
        output = self.tmp / 'bytes_out'
        code, log = run_ht(paths, output)
        self.assertEqual(code, 0, log)
        routes = pd.read_csv(output / 'routes.csv', keep_default_na=False)
        row = routes[(routes.Evaluation == 'ephishllm') & (routes.Variant == 'strip+envelope') &
                     (routes.Slice == 'all')].iloc[0]
        self.assertEqual((row.n_threshold2, row.n_threshold1), (1, row.n - 1))
        other = routes[(routes.Evaluation == 'ephishllm') & (routes.Variant == 'link_url+envelope') &
                       (routes.Slice == 'all')].iloc[0]
        self.assertEqual(other.n_threshold2, 0)

    def test_failed_validation_transform_keeps_the_original_row(self):
        from evaluate import select_threshold
        real = at.transform_email

        def flaky(raw, kind):
            data = raw if isinstance(raw, bytes) else raw.encode()
            if b'Message 16\n' in data:
                raise ValueError('malformed MIME')
            return real(raw, kind)

        output = self.tmp / 'failed_transform'
        with mock.patch.object(at, 'transform_email', flaky):
            code, log = run_ht(self.paths, output)
        self.assertEqual(code, 0, log)
        copy = pd.read_csv(output / 'validation_copy.csv', keep_default_na=False, float_precision='round_trip')
        failed = copy[copy.error != '']
        self.assertEqual(failed.RecordId.tolist(), ['id016'])
        self.assertIn('malformed MIME', failed.error.iat[0])
        self.assertEqual(str(failed.changed.iat[0]), 'False')
        original = np.load(self.paths['augment_export'] / 'features_validation.npy')[0, ht.route_index()]
        self.assertGreater(original, 0)
        self.assertEqual(float(failed['hdr_from_header_count'].iat[0]), float(original))
        self.assertEqual(failed.route.iat[0], 'threshold1')
        thresholds = json.loads((output / 'thresholds.json').read_text(encoding='utf-8'))
        self.assertEqual(thresholds['validation_copy']['errors'], 1)
        self.assertEqual(thresholds['threshold2']['validation_rows'], SIZES['validation'] - 1)
        routed = (copy.RecordId != 'id016').to_numpy()
        expected = select_threshold(copy.Class.to_numpy()[routed], copy.score.to_numpy()[routed], 0.9)['threshold']
        self.assertEqual(thresholds['threshold2']['value'], expected)

    # ------------------------------------------------------------------------------------------- refusals
    def test_reread_failure_writes_only_reread_failures(self):
        real = iap.iter_split_raw

        def broken(meta):
            for i, raw, error in real(meta):
                yield (i, None, 'record/message number not found in file') if i == 2 else (i, raw, error)

        output = self.tmp / 'reread'
        with mock.patch.object(iap, 'iter_split_raw', broken):
            code, log = run_ht(self.paths, output)
        self.assertEqual(code, 2, log)
        self.assertEqual([p.name for p in output.iterdir()], ['reread_failures.csv'])
        failures = pd.read_csv(output / 'reread_failures.csv')
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures.Split.iat[0], 'validation')

    def test_dedup_mismatch_writes_only_reread_failures(self):
        real = iap.iter_split_raw

        def altered(meta):
            for i, raw, error in real(meta):
                if i == 5 and raw is not None:
                    raw = (raw if isinstance(raw, bytes) else raw.encode()) + b'\nextra line\n'
                yield i, raw, error

        output = self.tmp / 'dedup'
        with mock.patch.object(iap, 'iter_split_raw', altered):
            code, log = run_ht(self.paths, output)
        self.assertEqual(code, 2, log)
        failures = pd.read_csv(output / 'reread_failures.csv')
        self.assertEqual(failures.reason.tolist(), ['dedup key mismatch'])
        self.assertEqual([p.name for p in output.iterdir()], ['reread_failures.csv'])

    def test_environment_mismatch_writes_nothing(self):
        real = at.extract

        def shifted(raw):
            text, vector, error = real(raw)
            if vector is not None:
                vector = vector.copy()
                vector[0] += 1.0
            return text, vector, error

        with mock.patch.object(at, 'extract', shifted):
            self.assert_refused(self.paths, r'\.venv311')

    def test_non_empty_output_is_refused(self):
        output = self.tmp / 'busy'
        output.mkdir()
        (output / 'x').write_text('x', encoding='utf-8')
        code, log = run_ht(self.paths, output)
        self.assertEqual(code, 2, log)
        self.assertEqual([p.name for p in output.iterdir()], ['x'])

    def test_misaligned_external_rows_are_refused(self):
        paths = self.fresh('rows')
        run = paths['external_augment'] / 'ephishllm'
        rows = pd.read_csv(run / 'rows.csv')
        rows.loc[0, 'kept'] = False
        rows.to_csv(run / 'rows.csv', index=False)
        tat.rehash_external(run)
        self.assert_refused(paths, 'keep different rows')

    def test_arm_differing_from_results_csv_is_refused(self):
        paths = self.fresh('cell')
        run = paths['phishfuzzer_run']
        results = pd.read_csv(run / 'results.csv')
        mask = (results.Detector == 'IAP') & (results.Model == 'MLP') & (results.Slice == 'rephrased')
        results.loc[mask, 'recall'] = 0.123
        et.save_csv(run / 'results.csv', results)
        tat.rehash_external(run)
        self.assert_refused(paths, 'not aligned')

    def test_different_emails_zip_is_refused(self):
        paths = self.fresh('zip')
        run = paths['external_augment'] / 'phishfuzzer'
        write_emails(run, email_keys(run, 'url', 'No.'), lambda r, u, h: phishfuzzer_eml(r + 1, u, h))
        self.assert_refused(paths, 'different emails.zip')
        paths = self.fresh('zip_tampered')
        with open(paths['ephishllm_run'] / 'emails.zip', 'ab') as handle:
            handle.write(b'\0')
        self.assert_refused(paths, 'emails.zip is missing or does not match')

    def test_wrong_augment_export_is_refused(self):
        paths = self.fresh('trained_from')
        other = paths['augment_export'].with_name('other_export')
        shutil.copytree(paths['augment_export'], other)
        self.assert_refused({**paths, 'augment_export': other}, 'is not the export the augmented run was trained')
        paths = self.fresh('export_tamper')
        with open(paths['augment_export'] / 'test_transformed' / 'strip_headers' / 'features.npy', 'ab') as handle:
            handle.write(b'\0')
        self.assert_refused(paths, 'differs from the hash')

    def test_external_run_of_another_iap_run_is_refused(self):
        paths = self.fresh('pins')
        shutil.rmtree(paths['external_augment'] / 'ephishllm')
        shutil.copytree(paths['ephishllm_run'], paths['external_augment'] / 'ephishllm')
        self.assert_refused(paths, 'iap_run_sha256 differs')

    def test_fresh_copy_is_accepted(self):
        paths = self.fresh('accepted')
        code, log = run_ht(paths, self.tmp / 'accepted_out')
        self.assertEqual(code, 0, log)
        # Cùng đầu vào cho cùng ngưỡng và cùng bảng (tất định).
        for name in ('thresholds.json', 'in_distribution.csv', 'external_contrasts.csv', 'routes.csv'):
            if name == 'thresholds.json':
                a = json.loads((self.output / name).read_text(encoding='utf-8'))
                b = json.loads((self.tmp / 'accepted_out' / name).read_text(encoding='utf-8'))
                self.assertEqual(a['threshold2']['value'], b['threshold2']['value'])
            else:
                self.assertEqual(tat.sha256(self.output / name), tat.sha256(self.tmp / 'accepted_out' / name), name)


if __name__ == '__main__':
    unittest.main()
