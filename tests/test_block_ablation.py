"""Test block_ablation.py trên bản xuất feature tổng hợp rất nhỏ (Doc2Vec 2 epoch, ứng viên nhỏ), offline."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import block_ablation as ba  # noqa: E402
import dataset_ablation as da  # noqa: E402
import train  # noqa: E402
from test_dataset_ablation import build_export  # noqa: E402

EPOCHS = 2


def small_candidates(y, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    return {'Logistic Regression': [LogisticRegression(max_iter=500, random_state=seed),
                                    LogisticRegression(C=0.05, max_iter=500, random_state=seed)],
            'Random Forest': [RandomForestClassifier(n_estimators=15, min_samples_leaf=2, random_state=seed,
                                                     n_jobs=1)]}


def hash_seed(value='0'):
    return mock.patch.dict(os.environ, {'PYTHONHASHSEED': value})


def quiet():
    return redirect_stdout(StringIO())


def tree_state(folder):
    return {p.relative_to(folder).as_posix(): ba.file_sha256(p) for p in sorted(Path(folder).rglob('*')) if p.is_file()}


class BlockAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # git status trên repo này mất vài giây mỗi lần; commit không ảnh hưởng phép kiểm nào ở đây.
        cls.git = mock.patch.object(da, 'git_state', return_value={'git_commit': None, 'git_code_dirty': None,
                                                                   'git_code_changes': []})
        cls.git.start()
        cls.addClassCleanup(cls.git.stop)  # chạy cả khi setUpClass lỗi giữa chừng
        cls.root = Path(tempfile.mkdtemp())
        cls.features = build_export(cls.root / 'features')
        with hash_seed(), quiet():
            metadata, manifest = da.load_metadata(cls.features)
            frames, _ = train.load_exported_features(cls.features)
            digest = da.file_sha256(cls.features / 'features_manifest.json')
            e3 = cls.root / 'e3'
            da.claim_output(e3, cls.features, digest)
            state = da.run_experiment('reference', frames, metadata, manifest, digest, e3, epochs=EPOCHS,
                                      candidates=small_candidates)
            assert state == 'complete', state
            cls.reference = e3 / 'reference'
            cls.output = cls.root / 'blocks'
            cls.code = cls.run_blocks(cls.reference, cls.output)
        cls.test = metadata['test'].reset_index(drop=True)
        cls.manifest = manifest

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    @classmethod
    def run_blocks(cls, reference, output):
        with redirect_stderr(StringIO()):
            return ba.run(cls.features, reference, output, epochs=EPOCHS, candidates=small_candidates)

    def config(self, folder=None):
        return json.loads(((folder or self.output) / ba.CONFIG).read_text(encoding='utf-8'))

    def copy_output(self, name):
        target = self.root / name
        shutil.copytree(self.output, target)
        return target

    # ------------------------------------------------------------ chạy đầy đủ

    def test_full_run_writes_every_output_and_reproduces_the_reference(self):
        self.assertEqual(self.code, 0)
        state = self.config()
        self.assertEqual((state['status'], state['reproduces_reference']), ('complete', True))
        self.assertEqual(state['config']['python_hash_seed'], '0')
        self.assertEqual(state['config']['inputs'], {'combined': [0, 234], 'doc2vec_only': [0, 100],
                                                     'engineered_only': [100, 234]})
        self.assertIn('block_ablation.py', state['config']['code_sha256'])
        self.assertEqual(state['config']['reference']['test_overall_sha256'],
                         ba.file_sha256(self.reference / 'test_overall.csv'))
        self.assertEqual(state['reference_library_differs'], {})  # cùng tiến trình, cùng thư viện
        for classifier in ('Logistic Regression', 'Random Forest'):
            row = state['reproduction'][classifier]
            # Reference lưu điểm float32: lệch chỉ do làm tròn float32 (< 1e-7 với điểm trong [0, 1]).
            self.assertLess(row['max_abs_score_diff'], 1e-7)
            self.assertEqual(row['label_flips_at_reference_threshold'], 0)
            self.assertTrue(row['threshold_equal'] and row['passed'])
            self.assertEqual(row['confusion_at_reference_threshold'], row['reference_confusion'])
        for name, digest in state['outputs_sha256'].items():
            self.assertEqual(ba.file_sha256(self.output / name), digest)
        overall = pd.read_csv(self.output / 'results_overall.csv')
        self.assertEqual(len(overall), 6)
        self.assertEqual(set(zip(overall.Input, overall.Classifier)),
                         {(i, c) for i in ba.INPUTS for c in ('Logistic Regression', 'Random Forest')})
        for column in ('Threshold', 'Validation-Precision', 'Validation-Recall', 'Recall', 'Precision', 'F1-score',
                       'F2-score', 'FPR', 'ROC-AUC', 'Average-Precision', 'TN', 'FP', 'FN', 'TP',
                       'convergence_warning'):
            self.assertIn(column, overall.columns)
        self.assertTrue((overall[['TN', 'FP', 'FN', 'TP']].sum(axis=1) == len(self.test)).all())
        reference = json.loads((self.reference / 'experiment.json').read_text(encoding='utf-8'))['models']
        combined = overall[overall.Input == 'combined'].set_index('Classifier')
        for classifier, row in combined.iterrows():
            self.assertAlmostEqual(row.Threshold, reference[classifier]['threshold'], places=12)  # CSV: ±1 ulp
        groups = pd.read_csv(self.output / 'results_by_group.csv')
        self.assertEqual(set(groups.Input), set(ba.INPUTS))
        self.assertEqual(len(groups), 3 * 2 * self.test.Group.nunique())
        with np.load(self.output / 'test_scores.npz') as scores:
            self.assertEqual(len(scores.files), 6)
            with np.load(self.reference / 'test_scores.npz') as ref:
                np.testing.assert_array_equal(scores['combined__Random Forest'].astype(np.float32), ref['Random Forest'])

    def test_columns_are_sliced_from_the_same_arrays(self):
        from evaluate import positive_scores
        from sklearn.base import clone
        from sklearn.preprocessing import StandardScaler
        folder = self.output / 'arrays'
        X_train, y_train = np.load(folder / 'X_train.npy'), np.load(folder / 'y_train.npy')
        X_test = np.load(folder / 'X_test.npy')
        self.assertEqual(X_train.shape[1], train.DOC2VEC_DIM + len(self.manifest['feature_names']))
        # engineered_only = cột 100–233: feature kỹ thuật đã scale bằng scaler fit trên train.
        raw_train = np.load(self.features / 'features_train.npy')
        raw_test = np.load(self.features / 'features_test.npy')
        scaled = StandardScaler().fit(raw_train).transform(raw_test)
        np.testing.assert_allclose(X_test[:, 100:], scaled, atol=1e-5)
        # doc2vec_only = cột 0–99: fit lại ứng viên thắng trên đúng các cột đó cho lại điểm đã lưu.
        cell = json.loads((self.output / 'cells' / 'doc2vec_only' / 'logistic_regression' / 'cell.json')
                          .read_text(encoding='utf-8'))
        self.assertEqual(cell['columns'], [0, 100])
        model = clone(small_candidates(y_train, ba.SEED)['Logistic Regression'][cell['decision']['candidate']])
        model.fit(X_train[:, :100], y_train)
        with np.load(self.output / 'test_scores.npz') as scores:
            np.testing.assert_allclose(positive_scores(model, X_test[:, :100]),
                                       scores['doc2vec_only__Logistic Regression'], rtol=0, atol=1e-12)
        validation = pd.read_csv(self.output / 'cells' / 'engineered_only' / 'logistic_regression'
                                 / 'validation_results.csv')
        self.assertEqual(len(validation), 2)  # mỗi ô tune lưới riêng của nó

    # ------------------------------------------------------------ chạy tiếp

    def test_resume_skips_vectorize_and_complete_cells(self):
        before = self.config()['outputs_sha256']
        with hash_seed(), quiet(), mock.patch('train.vectorize', side_effect=AssertionError('vectorize')), \
                mock.patch('train.tune_classifiers', side_effect=AssertionError('tune')):
            self.assertEqual(self.run_blocks(self.reference, self.output), 0)
        self.assertEqual(self.config()['outputs_sha256'], before)
        partial = self.copy_output('partial')
        shutil.rmtree(partial / 'cells' / 'engineered_only' / 'random_forest')
        with hash_seed(), quiet(), mock.patch('train.vectorize', side_effect=AssertionError('vectorize')), \
                mock.patch('train.tune_classifiers', wraps=train.tune_classifiers) as tune:
            self.assertEqual(self.run_blocks(self.reference, partial), 0)
        self.assertEqual(tune.call_count, 1)
        self.assertEqual(self.config(partial)['outputs_sha256'], before)

    def test_changed_arrays_are_refused(self):
        tampered = self.copy_output('tampered')
        path = tampered / 'arrays' / 'X_test.npy'
        values = np.load(path)
        values[0, 0] += 1.0
        np.save(path, values)
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(self.reference, tampered), 2)
        self.assertEqual(self.config(tampered)['status'], 'refused')
        self.assertIn('X_test.npy', self.config(tampered)['refusal'])
        self.assertFalse((tampered / 'lock').exists())

    def test_config_mismatch_is_refused_without_writing(self):
        mismatch = self.copy_output('mismatch')
        state = self.config(mismatch)
        state['config']['code_sha256']['train.py'] = '0' * 64
        (mismatch / ba.CONFIG).write_text(json.dumps(state), encoding='utf-8')
        before = tree_state(mismatch)
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(self.reference, mismatch), 2)
        self.assertEqual(tree_state(mismatch), before)
        before = tree_state(self.output)
        with hash_seed('1'), quiet():  # hash seed khác cũng là cấu hình khác
            self.assertEqual(self.run_blocks(self.reference, self.output), 2)
        self.assertEqual(tree_state(self.output), before)
        other = self.copy_output('other_export')
        marker = json.loads((other / ba.MARKER).read_text(encoding='utf-8'))
        marker['export_digest'] = '0' * 64
        (other / ba.MARKER).write_text(json.dumps(marker), encoding='utf-8')
        before = tree_state(other)
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(self.reference, other), 2)
        self.assertEqual(tree_state(other), before)
        foreign = self.root / 'foreign'
        foreign.mkdir()
        (foreign / 'notes.txt').write_text('x')
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(self.reference, foreign), 2)
        self.assertEqual(sorted(p.name for p in foreign.iterdir()), ['notes.txt'])
        with self.assertRaises(ba.Refused):
            ba.claim(self.features / 'inside', self.features, state['config'])
        with self.assertRaises(ba.Refused):
            ba.claim(self.output / 'nested', self.features, state['config'])

    # ------------------------------------------------------------ kiểm tái lập

    def broken_reference(self, name, edit_scores=None, edit_record=None, edit_overall=None):
        target = self.root / name / 'reference'
        shutil.copytree(self.reference, target)
        record = json.loads((target / 'experiment.json').read_text(encoding='utf-8'))
        if edit_scores:
            with np.load(target / 'test_scores.npz') as archive:
                scores = {k: archive[k].copy() for k in archive.files}
            edit_scores(scores, record)
            np.savez(target / 'test_scores.npz', **scores)
            record['test_scores_sha256'] = ba.file_sha256(target / 'test_scores.npz')
        if edit_record:
            edit_record(record)
        if edit_overall:  # trả về None thì xoá test_overall.csv
            frame = edit_overall(pd.read_csv(target / 'test_overall.csv'))
            if frame is None:
                (target / 'test_overall.csv').unlink()
            else:
                frame.to_csv(target / 'test_overall.csv', index=False)
        (target / 'experiment.json').write_text(json.dumps(record), encoding='utf-8')
        return target

    def run_broken(self, name, **edits):
        reference = self.broken_reference(name, **edits)
        output = self.root / f'{name}_out'
        with hash_seed(), quiet():
            code = self.run_blocks(reference, output)
        return code, output

    def test_score_difference_without_label_flip_stops_the_run(self):
        def nudge(scores, record):
            threshold = record['models']['Logistic Regression']['threshold']
            values = scores['Logistic Regression']
            index = int(np.flatnonzero((np.abs(values - threshold) > 0.01) & (values < 0.99))[0])
            values[index] += 1e-4  # xa ngưỡng: không đổi nhãn
        code, output = self.run_broken('nudge', edit_scores=nudge)
        self.assertEqual(code, 2)
        lr = self.assert_stopped_before_blocks(output)['Logistic Regression']
        self.assertGreater(lr['max_abs_score_diff'], 1e-6)
        self.assertEqual(lr['label_flips_at_reference_threshold'], 0)
        self.assertFalse(lr['passed'])

    def test_candidate_difference_stops_the_run(self):
        def other_candidate(record):
            record['models']['Random Forest']['candidate'] = 1
        code, output = self.run_broken('candidate', edit_record=other_candidate)
        self.assertEqual(code, 2)
        rf = self.assert_stopped_before_blocks(output)['Random Forest']
        self.assertEqual((rf['candidate'], rf['reference_candidate'], rf['passed']), (0, 1, False))

    def test_confusion_difference_stops_the_run(self):
        def edit(frame):
            row = (frame.Scope == 'all') & (frame.Model == 'Logistic Regression')
            frame.loc[row, 'TN'] -= 1
            frame.loc[row, 'FP'] += 1
            return frame
        code, output = self.run_broken('confusion', edit_overall=edit)
        self.assertEqual(code, 2)
        lr = self.assert_stopped_before_blocks(output)['Logistic Regression']
        self.assertNotEqual(lr['confusion_at_reference_threshold'], lr['reference_confusion'])
        self.assertFalse(lr['passed'])

    def test_missing_reference_test_overall_is_refused(self):
        code, output = self.run_broken('no_overall', edit_overall=lambda frame: None)
        self.assertEqual(code, 2)
        self.assertFalse(output.exists())

    def test_existing_lock_is_refused_and_kept(self):
        locked = self.copy_output('locked')
        (locked / 'lock').write_text('pid=1')
        before = tree_state(locked)
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(self.reference, locked), 2)
        self.assertEqual(tree_state(locked), before)
        self.assertTrue((locked / 'lock').exists())

    def assert_stopped_before_blocks(self, output):
        state = self.config(output)
        self.assertEqual((state['status'], state['reproduces_reference']), ('reproduction_failed', False))
        self.assertTrue((output / 'cells' / 'combined').exists())
        self.assertFalse((output / 'cells' / 'doc2vec_only').exists())
        self.assertFalse((output / 'cells' / 'engineered_only').exists())
        self.assertFalse((output / 'results_overall.csv').exists())
        return state['reproduction']

    def test_score_difference_or_label_flip_stops_the_run(self):
        def flip(scores, record):
            threshold = record['models']['Logistic Regression']['threshold']
            values = scores['Logistic Regression']
            index = int(np.flatnonzero(values < threshold)[0])
            values[index] = 0.999
        reference = self.broken_reference('flip', edit_scores=flip)
        output = self.root / 'flip_out'
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(reference, output), 2)
        details = self.assert_stopped_before_blocks(output)
        lr, rf = details['Logistic Regression'], details['Random Forest']
        self.assertFalse(lr['passed'])
        self.assertEqual(lr['label_flips_at_reference_threshold'], 1)
        self.assertGreater(lr['max_abs_score_diff'], 1e-6)
        self.assertTrue(rf['passed'])

    def test_threshold_difference_stops_the_run(self):
        def shift(record):
            record['models']['Random Forest']['threshold'] += 1e-9
        reference = self.broken_reference('shift', edit_record=shift)
        output = self.root / 'shift_out'
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(reference, output), 2)
        details = self.assert_stopped_before_blocks(output)
        self.assertFalse(details['Random Forest']['threshold_equal'])
        self.assertLess(details['Random Forest']['max_abs_score_diff'], 1e-7)
        self.assertTrue(details['Logistic Regression']['passed'])

    def test_unusable_reference_is_refused_before_anything_is_written(self):
        def other_export(record):
            record['export_digest'] = '0' * 64
        reference = self.broken_reference('wrong_export', edit_record=other_export)
        output = self.root / 'wrong_export_out'
        with hash_seed(), quiet():
            self.assertEqual(self.run_blocks(reference, output), 2)
        self.assertFalse(output.exists())

    # ------------------------------------------------------------ CLI

    def test_cli_reexecs_under_hash_seed_zero(self):
        environment = {k: v for k, v in os.environ.items() if k != 'PYTHONHASHSEED'}
        argv = ['--export', 'a', '--reference', 'b', '--output', 'c']
        with mock.patch.dict(os.environ, environment, clear=True), \
                mock.patch.object(ba.subprocess, 'run', return_value=SimpleNamespace(returncode=7)) as run, quiet():
            self.assertEqual(ba.main(argv), 7)
        (command,), kwargs = run.call_args
        self.assertEqual(command, [sys.executable, str(ROOT / 'block_ablation.py'), *argv])
        self.assertEqual(kwargs['env']['PYTHONHASHSEED'], '0')
        with quiet() as output, self.assertRaises(SystemExit) as stop:
            ba.main(['--help'])
        self.assertEqual(stop.exception.code, 0)
        self.assertIn('--reference', output.getvalue())


class ProductionCandidateTests(unittest.TestCase):
    def test_default_candidates_cover_the_four_classifiers_with_spec_grids(self):
        self.assertEqual(ba.classifier_names(None), list(ba.CLASSIFIERS))
        options = ba.default_candidates(np.array([0, 0, 1]), ba.SEED)  # không train gì
        self.assertTrue(set(ba.CLASSIFIERS) <= set(options))
        self.assertEqual({c: len(options[c]) for c in ba.CLASSIFIERS},
                         {'XGBoost': 6, 'Random Forest': 2, 'MLP': 2, 'Logistic Regression': 1})


class PairedTestMathTests(unittest.TestCase):
    def test_exact_mcnemar_hand_cases(self):
        self.assertAlmostEqual(ba.mcnemar_exact(1, 5), 14 / 64)  # 2 × P(X <= 1), X ~ B(6, 0,5) = 2 × 7/64
        self.assertAlmostEqual(ba.mcnemar_exact(5, 1), 14 / 64)
        self.assertEqual(ba.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(ba.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(ba.mcnemar_exact(0, 10), 2 / 1024)

    def test_weighted_metrics_match_sklearn_with_sample_weight(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 300)
        scores = np.round(rng.random(300) * 0.6 + y * 0.3, 1)  # nhiều điểm hoà
        arm = ba.WeightedArm(y, scores, 0.5)
        for weights in (np.ones(300), rng.integers(0, 3, 300).astype(float)):
            keep = weights > 0
            values = arm.metrics(weights)
            self.assertAlmostEqual(values['ROC-AUC'], roc_auc_score(y[keep], scores[keep], sample_weight=weights[keep]))
            self.assertAlmostEqual(values['Average-Precision'],
                                   average_precision_score(y[keep], scores[keep], sample_weight=weights[keep]))
            flagged = scores >= 0.5
            self.assertAlmostEqual(values['Recall'], weights[flagged & (y == 1)].sum() / weights[y == 1].sum())
            self.assertAlmostEqual(values['FPR'], weights[flagged & (y == 0)].sum() / weights[y == 0].sum())

    def test_cluster_bootstrap_draws_whole_clusters(self):
        codes = np.array([0, 0, 1, 2, 2, 2])
        weights = ba.cluster_weights(codes, 3, np.random.default_rng(0))
        for cluster in range(3):
            self.assertEqual(len(set(weights[codes == cluster])), 1)
        self.assertEqual(sum(weights[np.flatnonzero(codes == c)[0]] for c in range(3)), 3)

    def test_paired_tests_on_a_hand_case(self):
        test = pd.DataFrame({'Class': [1, 1, 0, 0, 1, 0], '_group': [0, 0, 1, 2, 3, 3]})
        decision = {'threshold': 0.5}
        combined = np.array([0.9, 0.9, 0.1, 0.1, 0.8, 0.2])  # đúng cả 6
        block = np.array([0.1, 0.9, 0.9, 0.1, 0.8, 0.2])  # sai dòng 0 (FN) và dòng 2 (FP)
        results = {('combined', 'M'): (decision, combined), ('doc2vec_only', 'M'): (decision, block),
                   ('engineered_only', 'M'): (decision, combined.copy())}
        frame = ba.paired_tests(test, results, ['M'], resamples=200, seed=0).set_index(['Block', 'Metric'])
        doc = frame.loc['doc2vec_only']
        self.assertEqual((doc.loc['Recall', 'Combined-only-correct'], doc.loc['Recall', 'Block-only-correct']), (2, 0))
        self.assertAlmostEqual(doc.loc['Recall', 'McNemar-p'], 0.5)  # 2 × P(X <= 0), X ~ B(2, 0,5)
        self.assertAlmostEqual(doc.loc['Recall', 'Delta'], 1 - 2 / 3)
        self.assertAlmostEqual(doc.loc['FPR', 'Delta'], 0 - 1 / 3)
        self.assertTrue((doc['CI-low'] <= doc['CI-high']).all())
        self.assertEqual(doc.loc['Recall', 'Clusters'], 4)
        same = frame.loc['engineered_only']  # khối giống hệt combined: chênh 0, khoảng [0, 0], p = 1
        self.assertTrue((same.Delta == 0).all() and (same['CI-low'] == 0).all() and (same['CI-high'] == 0).all())
        self.assertTrue((same['McNemar-p'] == 1.0).all() and (same.Disagreements == 0).all())


if __name__ == '__main__':
    unittest.main()
