"""Test offline cho distilbert_baseline.py và download_distilbert.py (pha 4a): DistilBERT tí hon khởi tạo ngẫu nhiên
(không tải gì), chạy CPU với --allow-cpu trên export, run 1b và run IAP tổng hợp. Kiểm từ chối đầu vào, ghim trọng
số, ngưỡng chỉ chọn trên validation, chạy tiếp và từ chối sidecar bị sửa, kiểm cặp trên điểm tổng hợp, và từng dòng
của bảng I/O trong spec."""
import gzip
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import distilbert_baseline as db  # noqa: E402
import download_distilbert as dl  # noqa: E402
import ephishgen_iap as iap  # noqa: E402

PHISH = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED = 'please thanks regarding today tomorrow week office email attached hello'.split()
SPECIAL = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
TINY_HPARAMS = {'max_length': 24, 'epochs': 2, 'batch_size': 8, 'eval_batch_size': 16, 'learning_rate': 5e-4,
                'warmup_ratio': 0.1, 'char_window': 60}
EPH_THRESHOLDS = {'LR': 0.5, 'NB': 0.5, 'RF': 0.5, 'SVM': 0.0, 'MLP': 0.4567890123456789}
IAP_THRESHOLD = 0.4123456789012345
SIZES = {'train': 48, 'validation': 24, 'test': 30}


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def build_weights(folder):
    """DistilBERT 1 lớp, 32 chiều, vocab vài chục từ; chỉ 5 file ghim. Trả về pins {tên: {bytes, sha256}}."""
    import torch
    from transformers import DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizerFast
    folder = Path(folder)
    folder.mkdir(parents=True)
    vocab = SPECIAL + sorted(set(PHISH + LEGIT + SHARED)) + list('abcdefghijklmnopqrstuvwxyz') + ['!', '.', ',']
    staging = folder.parent / (folder.name + '_staging')
    staging.mkdir()
    (staging / 'vocab.txt').write_text('\n'.join(vocab) + '\n', encoding='utf-8')
    DistilBertTokenizerFast(vocab_file=str(staging / 'vocab.txt'), do_lower_case=True).save_pretrained(str(staging))
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
                              max_position_embeddings=64)
    DistilBertForMaskedLM(config).save_pretrained(str(staging), safe_serialization=True)
    for name in dl.FILES:
        shutil.copyfile(staging / name, folder / name)
    shutil.rmtree(staging)
    return {name: {'bytes': (folder / name).stat().st_size, 'sha256': sha256(folder / name)} for name in dl.FILES}


def build_world(root):
    """Export (metadata có _group), run 1b (fields, điểm test, ngưỡng), run IAP (MLP trên X tổng hợp), trọng số."""
    from sklearn.neural_network import MLPClassifier
    import pipeline_cache
    import preprocess
    from evaluate import classification_metrics, positive_scores
    root = Path(root)
    rng = np.random.default_rng(3)
    export, tfidf_run, iap_run = root / 'export', root / 'tfidf_run', root / 'iap_run'
    model_dir = iap_run / 'dumped_models' / 'classification'
    for folder in (export, tfidf_run, model_dir):
        folder.mkdir(parents=True)
    metas, fields = {}, {}
    for split, n in SIZES.items():
        records, rows = [], []
        for i in range(n):
            label = i % 2
            words = PHISH if label else LEGIT
            subject = ' '.join(rng.choice(words, size=3)).title()
            text = ' '.join(rng.choice(words + SHARED, size=int(rng.integers(5, 40))))
            if i == 2:  # subject và body đều rỗng
                subject, text = '', ''
            if i == 4:  # dài hơn char_window: đi qua nhánh cắt phần đầu
                text = ' '.join(rng.choice(words, size=60))
            record_id = hashlib.sha256(f'{split}-{i}'.encode()).hexdigest()
            records.append({'RecordId': record_id, 'Source': f'src{i % 3}', 'Location': f'x:{split}:message:{i}',
                            'Class': label, '_dedup_key': f'k{split}{i}', '_group': f'g{split}{i // 3}'})
            rows.append({'RecordId': record_id, 'subject': subject, 'text': text})
        metas[split], fields[split] = pd.DataFrame(records), rows
        metas[split].to_csv(export / f'{split}_metadata.csv', index=False)
    (export / 'features_manifest.json').write_text(json.dumps(
        {'kind': 'baseline_features', 'files': {f'{s}_metadata.csv': sha256(export / f'{s}_metadata.csv')
                                                for s in SIZES}}), encoding='utf-8')
    # Run 1b
    reread = {}
    for split in SIZES:
        write_jsonl_gz(tfidf_run / f'fields_{split}.jsonl.gz', fields[split])
        reread[split] = {'rows': SIZES[split], 'sha256': sha256(tfidf_run / f'fields_{split}.jsonl.gz')}
        (tfidf_run / f'fields_{split}.json').write_text(json.dumps(reread[split]), encoding='utf-8')
    y_test = metas['test'].Class.to_numpy()
    scores = metas['test'][['RecordId', 'Source', 'Class']].copy()
    for name in EPH_THRESHOLDS:
        scores[name] = np.clip(0.6 * y_test + rng.normal(0.2, 0.25, size=len(y_test)), 0, 1)
    scores.to_csv(tfidf_run / 'test_scores.csv.gz', index=False, compression='gzip')
    pd.DataFrame({'Model': list(EPH_THRESHOLDS), 'threshold': list(EPH_THRESHOLDS.values())}).to_csv(
        tfidf_run / 'validation_results.csv', index=False)
    pd.DataFrame({'dataset': ['x'], 'abs_delta': [0.0]}).to_csv(tfidf_run / 'linearsvc_check.csv', index=False)
    outputs = {n: sha256(tfidf_run / n) for n in ('linearsvc_check.csv', 'validation_results.csv',
                                                   'test_scores.csv.gz')}
    (tfidf_run / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'linearsvc_check': {'passed': True}, 'outputs_sha256': outputs, 'reread': reread,
        'config': {'export_sha256': iap.check_export(export)}}), encoding='utf-8')
    # Run IAP
    dim = 4
    width = dim + len(preprocess.BASELINE_FEATURE_NAMES)
    X = rng.normal(size=(len(y_test), width)).astype(np.float32)
    X[:, 0] += 2.0 * y_test
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=300, random_state=0).fit(X, y_test)
    with open(model_dir / 'MLP.pkl', 'wb') as handle:
        pickle.dump(model, handle)
    np.save(iap_run / 'data_X_test.npy', X, allow_pickle=False)
    np.save(iap_run / 'data_y_test.npy', y_test.astype(np.int64), allow_pickle=False)
    metas['test'].to_csv(iap_run / 'test_metadata.csv', index=False)
    pd.DataFrame([{'Model': 'MLP', **classification_metrics(y_test, positive_scores(model, X), IAP_THRESHOLD),
                   'Threshold': IAP_THRESHOLD}]).to_csv(iap_run / 'evaluation_results.csv', index=False)
    write_iap_manifest(iap_run, dim)
    pins = build_weights(root / 'weights')
    return {'root': root, 'export': export, 'tfidf_run': tfidf_run, 'iap_run': iap_run, 'weights': root / 'weights',
            'pins': pins, 'metas': metas}


def write_iap_manifest(iap_run, dim=4):
    import pipeline_cache
    import preprocess
    artifacts = ['data_X_test.npy', 'data_y_test.npy', 'test_metadata.csv', 'dumped_models/classification/MLP.pkl']
    manifest = {'status': 'complete', 'schema_version': 2, 'selected_model': 'MLP', 'test_used_for_selection': False,
                'models': {'MLP': {'file': 'MLP.pkl', 'threshold': IAP_THRESHOLD}},
                'settings': {'lemmatization': False, 'doc2vec_dim': dim,
                             'feature_names': list(preprocess.BASELINE_FEATURE_NAMES),
                             'preprocessing': {'signature': pipeline_cache.preprocessing_signature()[0]}},
                'artifacts': {a: sha256(Path(iap_run) / a) for a in artifacts}}
    (Path(iap_run) / 'dumped_models' / 'classification' / 'run_manifest.json').write_text(
        json.dumps(manifest), encoding='utf-8')


def run_world(world, output, **overrides):
    """db.run trên CPU (CUDA bị che), hyper-parameter tí hon, pins của trọng số tí hon."""
    kwargs = {'export': world['export'], 'tfidf_run': world['tfidf_run'], 'iap_run': world['iap_run'],
              'weights': world['weights'], 'allow_cpu': True, 'hparams': TINY_HPARAMS, 'pins': world['pins']}
    kwargs.update(overrides)
    with mock.patch('torch.cuda.is_available', return_value=False), \
            mock.patch.object(db, 'git_state', return_value={'git_commit': None, 'git_code_dirty': None}):
        return quiet(db.run, output, **kwargs)


def copy_world(world, target):
    shutil.copytree(world['root'], target)
    moved = {k: Path(target) / Path(world[k]).relative_to(world['root'])
             for k in ('export', 'tfidf_run', 'iap_run', 'weights')}
    return {**world, 'root': Path(target), **moved}


def state_of(output):
    return json.loads((Path(output) / db.CONFIG).read_text(encoding='utf-8'))


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.files = {'config.json': b'{"a": 1}', 'model.safetensors': b'weights-bytes'}
        self.pins = {n: {'bytes': len(c), 'sha256': hashlib.sha256(c).hexdigest()} for n, c in self.files.items()}
        self.folder = self.tmp / 'weights'
        self.folder.mkdir()
        for name, content in self.files.items():
            (self.folder / name).write_bytes(content)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_verify_folder_accepts_pinned_files_and_manifest(self):
        (self.folder / dl.MANIFEST).write_text('{}', encoding='utf-8')
        self.assertEqual(set(dl.verify_folder(self.folder, self.pins)), set(self.files))

    def test_tampered_missing_and_extra_files_are_named(self):
        (self.folder / 'model.safetensors').write_bytes(b'weights-bytez')
        with self.assertRaisesRegex(dl.VerificationError, 'model.safetensors'):
            dl.verify_folder(self.folder, self.pins)
        (self.folder / 'model.safetensors').unlink()
        with self.assertRaisesRegex(dl.VerificationError, 'model.safetensors'):
            dl.verify_folder(self.folder, self.pins)
        (self.folder / 'model.safetensors').write_bytes(self.files['model.safetensors'])
        (self.folder / 'pytorch_model.bin').write_bytes(b'pickle')
        with self.assertRaisesRegex(dl.VerificationError, 'pytorch_model.bin'):
            dl.verify_folder(self.folder, self.pins)

    def test_download_checks_size_and_hash_and_leaves_nothing_on_failure(self):
        pin = self.pins['config.json']
        dest = self.tmp / 'config.json'
        opener = lambda request, timeout: BytesIO(self.files['config.json'])  # noqa: E731
        self.assertEqual(dl.download(dest, 'https://example.invalid/x', pin, opener=opener), pin['sha256'])
        dest.unlink()
        for content in (b'{"a": 2}', b'{"a": 1} and more'):
            with self.assertRaises(dl.VerificationError):
                dl.download(dest, 'https://example.invalid/x', pin, opener=lambda r, timeout, c=content: BytesIO(c))
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + '.part').exists())

    def test_present_files_are_reverified_offline_without_request(self):
        out = self.tmp / 'out'
        out.mkdir()
        for name, content in self.files.items():
            (out / name).write_bytes(content)
        opener = mock.Mock(side_effect=AssertionError('no request may be sent'))
        with mock.patch.object(dl, 'FILES', self.pins):
            code, _ = quiet(dl.main, ['--out-dir', str(out)], opener=opener)
            self.assertEqual(code, 0)
            opener.assert_not_called()
            manifest = json.loads((out / dl.MANIFEST).read_text(encoding='utf-8'))
            self.assertEqual(manifest['revision'], dl.REVISION)
            (out / 'config.json').write_bytes(b'{"a": 3}')
            code, log = quiet(dl.main, ['--out-dir', str(out)], opener=opener)
        self.assertEqual(code, 2)
        self.assertIn('config.json', log)

    def test_real_pins_are_safetensors_only(self):
        self.assertEqual(set(dl.FILES), {'config.json', 'vocab.txt', 'tokenizer.json', 'tokenizer_config.json',
                                         'model.safetensors'})
        self.assertEqual(len(dl.REVISION), 40)


class TokenizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        build_weights(cls.tmp / 'weights')
        cls.tokenizer = db.load_tokenizer(cls.tmp / 'weights')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_head_window_gives_the_same_tokens_as_full_truncation(self):
        rng = np.random.default_rng(0)
        words = PHISH + LEGIT + ['zzz', 'Ünïcode', 'x' * 30, 'a.b,c!']
        texts = ['', 'hello', 'x' * 500, ('a ' * 300).strip(), ' ' * 200 + 'verify', 'verify\n\n' + '\t' * 90 + 'bank']
        texts += [' '.join(rng.choice(words, size=int(rng.integers(1, 120)))) for _ in range(60)]
        for window in (10, 40, 100, 100000):
            encoded, truncated = db.encode_texts(self.tokenizer, texts, 24, window, chunk=7)
            for text, ids, cut in zip(texts, encoded, truncated):
                reference = self.tokenizer(text, truncation=True, max_length=24)['input_ids']
                self.assertEqual(ids.tolist(), reference, (window, text[:40]))
                full = self.tokenizer(text, add_special_tokens=False)['input_ids']
                self.assertEqual(bool(cut), len(full) > 22)

    def test_empty_subject_and_body_is_an_empty_string(self):
        self.assertEqual(db.compose('', ''), '')
        self.assertEqual(db.compose(' ', '\n'), '')
        self.assertEqual(db.compose('Hi', ''), 'Hi\n\n')
        encoded, truncated = db.encode_texts(self.tokenizer, [''], 24, 60)
        self.assertEqual(encoded[0].tolist(), [self.tokenizer.cls_token_id, self.tokenizer.sep_token_id])
        self.assertFalse(truncated[0])


class SelectionTest(unittest.TestCase):
    def test_epoch_by_validation_ap_ties_to_earlier(self):
        rows = [{'epoch': 1, 'validation_average_precision': 0.9}, {'epoch': 2, 'validation_average_precision': 0.9}]
        self.assertEqual(db.select_epoch(rows), 1)
        rows[1]['validation_average_precision'] = 0.91
        self.assertEqual(db.select_epoch(rows), 2)

    def test_learning_rate_schedule(self):
        self.assertAlmostEqual(db.learning_rate(0, 100, 10, 1.0), 0.1)
        self.assertAlmostEqual(db.learning_rate(9, 100, 10, 1.0), 1.0)
        self.assertAlmostEqual(db.learning_rate(55, 100, 10, 1.0), 0.5)
        self.assertEqual(db.learning_rate(100, 100, 10, 1.0), 0.0)


class PairedTestsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = np.array([0, 1] * 100)
        self.groups = np.repeat(np.arange(50), 4)
        self.good = np.clip(self.y * 0.8 + rng.normal(0.1, 0.05, size=200), 0, 1)
        self.noisy = np.clip(self.y * 0.3 + rng.normal(0.35, 0.2, size=200), 0, 1)

    def test_identical_arms_have_zero_delta_and_p_one(self):
        frame = db.paired_tests(self.y, self.groups, {db.MODEL_LABEL: (self.good, 0.5), 'IAP MLP': (self.good, 0.5)},
                                resamples=200)
        self.assertEqual(len(frame), len(db.ba.PAIRED_METRICS))
        self.assertTrue((frame.Delta == 0).all() and (frame['CI-low'] == 0).all() and (frame['CI-high'] == 0).all())
        self.assertTrue((frame['McNemar-p'] == 1.0).all() and (frame.Disagreements == 0).all())

    def test_better_model_has_positive_deltas_and_exact_mcnemar(self):
        from scipy.stats import binomtest
        arms = {db.MODEL_LABEL: (self.good, 0.5), 'IAP MLP': (self.noisy, 0.5), 'E-PhishGen MLP': (self.noisy, 0.6)}
        frame = db.paired_tests(self.y, self.groups, arms, resamples=300)
        self.assertEqual(sorted(set(frame.Partner)), ['E-PhishGen MLP', 'IAP MLP'])
        auc = frame[(frame.Partner == 'IAP MLP') & (frame.Metric == 'ROC-AUC')].iloc[0]
        self.assertGreater(auc.Delta, 0)
        self.assertGreater(auc['CI-low'], 0)
        self.assertEqual(auc.Clusters, 50)
        ours = (self.good >= 0.5) == (self.y == 1)
        theirs = (self.noisy >= 0.5) == (self.y == 1)
        b, c = int(np.sum(ours & ~theirs)), int(np.sum(~ours & theirs))
        self.assertEqual((auc['Model-only-correct'], auc['Partner-only-correct']), (b, c))
        self.assertAlmostEqual(auc['McNemar-p'], binomtest(min(b, c), b + c, 0.5).pvalue, places=12)

    def test_bootstrap_is_seeded(self):
        arms = {db.MODEL_LABEL: (self.good, 0.5), 'IAP MLP': (self.noisy, 0.5)}
        first = db.paired_tests(self.y, self.groups, arms, resamples=100)
        second = db.paired_tests(self.y, self.groups, arms, resamples=100)
        pd.testing.assert_frame_equal(first, second)


class ReexecTest(unittest.TestCase):
    def test_main_reexecs_under_hash_seed_zero(self):
        argv = ['--output', 'somewhere']
        with mock.patch.dict('os.environ'), mock.patch.object(db.subprocess, 'run') as run:
            os.environ.pop('PYTHONHASHSEED', None)
            run.return_value.returncode = 5
            self.assertEqual(db.main(argv), 5)
        command, = run.call_args.args
        self.assertEqual(command, [sys.executable, str(Path(db.__file__).resolve()), *argv])
        self.assertEqual(run.call_args.kwargs['env']['PYTHONHASHSEED'], '0')


# ---------------------------------------------------------------------------------------------------------------
# Toàn bộ
# ---------------------------------------------------------------------------------------------------------------

class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import evaluate
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world, _ = quiet(build_world, cls.tmp / 'world')
        cls.output = cls.tmp / 'runs' / 'distilbert'
        cls.threshold_calls = []
        real = evaluate.select_threshold

        def spy(y, scores, min_precision=0.9):
            cls.threshold_calls.append((np.asarray(y).copy(), np.asarray(scores).copy()))
            return real(y, scores, min_precision)

        with mock.patch('evaluate.select_threshold', side_effect=spy):
            (cls.code, cls.log) = run_world(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def finished_copy(self, name):
        """Bản sao thư mục output đã xong; đầu vào vẫn là thế giới gốc (đường dẫn đầu vào nằm trong cấu hình)."""
        output = self.tmp / f'{name}_runs' / 'distilbert'
        shutil.copytree(self.output, output)
        return self.world, output

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        state = state_of(self.output)
        self.assertEqual(state['status'], 'complete')
        self.assertIs(state['test_used_for_selection'], False)
        for name in ('epochs.csv', 'validation_results.csv', 'evaluation_results.csv', 'evaluation_by_source.csv',
                     'validation_scores.csv.gz', 'test_scores.csv.gz', 'comparison_to_iap.csv', 'paired_tests.csv',
                     'selected_model/model.safetensors', 'selected_model/config.json'):
            self.assertTrue((self.output / name).exists(), name)
        self.assertEqual(set(state['outputs_sha256']), {'epochs.csv', 'validation_results.csv',
                                                         'evaluation_results.csv', 'evaluation_by_source.csv',
                                                         'validation_scores.csv.gz', 'test_scores.csv.gz',
                                                         'comparison_to_iap.csv', 'paired_tests.csv'})
        self.assertFalse((self.output / 'lock').exists())
        self.assertFalse(any(p.name.startswith('resume_state') for p in (self.output / 'checkpoints').iterdir()))
        config = state['config']
        self.assertEqual(config['weights']['files'], self.world['pins'])
        self.assertEqual(config['iap_run']['partner_threshold'], IAP_THRESHOLD)
        self.assertEqual(config['tfidf_run']['partner_threshold'], EPH_THRESHOLDS['MLP'])
        for key in ('code_sha256', 'libraries', 'python_hash_seed', 'hyperparameters', 'device'):
            self.assertIn(key, config)
        scores = pd.read_csv(self.output / 'test_scores.csv.gz', dtype={'RecordId': str})
        self.assertEqual(scores.RecordId.tolist(), self.world['metas']['test'].RecordId.tolist())
        evaluation = pd.read_csv(self.output / 'evaluation_results.csv')
        self.assertEqual(int(evaluation[['TN', 'FP', 'FN', 'TP']].sum(axis=1).iat[0]), SIZES['test'])
        by_source = pd.read_csv(self.output / 'evaluation_by_source.csv')
        self.assertEqual(int(by_source.Count.sum()), SIZES['test'])
        comparison = pd.read_csv(self.output / 'comparison_to_iap.csv')
        self.assertEqual(comparison.Source.iat[0], 'ALL')
        self.assertEqual(len(comparison), 1 + 3)
        tests = pd.read_csv(self.output / 'paired_tests.csv')
        self.assertEqual(len(tests), 2 * len(db.ba.PAIRED_METRICS))
        self.assertEqual(sorted(set(tests.Partner)), ['E-PhishGen MLP', 'IAP MLP'])
        self.assertTrue((tests['Bootstrap-resamples'] == 1000).all() and (tests['Bootstrap-seed'] == 0).all())
        self.assertTrue((tests['Clusters'] == self.world['metas']['test']._group.nunique()).all())
        # Giá trị (không chỉ hình dạng): ngưỡng và điểm của từng đối tác lấy đúng từ đầu vào của thế giới.
        from evaluate import classification_metrics, positive_scores
        with open(self.world['iap_run'] / 'dumped_models' / 'classification' / 'MLP.pkl', 'rb') as handle:
            iap_model = pickle.load(handle)
        X = np.load(self.world['iap_run'] / 'data_X_test.npy')
        y = self.world['metas']['test'].Class.to_numpy()
        iap_metrics = classification_metrics(y, positive_scores(iap_model, X), IAP_THRESHOLD)
        everything = comparison.iloc[0]
        self.assertEqual(everything.IAP_Threshold, IAP_THRESHOLD)
        threshold = state['threshold']['threshold']
        self.assertEqual(everything.Threshold, threshold)
        self.assertAlmostEqual(everything.IAP_Recall, iap_metrics['Recall'], places=12)
        self.assertAlmostEqual(everything.IAP_FPR, iap_metrics['FPR'], places=12)
        ours = classification_metrics(y, scores.DistilBERT.to_numpy(), threshold)
        for metric in ('Precision', 'Recall', 'F1-score', 'FPR'):
            self.assertAlmostEqual(everything[metric], ours[metric], places=12)
            self.assertAlmostEqual(everything[f'Delta_{metric}'], everything[metric] - everything[f'IAP_{metric}'],
                                   places=12)
        partner_thresholds = dict(zip(tests.Partner, tests['Partner-threshold']))
        self.assertEqual(partner_thresholds, {'IAP MLP': IAP_THRESHOLD, 'E-PhishGen MLP': EPH_THRESHOLDS['MLP']})
        self.assertTrue((tests['Model-threshold'] == threshold).all())
        recall = tests[(tests.Partner == 'IAP MLP') & (tests.Metric == 'Recall')].iloc[0]
        self.assertAlmostEqual(recall['Partner-value'], iap_metrics['Recall'], places=12)

    def test_every_choice_uses_validation_only(self):
        self.assertEqual(self.code, 0, self.log)
        y_val = self.world['metas']['validation'].Class.to_numpy()
        self.assertGreaterEqual(len(self.threshold_calls), TINY_HPARAMS['epochs'] + 1)
        for y, _ in self.threshold_calls:
            np.testing.assert_array_equal(y, y_val)
        epochs = pd.read_csv(self.output / 'epochs.csv')
        state = state_of(self.output)
        best = epochs.sort_values(['validation_average_precision', 'epoch'], ascending=[False, True]).epoch.iat[0]
        self.assertEqual(state['selected_epoch'], best)
        validation = pd.read_csv(self.output / 'validation_scores.csv.gz')
        from evaluate import select_threshold
        expected = select_threshold(y_val, validation.DistilBERT.to_numpy(), 0.9)
        evaluation = pd.read_csv(self.output / 'evaluation_results.csv')
        self.assertEqual(float(evaluation.Threshold.iat[0]), expected['threshold'])
        self.assertEqual(state['test_scores']['epoch'], best)

    def test_empty_subject_and_body_rows_are_kept_and_counted(self):
        self.assertEqual(self.code, 0, self.log)
        tokens = state_of(self.output)['tokens']
        for split in db.SPLITS:
            self.assertEqual(tokens[split]['empty_subject_and_body'], 1)
            self.assertEqual(tokens[split]['rows'], SIZES[split])
            self.assertGreaterEqual(tokens[split]['truncated'], 1)
        with np.load(self.output / 'tokens' / 'test.npz') as archive:
            offsets = archive['offsets']
        self.assertEqual(int(offsets[3] - offsets[2]), 2)  # [CLS] [SEP]

    def test_resume_skips_finished_stages(self):
        world, output = self.finished_copy('resume')
        before = state_of(output)['outputs_sha256']
        gz_before = {n: gzip.decompress((output / n).read_bytes()) for n in before if n.endswith('.gz')}
        with mock.patch.object(db, 'train_epoch', side_effect=AssertionError('must not train')), \
                mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')), \
                mock.patch.object(db, 'encode_texts', side_effect=AssertionError('must not tokenize')):
            code, log = run_world(world, output)
        self.assertEqual(code, 0, log)
        state = state_of(output)
        self.assertEqual(state['status'], 'complete')
        # .csv.gz được ghi lại; gzip lưu mtime trong header nên chỉ so nội dung đã giải nén.
        self.assertEqual({n: h for n, h in state['outputs_sha256'].items() if not n.endswith('.gz')},
                         {n: h for n, h in before.items() if not n.endswith('.gz')})
        for name, content in gz_before.items():
            self.assertEqual(gzip.decompress((output / name).read_bytes()), content, name)

    def test_tampered_sidecars_are_refused(self):
        for target in ('scores/validation_epoch_1.npz', 'scores/test.npz', 'checkpoints/epoch_2.safetensors',
                       'tokens/train.npz'):
            with self.subTest(target=target):
                world, output = self.finished_copy('tamper_' + target.replace('/', '_').replace('.', '_'))
                path = output / target
                content = bytearray(path.read_bytes())
                content[-1] ^= 1
                path.write_bytes(bytes(content))
                code, log = run_world(world, output)
                self.assertEqual(code, 2, log)
                self.assertIn(Path(target).name, log)
                self.assertEqual(state_of(output)['status'], 'refused')

    def test_different_configuration_is_refused(self):
        world, output = self.finished_copy('foreign')
        code, log = run_world(world, output, hparams={**TINY_HPARAMS, 'learning_rate': 1e-3})
        self.assertEqual(code, 2, log)
        self.assertIn('hyperparameters.learning_rate', log)
        self.assertEqual(state_of(output)['status'], 'complete')  # thư mục không bị đụng

    def test_stale_lock_is_refused(self):
        world, output = self.finished_copy('locked')
        (output / 'lock').write_text('pid=1\n', encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('lock', log)
        self.assertTrue((output / 'lock').exists())

    def test_edited_pinned_input_refuses_before_training_or_scoring(self):
        edits = {'export': lambda w: w['export'] / 'validation_metadata.csv',
                 'ephishgen_scores': lambda w: w['tfidf_run'] / 'test_scores.csv.gz',
                 'iap_artifact': lambda w: w['iap_run'] / 'data_X_test.npy',
                 'weights': lambda w: w['weights'] / 'model.safetensors',
                 'ephishgen_fields': lambda w: w['tfidf_run'] / 'fields_train.jsonl.gz'}
        with self.subTest(input='code_hash'):
            world, output = self.finished_copy('edit_code_hash')
            real = db.code_hashes()
            changed = {**real, 'evaluate.py': '0' * 64}
            with mock.patch.object(db, 'code_hashes', return_value=changed), \
                    mock.patch.object(db, 'train_epoch', side_effect=AssertionError('must not train')), \
                    mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                code, log = run_world(world, output)
            self.assertEqual(code, 2, log)
            self.assertIn('code_sha256.evaluate.py', log)
            self.assertEqual(state_of(output)['status'], 'complete')
        for name, locate in edits.items():
            with self.subTest(input=name):
                world, output = self.finished_copy('edit_' + name)
                path = locate(world)
                original = path.read_bytes()
                content = bytearray(original)
                content[-2] ^= 1
                try:
                    path.write_bytes(bytes(content))
                    with mock.patch.object(db, 'train_epoch', side_effect=AssertionError('must not train')), \
                            mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                        code, log = run_world(world, output)
                finally:
                    path.write_bytes(original)  # thế giới gốc dùng chung cho các test khác
                self.assertEqual(code, 2, log)
                self.assertEqual(state_of(output)['status'], 'complete')


class RefusalTest(unittest.TestCase):
    """Các dòng từ chối của bảng I/O, mỗi dòng trên một bản sao riêng của thế giới tổng hợp."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world, _ = quiet(build_world, cls.tmp / 'world')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        return copy_world(self.world, self.tmp / name), self.tmp / f'{name}_runs' / 'distilbert'

    def test_tampered_weight_file_trains_nothing(self):
        world, output = self.fresh('weights')
        path = world['weights'] / 'model.safetensors'
        content = bytearray(path.read_bytes())
        content[-1] ^= 1
        path.write_bytes(bytes(content))
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('model.safetensors', log)
        self.assertFalse(output.exists())

    def test_misaligned_1b_fields_train_nothing(self):
        world, output = self.fresh('misaligned')
        path = world['tfidf_run'] / 'fields_test.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
        rows[0], rows[1] = rows[1], rows[0]
        write_jsonl_gz(path, rows)
        # 1b ghi đúng hash của file đã đảo: chỉ phép kiểm thứ tự RecordId mới bắt được.
        manifest = json.loads((world['tfidf_run'] / 'manifest.json').read_text(encoding='utf-8'))
        manifest['reread']['test']['sha256'] = sha256(path)
        (world['tfidf_run'] / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        (world['tfidf_run'] / 'fields_test.json').write_text(json.dumps(manifest['reread']['test']), encoding='utf-8')
        with mock.patch.object(db, 'train_epoch', side_effect=AssertionError('must not train')):
            code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('not aligned', log)
        self.assertFalse((output / 'checkpoints').exists())

    def test_edited_1b_fields_are_refused_before_writing(self):
        world, output = self.fresh('edited_fields')
        path = world['tfidf_run'] / 'fields_train.jsonl.gz'
        content = bytearray(path.read_bytes())
        content[-1] ^= 1
        path.write_bytes(bytes(content))
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertFalse(output.exists())

    def test_no_cuda_without_allow_cpu_is_refused(self):
        world, output = self.fresh('no_cuda')
        code, log = run_world(world, output, allow_cpu=False)
        self.assertEqual(code, 2, log)
        self.assertIn('CUDA', log)
        self.assertFalse(output.exists())

    def test_iap_mismatch_keeps_scores_but_writes_no_comparison(self):
        world, output = self.fresh('iap_mismatch')
        meta_path = world['iap_run'] / 'test_metadata.csv'
        meta = pd.read_csv(meta_path, dtype={'RecordId': str})
        meta.loc[0, 'RecordId'] = 'f' * 64  # run IAP của một split khác, manifest vẫn tự nhất quán
        meta.to_csv(meta_path, index=False)
        write_iap_manifest(world['iap_run'])
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        state = state_of(output)
        self.assertEqual(state['status'], 'comparison_refused')
        self.assertIn('RecordIds differ', state['comparison']['reason'])
        for name in ('test_scores.csv.gz', 'validation_scores.csv.gz', 'evaluation_results.csv',
                     'evaluation_by_source.csv'):
            self.assertTrue((output / name).exists(), name)
        for name in ('comparison_to_iap.csv', 'paired_tests.csv'):
            self.assertFalse((output / name).exists(), name)

    def assert_comparison_refused(self, world, output, reason):
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        state = state_of(output)
        self.assertEqual(state['status'], 'comparison_refused')
        self.assertRegex(state['comparison']['reason'], reason)
        self.assertTrue((output / 'test_scores.csv.gz').exists())
        for name in ('comparison_to_iap.csv', 'paired_tests.csv'):
            self.assertFalse((output / name).exists(), name)

    def test_iap_confusion_mismatch_writes_no_comparison(self):
        world, output = self.fresh('iap_confusion')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'MLP', 'FP'] += 1
        frame.to_csv(path, index=False)
        self.assert_comparison_refused(world, output, 'TN/FP/FN/TP')

    def test_iap_label_mismatch_writes_no_comparison(self):
        world, output = self.fresh('iap_labels')
        meta_path, y_path = world['iap_run'] / 'test_metadata.csv', world['iap_run'] / 'data_y_test.npy'
        meta = pd.read_csv(meta_path, dtype={'RecordId': str})
        meta.loc[0, 'Class'] = 1 - meta.loc[0, 'Class']
        meta.to_csv(meta_path, index=False)
        y = np.load(y_path)
        y[0] = 1 - y[0]
        np.save(y_path, y, allow_pickle=False)
        write_iap_manifest(world['iap_run'])  # manifest IAP tự nhất quán, chỉ nhãn khác export
        self.assert_comparison_refused(world, output, 'labels.*differ')

    def test_resume_state_round_trip_with_enabled_scaler(self):
        import torch
        tmp = self.tmp / 'round_trip'
        (tmp / 'checkpoints').mkdir(parents=True)
        hp = {'no_weight_decay': ['bias'], 'weight_decay': 0.01, 'learning_rate': 1e-2}

        def build():
            torch.manual_seed(0)
            model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
            return model, db.build_optimizer(model, hp), torch.amp.GradScaler('cpu', init_scale=1024.0,
                                                                              growth_interval=2)

        model, optimizer, scaler = build()
        for _ in range(5):
            loss = model(torch.randn(8, 4)).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        self.assertTrue(scaler.is_enabled() and scaler.state_dict())
        db.save_resume_state(tmp, 1, 7, optimizer, scaler, 'weights-hash')
        _, restored, restored_scaler = build()
        self.assertEqual(db.load_resume_state(tmp, 1, 'weights-hash', restored, restored_scaler,
                                              torch.device('cpu')), 7)
        self.assertEqual(restored_scaler.state_dict(), scaler.state_dict())
        before, after = optimizer.state_dict(), restored.state_dict()
        self.assertEqual(after['param_groups'], before['param_groups'])
        self.assertEqual(set(after['state']), set(before['state']))
        for index, values in before['state'].items():
            self.assertEqual(set(after['state'][index]), set(values))
            for key, value in values.items():
                self.assertTrue(torch.equal(after['state'][index][key], value), (index, key))
                self.assertEqual(after['state'][index][key].shape, value.shape)
        with self.assertRaises(db.Refused):  # trạng thái của epoch khác thì không nạp
            db.load_resume_state(tmp, 2, 'weights-hash', restored, restored_scaler, torch.device('cpu'))

    def test_interrupted_training_resumes_after_the_finished_epoch(self):
        world, output = self.fresh('interrupted')
        real = db.train_epoch
        calls = []

        def stop_at_two(*args, **kwargs):
            calls.append(args[5])
            if args[5] == 2:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        with mock.patch.object(db, 'train_epoch', side_effect=stop_at_two):
            with self.assertRaises(KeyboardInterrupt):
                run_world(world, output)
        self.assertEqual(state_of(output)['status'], 'failed')
        self.assertTrue((output / 'checkpoints' / 'resume_state.safetensors').exists())
        self.assertFalse((output / 'lock').exists())
        calls.clear()

        def record(*args, **kwargs):
            calls.append(args[5])
            return real(*args, **kwargs)

        with mock.patch.object(db, 'train_epoch', side_effect=record):
            code, log = run_world(world, output)
        self.assertEqual(code, 0, log)
        self.assertEqual(calls, [2])
        self.assertIn('Resuming after epoch 1', log)
        self.assertEqual(state_of(output)['status'], 'complete')
        # AdamW, global_step và GradScaler được khôi phục: epoch 2 giống một lần chạy không bị ngắt (CPU).
        world_ref, output_ref = self.fresh('uninterrupted')
        code, log = run_world(world_ref, output_ref)
        self.assertEqual(code, 0, log)
        resumed, reference = pd.read_csv(output / 'epochs.csv'), pd.read_csv(output_ref / 'epochs.csv')
        self.assertEqual(resumed.steps.tolist(), reference.steps.tolist())
        np.testing.assert_allclose(resumed.train_loss, reference.train_loss, rtol=1e-6, atol=1e-9)
        with np.load(output / 'scores' / 'validation_epoch_2.npz') as a, \
                np.load(output_ref / 'scores' / 'validation_epoch_2.npz') as b:
            np.testing.assert_allclose(a['margin'], b['margin'], rtol=1e-6, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
