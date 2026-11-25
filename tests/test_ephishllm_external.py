"""Test offline cho external_test.py và download_ephishllm.py (pha 3a, E-PhishLLM): dựng .eml, biến thể placeholder,
loại trùng exact/near/nội bộ, khoảng Wilson, số liệu trên dữ liệu tay, ngưỡng chỉ được đọc (không chọn), từ chối khi
hash dữ liệu sai, khi tái lập lệch và khi cấu hình khác, chạy tiếp ở mức bước. Dữ liệu và run đều tổng hợp, không cần
mạng; test chạy toàn bộ cần nltk (bỏ qua khi thiếu)."""
import email
import email.policy
import gzip
import hashlib
import json
import os
import pickle
import shutil
import struct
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

import download_ephishllm as dl  # noqa: E402
import ephishgen_baseline as eb  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
import external_test as et  # noqa: E402

try:  # nltk là phụ thuộc tạm thời, không có trong requirements.txt
    import nltk.stem  # noqa: F401
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
needs_nltk = unittest.skipUnless(HAS_NLTK, eb.NLTK_MESSAGE)
HASH_SEED = {'PYTHONHASHSEED': '0'}

PHISH = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED = 'please thanks regarding today tomorrow week office email attached hello'.split()


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


def headers_of(raw):
    return [name for name, _ in email.message_from_bytes(raw, policy=email.policy.compat32).items()]


def sentence(rng, words, n):
    return ' '.join(rng.choice(words + SHARED, size=n))


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class EmlTest(unittest.TestCase):
    def test_non_ascii_subject_round_trips_and_bare_has_no_sender(self):
        subject = 'Überprüfung Ihres Kontos – dringend, bitte sofort handeln, sonst wird Ihr Konto gesperrt (äöü)'
        body = 'Sehr geehrter Kunde,\n\nbitte prüfen Sie Ihr Konto.\nFrom here on\n'
        raw = et.build_eml(subject, body, 'bare')
        self.assertEqual(headers_of(raw), ['Subject', 'MIME-Version', 'Content-Type'])
        self.assertNotIn(b'From:', raw)
        self.assertTrue(raw.split(b'\n', 1)[0].isascii())  # Subject mã hoá RFC 2047
        self.assertEqual(iap.extract_fields(raw)[:2], (subject, body))

    def test_envelope_adds_constant_sender_and_keeps_fields(self):
        bare = et.build_eml('Quarterly report', 'Hello team\n', 'bare')
        envelope = et.build_eml('Quarterly report', 'Hello team\n', 'envelope')
        self.assertEqual(headers_of(envelope), ['From', 'To', 'Date', 'Subject', 'MIME-Version', 'Content-Type'])
        self.assertIn(b'example.com', envelope)
        self.assertEqual(iap.extract_fields(bare)[:2], iap.extract_fields(envelope)[:2])

    def test_line_break_in_subject_cannot_inject_a_header(self):
        raw = et.build_eml('Hello\nFrom: attacker@evil.test', 'body\n', 'bare')
        self.assertEqual(headers_of(raw), ['Subject', 'MIME-Version', 'Content-Type'])
        self.assertEqual(iap.extract_fields(raw)[0], 'Hello From: attacker@evil.test')

    def test_unknown_header_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            et.build_eml('s', 'b', 'full')


class PlaceholderTest(unittest.TestCase):
    TEXT = ('Dear [Name], click <<link>> or <<Verification Link>> now. See <<attachment>> and [URL], '
            '[Insert URL], [fictional URL], [here]. ' + '<<' + 'x' * 41 + '>>')

    def test_strip_removes_angle_tokens_only(self):
        result = et.strip_placeholders(self.TEXT)
        self.assertNotIn('<<link>>', result)
        self.assertNotIn('<<attachment>>', result)
        for kept in ('[Name]', '[URL]', '[Insert URL]', '[here]', '<<' + 'x' * 41 + '>>'):
            self.assertIn(kept, result)

    def test_link_url_replaces_link_like_tokens_in_both_forms(self):
        result = et.link_url_placeholders(self.TEXT)
        self.assertEqual(result.count(et.LINK_URL), 5)  # <<link>>, <<Verification Link>>, [URL], [Insert URL], [fictional URL]
        self.assertNotIn('<<attachment>>', result)
        for kept in ('[Name]', '[here]', '<<' + 'x' * 41 + '>>'):
            self.assertIn(kept, result)
        self.assertNotIn('[URL]', result)

    def test_apply_placeholder_covers_subject_and_body(self):
        subject, body = et.apply_placeholder('strip', 'Act now <<link>>', 'Go <<link>>')
        self.assertEqual((subject, body), ('Act now ', 'Go '))


class WilsonTest(unittest.TestCase):
    def test_known_values(self):
        low, high = et.wilson(5, 10)
        self.assertAlmostEqual(low, 0.236593, places=5)
        self.assertAlmostEqual(high, 0.763407, places=5)
        low, high = et.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.277533, places=5)
        self.assertEqual(et.wilson(0, 0), (None, None))
        low, high = et.wilson(10, 10)
        self.assertEqual(high, 1.0)
        self.assertAlmostEqual(low, 0.722467, places=5)


class MetricsTest(unittest.TestCase):
    def test_rates_on_hand_data(self):
        result = et.rate_metrics([0, 0, 0, 1, 1], [0.1, 0.6, 0.2, 0.9, 0.4], 0.5)
        self.assertEqual((result['TN'], result['FP'], result['FN'], result['TP']), (2, 1, 1, 1))
        self.assertAlmostEqual(result['FPR'], 1 / 3)
        self.assertEqual(result['recall'], 0.5)
        self.assertEqual(result['precision'], 0.5)
        self.assertEqual(result['F1'], 0.5)
        self.assertEqual(result['flag_rate'], 0.4)
        self.assertEqual((result['FPR_ci_low'], result['FPR_ci_high']), et.wilson(1, 3))
        self.assertAlmostEqual(result['ROC-AUC'], 5 / 6)
        self.assertEqual(result['threshold'], 0.5)

    def test_single_class_slice_has_no_auc(self):
        result = et.rate_metrics([0, 0], [0.7, 0.1], 0.5)
        self.assertIsNone(result['ROC-AUC'])
        self.assertIsNone(result['recall'])
        self.assertEqual(result['FPR'], 0.5)

    def test_results_table_slices_and_primary_flag(self):
        rows = pd.DataFrame({'row': [0, 1, 2, 3], 'type': [0, 1, 0, 1], 'Language': ['en', 'it', 'de', 'fr'],
                             'Slice': ['en', 'it', 'de', 'other'], 'kept': [True] * 4})
        iap_scores = {'rows': np.arange(4)}
        eph_scores = {'rows': np.arange(4)}
        for p, h in et.VARIANTS:
            iap_scores[f'MLP__{p}__{h}'] = np.array([0.1, 0.9, 0.6, 0.2])
            for model in eb.MODELS:
                eph_scores[f'{model}__{p}'] = np.array([0.2, 0.8, 0.1, 0.7])
        scores = et.score_table(rows, iap_scores, eph_scores, ['MLP'])
        self.assertEqual(len(scores), 4 * len(et.VARIANTS))
        thresholds = {'IAP': {'MLP': 0.5}, 'EPhishGen': {m: 0.5 for m in eb.MODELS}}
        results = et.results_table(scores, thresholds, {'IAP': 'MLP', 'EPhishGen': 'MLP'})
        self.assertEqual(len(results), (1 + len(eb.MODELS)) * len(et.VARIANTS) * len(et.SLICES))
        primary = results[results.primary]
        self.assertEqual(sorted(set(primary.Detector + ':' + primary.Model)), ['EPhishGen:MLP', 'IAP:MLP'])
        self.assertTrue(((primary.placeholder == 'strip') & (primary.header == 'bare')).all())
        row = results[(results.Detector == 'IAP') & (results.placeholder == 'strip') & (results.header == 'bare')]
        by_slice = row.set_index('Slice')
        self.assertEqual(by_slice.loc['all', 'FP'], 1)          # row 2 (de) flagged
        self.assertEqual(by_slice.loc['non_en', 'n'], 3)
        self.assertEqual(by_slice.loc['other', 'TP'], 0)        # row 3 (fr) missed
        self.assertEqual(by_slice.loc['en', 'FPR'], 0.0)

    def test_scores_must_align_with_rows(self):
        rows = pd.DataFrame({'row': [0, 1], 'type': [0, 1], 'Language': ['en', 'en'], 'Slice': ['en', 'en'],
                             'kept': [True, True]})
        with self.assertRaises(et.ConfigMismatch):
            et.score_table(rows, {'rows': np.array([0])}, {'rows': np.array([0, 1])}, [])


class ThresholdTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_thresholds_are_read_bit_for_bit(self):
        values = {'LR': 0.6764405335798326, 'NB': 0.16780243916648283, 'RF': 0.42807807933681546,
                  'SVM': 0.6848106814154282, 'MLP': 0.1755622977739103}
        pd.DataFrame({'Model': list(values), 'threshold': list(values.values())}).to_csv(
            self.tmp / 'validation_results.csv', index=False)
        read = et.read_ephishgen_thresholds(self.tmp / 'validation_results.csv')
        for model, value in values.items():
            self.assertEqual(struct.pack('>d', read[model]), struct.pack('>d', value))
        manifest = json.loads(json.dumps({'models': {'MLP': {'threshold': 0.01672104187309742}}}))
        self.assertEqual(struct.pack('>d', et.read_iap_thresholds(manifest)['MLP']),
                         struct.pack('>d', 0.01672104187309742))

    def test_missing_threshold_is_refused(self):
        pd.DataFrame({'Model': ['LR'], 'threshold': [0.5]}).to_csv(self.tmp / 'v.csv', index=False)
        with self.assertRaises(et.ConfigMismatch):
            et.read_ephishgen_thresholds(self.tmp / 'v.csv')


class OverlapTest(unittest.TestCase):
    """Exact (khoá dedup), near (shingle chứa ≥ 0,8), trùng nội bộ, email ngắn."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(0)
        self.long_body = sentence(rng, PHISH, 40)
        self.exact = ('Account notice', 'Your account needs attention today please respond')
        exported = {'train': [et.build_eml(*self.exact, 'envelope'),
                              et.build_eml('Other', 'completely unrelated words ' * 5, 'bare')],
                    'validation': [et.build_eml('Report', self.long_body, 'bare')],
                    'test': [et.build_eml('Lunch', sentence(rng, LEGIT, 30), 'bare')]}
        from pipeline_cache import _process
        for split, raws in exported.items():
            meta = pd.DataFrame({'RecordId': [f'{split}{i}' for i in range(len(raws))],
                                 'Source': [f'src_{split}'] * len(raws),
                                 '_dedup_key': [_process((r, 'identity', False))['_dedup_key'] for r in raws]})
            meta.to_csv(self.tmp / f'{split}_metadata.csv', index=False)
            with gzip.open(self.tmp / f'text_{split}.jsonl.gz', 'wt', encoding='utf-8') as handle:
                for raw in raws:
                    handle.write(json.dumps(_process((raw, 'features', False))['_clean_text']) + '\n')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_overlap(self, records):
        keys, texts = {}, {}
        from preprocess import compute_dedup_key
        for row, record in enumerate(records):
            for p in et.PLACEHOLDERS:
                subject, body = et.apply_placeholder(p, record['Subject'], record['Body'])
                if p == 'strip':
                    texts[row] = f'{subject} {body}'
                for h in et.HEADERS:
                    keys[(row, p, h)] = compute_dedup_key(et.build_eml(subject, body, h))
        return quiet(et.find_overlaps, records, keys, texts, self.tmp)[0]

    def test_exact_near_internal_and_short(self):
        near_body = self.long_body + ' extra closing words'
        records = [
            {'Subject': self.exact[0], 'Body': self.exact[1], 'Language': 'en', 'type': 1},       # exact (train0)
            {'Subject': 'Weekly report', 'Body': near_body, 'Language': 'en', 'type': 1},       # near (validation0)
            {'Subject': 'Hi', 'Body': 'Short note', 'Language': 'it', 'type': 0},               # kept, skipped
            {'Subject': 'Budget review', 'Body': 'distinct legit text about budgets and quarterly team plans '
             'for the coming months with several more words', 'Language': 'de', 'type': 0},     # kept
            {'Subject': 'Hi', 'Body': 'Short note', 'Language': 'it', 'type': 1},               # internal dup of 2
        ]
        rows, excluded = self.run_overlap(records)
        reasons = dict(zip(excluded.row, excluded.reason))
        self.assertEqual(reasons, {0: 'exact_iap', 1: 'near_iap', 4: 'internal_duplicate'})
        exact = excluded.set_index('row').loc[0]
        self.assertEqual((exact.matched_RecordId, exact.matched_Source, exact.matched_split),
                         ('train0', 'src_train', 'train'))
        near = excluded.set_index('row').loc[1]
        self.assertEqual((near.matched_RecordId, near.matched_split), ('validation0', 'validation'))
        self.assertGreaterEqual(near.containment, et.NEAR_THRESHOLD)
        self.assertEqual(int(excluded.set_index('row').loc[4].duplicate_of_row), 2)
        self.assertEqual(rows.kept.tolist(), [False, False, True, True, False])
        self.assertTrue(rows.set_index('row').loc[2].near_check_skipped)
        self.assertFalse(rows.set_index('row').loc[3].near_check_skipped)
        summary = et.overlap_summary(rows, excluded)
        self.assertEqual(summary['excluded_by_reason'], {'exact_iap': 1, 'internal_duplicate': 1, 'near_iap': 1})
        self.assertEqual(summary['near_check_skipped_kept'], 1)

    def test_shingle_hash_is_deterministic(self):
        tokens = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta']
        self.assertEqual(et.shingle_digest(tokens), hashlib.blake2b(' '.join(tokens).encode(), digest_size=8).digest())
        self.assertEqual(len(et.shingle_set(tokens[:7])), 0)


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.content = b'[{"Subject": "s", "Body": "b", "Language": "en", "type": 0}]'
        self.pins = mock.patch.multiple(dl, SIZE=len(self.content), SHA256=hashlib.sha256(self.content).hexdigest())
        self.pins.start()

    def tearDown(self):
        self.pins.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_source_import_and_offline_reverify(self):
        source = self.tmp / 'clone.json'
        source.write_bytes(self.content)
        out = self.tmp / 'out'
        code, _ = quiet(dl.main, ['--out-dir', str(out), '--source', str(source)])
        self.assertEqual(code, 0)
        manifest = json.loads((out / dl.MANIFEST).read_text(encoding='utf-8'))
        self.assertEqual((manifest['sha256'], manifest['commit']), (dl.SHA256, dl.COMMIT))
        self.assertTrue(manifest['method'].startswith('source'))
        with mock.patch.object(dl, 'download', side_effect=AssertionError('no request may be sent')):
            code, text = quiet(dl.main, ['--out-dir', str(out)])
        self.assertEqual(code, 0)
        self.assertIn('no request sent', text)

    def test_wrong_source_and_tampered_file_are_refused(self):
        bad = self.tmp / 'bad.json'
        bad.write_bytes(self.content[:-1] + b' ')
        out = self.tmp / 'out'
        code, text = quiet(dl.main, ['--out-dir', str(out), '--source', str(bad)])
        self.assertEqual(code, 2)
        self.assertIn('bad.json', text)
        self.assertFalse((out / dl.FILE_NAME).exists())
        (out / dl.FILE_NAME).write_bytes(self.content[:-1] + b' ')
        code, text = quiet(dl.main, ['--out-dir', str(out)])
        self.assertEqual(code, 2)
        self.assertIn('delete', text)

    def test_download_checks_size_and_hash(self):
        class Response:
            def __init__(self, data):
                self.data = [data, b'']

            def read(self, _):
                return self.data.pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        dest = self.tmp / dl.FILE_NAME
        dl.download(dest, opener=lambda url, timeout: Response(self.content))
        self.assertEqual(dest.read_bytes(), self.content)
        dest.unlink()
        bad_bodies = (self.content + b'x', self.content[:-3], self.content[:-1] + b'!')  # dài, cắt, cùng cỡ sai hash
        for body in bad_bodies:
            with self.assertRaises(dl.VerificationError):
                dl.download(dest, opener=lambda url, timeout, body=body: Response(body))
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + '.part').exists())

    def test_network_failure_exits_1_without_partial_file(self):
        class Broken:
            calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _):
                Broken.calls += 1
                if Broken.calls == 1:
                    return b'[{'
                raise OSError('connection reset')

        out = self.tmp / 'out'
        with mock.patch('urllib.request.urlopen', lambda url, timeout: Broken()):
            code, text = quiet(dl.main, ['--out-dir', str(out)])
        self.assertEqual(code, 1)
        self.assertIn('Download failed', text)
        self.assertFalse((out / dl.FILE_NAME).exists())
        self.assertFalse((out / (dl.FILE_NAME + '.part')).exists())


class LoadRecordsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, records):
        path = self.tmp / 'data.json'
        path.write_text(json.dumps(records), encoding='utf-8')
        content = path.read_bytes()
        with mock.patch.multiple(dl, SIZE=len(content), SHA256=hashlib.sha256(content).hexdigest()):
            return et.load_records(path)

    def test_schema_is_checked(self):
        good = {'Subject': 's', 'Body': 'b', 'Language': 'en', 'type': 1}
        self.assertEqual(self.load([good]), [good])
        for bad in ({**good, 'type': '1'}, {**good, 'type': True}, {k: v for k, v in good.items() if k != 'Language'}):
            with self.assertRaises(et.ConfigMismatch):
                self.load([good, bad])


class ReexecTest(unittest.TestCase):
    def test_main_reexecs_under_hash_seed_zero(self):
        argv = ['--output', 'somewhere', '--workers', '1']
        with mock.patch.dict('os.environ'), mock.patch.object(et.subprocess, 'run') as run:
            os.environ.pop('PYTHONHASHSEED', None)
            run.return_value.returncode = 7
            self.assertEqual(et.main(argv), 7)
        command, = run.call_args.args
        self.assertEqual(command, [sys.executable, str(Path(et.__file__).resolve()), *argv])
        self.assertEqual(run.call_args.kwargs['env']['PYTHONHASHSEED'], '0')


# ---------------------------------------------------------------------------------------------------------------
# Toàn bộ: export, run IAP, run 1b và dữ liệu ngoài tổng hợp
# ---------------------------------------------------------------------------------------------------------------

def write_jsonl_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def build_world(root):
    """Export (metadata, text), run IAP (Doc2Vec 8 chiều, scaler, MLP + Logistic Regression), run 1b (fields,
    ngưỡng, điểm test), dữ liệu E-PhishLLM; trả về dict đường dẫn."""
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    import pipeline_cache
    import preprocess
    from evaluate import classification_metrics, positive_scores
    root = Path(root)
    rng = np.random.default_rng(7)
    raw_dir, export, iap_run, tfidf_run = root / 'raw', root / 'export', root / 'iap_run', root / 'tfidf_run'
    for folder in (raw_dir, export, iap_run / 'dumped_models' / 'classification', tfidf_run):
        folder.mkdir(parents=True)
    sizes = {'train': 70, 'validation': 20, 'test': 24}
    metas, raws = {}, {}
    for split, n in sizes.items():
        records, split_raws = [], []
        for i in range(n):
            label = i % 2
            words = PHISH if label else LEGIT
            raw = et.build_eml(sentence(rng, words, 4).title(), sentence(rng, words, 30) + '\n', 'envelope')
            path = raw_dir / f'{split}_{i}.eml'
            path.write_bytes(raw)
            location = f'{path}:message:0'
            records.append({'RecordId': hashlib.sha256(location.encode()).hexdigest(), 'Source': f'src{i % 3}',
                            'Location': location, 'Class': label,
                            '_dedup_key': pipeline_cache._process((raw, 'identity', False))['_dedup_key']})
            split_raws.append(raw)
        metas[split], raws[split] = pd.DataFrame(records), split_raws
        metas[split].to_csv(export / f'{split}_metadata.csv', index=False)
    processed = {s: [pipeline_cache._process((r, 'features', False)) for r in raws[s]] for s in sizes}
    for split in sizes:
        write_jsonl_gz(export / f'text_{split}.jsonl.gz', [p['_clean_text'] for p in processed[split]])
    files = {}
    for split in sizes:
        for name in (f'{split}_metadata.csv', f'text_{split}.jsonl.gz'):
            files[name] = iap.file_sha256(export / name)
    (export / 'features_manifest.json').write_text(json.dumps({'kind': 'baseline_features', 'files': files}),
                                                   encoding='utf-8')
    # Run IAP
    model_dir = iap_run / 'dumped_models' / 'classification'
    tagged = [TaggedDocument(preprocess.tokenize_text(p['_clean_text']) or ['emptyemailtoken'], [i])
              for i, p in enumerate(processed['train'])]
    doc2vec = Doc2Vec(vector_size=8, dm=0, min_count=1, epochs=5, seed=42, workers=1)
    doc2vec.build_vocab(tagged)
    doc2vec.train(tagged, total_examples=len(tagged), epochs=5)
    features = {s: np.stack([np.asarray(preprocess.baseline_feature_vector(p), dtype=np.float32)
                             for p in processed[s]]) for s in sizes}
    scaler = StandardScaler().fit(features['train'])

    def vectors(split):
        doc = np.asarray([preprocess.infer_document_vector(doc2vec, p['_clean_text'], 5) for p in processed[split]],
                         dtype=np.float32)
        return np.hstack([doc, scaler.transform(features[split]).astype(np.float32)])

    X = {s: vectors(s) for s in ('train', 'test')}
    y = {s: metas[s].Class.to_numpy(dtype=np.int64) for s in sizes}
    classifiers = {'MLP': MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=0),
                   'Logistic Regression': LogisticRegression(max_iter=1000)}
    thresholds = {'MLP': 0.4123456789012345, 'Logistic Regression': 0.5876543210987654}
    evaluation = []
    for name, model in classifiers.items():
        model.fit(X['train'], y['train'])
        with open(model_dir / f'{name}.pkl', 'wb') as handle:
            pickle.dump(model, handle)
        evaluation.append({'Model': name, **classification_metrics(y['test'], positive_scores(model, X['test']),
                                                                   thresholds[name]), 'Threshold': thresholds[name]})
    pd.DataFrame(evaluation).to_csv(iap_run / 'evaluation_results.csv', index=False)
    with open(model_dir / 'model_dbow.pkl', 'wb') as handle:
        pickle.dump(doc2vec, handle)
    with open(model_dir / 'feature_scaler.pkl', 'wb') as handle:
        pickle.dump(scaler, handle)
    np.save(iap_run / 'data_X_test.npy', X['test'], allow_pickle=False)
    np.save(iap_run / 'data_y_test.npy', y['test'], allow_pickle=False)
    metas['test'].to_csv(iap_run / 'test_metadata.csv', index=False)
    artifacts = ['data_X_test.npy', 'data_y_test.npy', 'test_metadata.csv',
                 *(f'dumped_models/classification/{n}' for n in ('model_dbow.pkl', 'feature_scaler.pkl',
                                                                 'MLP.pkl', 'Logistic Regression.pkl'))]
    manifest = {'status': 'complete', 'schema_version': 2, 'selected_model': 'MLP', 'test_used_for_selection': False,
                'models': {name: {'file': f'{name}.pkl', 'threshold': thresholds[name]} for name in classifiers},
                'settings': {'lemmatization': False, 'doc2vec_dim': 8, 'inference_epochs': 5,
                             'feature_names': list(preprocess.BASELINE_FEATURE_NAMES),
                             'preprocessing': {'signature': pipeline_cache.preprocessing_signature()[0]}},
                'artifacts': {a: iap.file_sha256(iap_run / a) for a in artifacts}}
    (model_dir / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    # Run 1b
    reread = {}
    for split in sizes:
        rows = [{'RecordId': rid, **dict(zip(('subject', 'text'), iap.extract_fields(raw)[:2]))}
                for rid, raw in zip(metas[split].RecordId, raws[split])]
        write_jsonl_gz(tfidf_run / f'fields_{split}.jsonl.gz', rows)
        reread[split] = {'rows': len(rows), 'sha256': iap.file_sha256(tfidf_run / f'fields_{split}.jsonl.gz')}
        (tfidf_run / f'fields_{split}.json').write_text(json.dumps(reread[split]), encoding='utf-8')
    frames = {s: iap.build_features(*iap.load_fields(tfidf_run, s, metas[s].astype({'RecordId': str})))
              for s in sizes}
    quiet(iap.train_and_score, tfidf_run, frames, y, 42, True)
    scores = metas['test'][['RecordId', 'Source', 'Class']].copy()
    for name in eb.MODELS:
        with np.load(iap.score_path(tfidf_run, name)) as stored:
            scores[name] = stored['test_scores']
    scores.to_csv(tfidf_run / 'test_scores.csv.gz', index=False, compression='gzip')
    eph_thresholds = {'LR': 0.5123456789012345, 'NB': 0.4987654321098765, 'RF': 0.5, 'SVM': 0.0123456789,
                      'MLP': 0.4567890123456789}
    pd.DataFrame({'Model': list(eph_thresholds), 'threshold': list(eph_thresholds.values())}).to_csv(
        tfidf_run / 'validation_results.csv', index=False)
    pd.DataFrame({'dataset': ['x'], 'abs_delta': [0.0]}).to_csv(tfidf_run / 'linearsvc_check.csv', index=False)
    outputs = {n: iap.file_sha256(tfidf_run / n) for n in ('linearsvc_check.csv', 'validation_results.csv',
                                                            'test_scores.csv.gz')}
    (tfidf_run / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'linearsvc_check': {'passed': True}, 'outputs_sha256': outputs, 'reread': reread,
        'config': {'export_sha256': iap.check_export(export)}}), encoding='utf-8')
    # E-PhishLLM tổng hợp
    exact_raw = raws['train'][0]
    exact_subject, exact_body = iap.extract_fields(exact_raw)[:2]
    records = [{'Subject': exact_subject, 'Body': exact_body, 'Language': 'en', 'type': 0}]   # trùng exact IAP
    languages = ['en', 'en', 'it', 'de', 'fr', 'en', 'it', 'de', 'es', 'en']
    for i, language in enumerate(languages):
        label = i % 2
        words = PHISH if label else LEGIT
        body = sentence(rng, words, 25) + (' Click <<link>> to [Insert URL] now.' if label else ' See [URL].')
        records.append({'Subject': sentence(rng, words, 3) + (' é' if language != 'en' else ''), 'Body': body,
                        'Language': language, 'type': label})
    records.append(dict(records[2]))                                                           # trùng nội bộ
    records.append({'Subject': 'Hi', 'Body': 'Ok thanks', 'Language': 'en', 'type': 0})       # ngắn
    data = root / 'data' / dl.FILE_NAME
    data.parent.mkdir()
    data.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    return {'root': root, 'export': export, 'iap_run': iap_run, 'tfidf_run': tfidf_run, 'data': data,
            'records': records, 'eph_thresholds': eph_thresholds, 'iap_thresholds': thresholds}


@needs_nltk
class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world, _ = quiet(build_world, cls.tmp / 'world')
        content = cls.world['data'].read_bytes()
        cls.pins = mock.patch.multiple(dl, SIZE=len(content), SHA256=hashlib.sha256(content).hexdigest())
        cls.pins.start()
        cls.env = mock.patch.dict('os.environ', HASH_SEED)
        cls.env.start()
        cls.output = cls.tmp / 'runs' / 'external' / 'ephishllm'
        with mock.patch('evaluate.select_threshold', side_effect=AssertionError('thresholds must be read')):
            (cls.code, cls.log) = quiet(et.main, cls.args(cls.world, cls.output))

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.pins.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def args(world, output, **overrides):
        values = {'--data': world['data'], '--export': world['export'], '--iap-run': world['iap_run'],
                  '--tfidf-run': world['tfidf_run'], '--output': output, '--workers': 1}
        values.update(overrides)
        return [item for key, value in values.items() for item in (key, str(value))]

    def copy_world(self, name):
        target = self.tmp / name
        shutil.copytree(self.world['root'], target)
        return {**self.world, 'root': target, **{k: target / Path(self.world[k]).relative_to(self.world['root'])
                                                 for k in ('export', 'iap_run', 'tfidf_run', 'data')}}

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        for name in ('scores.csv.gz', 'results.csv', 'results_primary.csv', 'excluded.csv', 'emails.zip',
                     'reproduction_iap_features.csv', 'reproduction_iap_confusion.csv', 'reproduction_ephishgen.csv'):
            self.assertTrue((self.output / name).exists(), name)
        self.assertFalse((self.output / et.MISMATCH_FILE).exists())
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(manifest['overlap']['excluded_by_reason'], {'exact_iap': 1, 'internal_duplicate': 1})
        self.assertEqual(manifest['overlap']['near_check_skipped'], 1)
        excluded = pd.read_csv(self.output / 'excluded.csv')
        self.assertEqual(excluded.set_index('row').loc[0, 'matched_split'], 'train')
        results = pd.read_csv(self.output / 'results.csv')
        kept = manifest['overlap']['kept']
        self.assertEqual(kept, len(self.world['records']) - 2)
        self.assertEqual(len(results), (2 + len(eb.MODELS)) * len(et.VARIANTS) * len(et.SLICES))
        self.assertTrue((results[results.Slice == 'all'].n == kept).all())
        primary = pd.read_csv(self.output / 'results_primary.csv')
        self.assertEqual(sorted(set(primary.Detector + ':' + primary.Model)), ['EPhishGen:MLP', 'IAP:MLP'])
        self.assertTrue({'all', 'en', 'non_en'} <= set(primary.Slice))
        for column in ('FPR', 'FPR_ci_low', 'FPR_ci_high', 'recall', 'recall_ci_low', 'recall_ci_high'):
            self.assertIn(column, primary.columns)
        # E-PhishGen: điểm giống hệt giữa hai biến thể header
        scores = pd.read_csv(self.output / 'scores.csv.gz')
        bare = scores[(scores.placeholder == 'strip') & (scores.header == 'bare')]['EPhishGen:MLP'].to_numpy()
        envelope = scores[(scores.placeholder == 'strip') & (scores.header == 'envelope')]['EPhishGen:MLP'].to_numpy()
        np.testing.assert_array_equal(bare, envelope)
        self.assertEqual(manifest['config']['python_hash_seed'], '0')

    def test_external_scores_match_their_variant(self):
        from evaluate import positive_scores
        self.assertEqual(self.code, 0, self.log)
        row = 2  # phishing có <<link>> và [Insert URL]; dòng đầu của cặp trùng nội bộ nên được giữ
        manifest = json.loads((self.world['iap_run'] / 'dumped_models' / 'classification' /
                               'run_manifest.json').read_text(encoding='utf-8'))
        vectorizer = et.IapVectorizer(self.world['iap_run'], manifest)
        model = et.load_iap_model(self.world['iap_run'], manifest['models']['MLP'])
        emails = et.read_emails(self.output / 'emails.zip', [row])
        scores = pd.read_csv(self.output / 'scores.csv.gz', float_precision='round_trip')
        mine = scores[scores.row == row].set_index(['placeholder', 'header'])
        for placeholder, header in et.VARIANTS:
            X = vectorizer.transform(et._iap_features([emails[(row, placeholder, header)]]))
            # X là float32: chấm cả lô hay từng dòng lệch cỡ epsilon float32, nên so trong 1e-6.
            self.assertAlmostEqual(mine.loc[(placeholder, header), 'IAP:MLP'], positive_scores(model, X)[0], delta=1e-6)
        self.assertNotEqual(mine.loc[('strip', 'bare'), 'EPhishGen:LR'], mine.loc[('link_url', 'bare'), 'EPhishGen:LR'])

    def test_thresholds_equal_inputs_bit_for_bit(self):
        self.assertEqual(self.code, 0, self.log)
        results = pd.read_csv(self.output / 'results.csv', float_precision='round_trip')
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        for detector, expected in (('IAP', self.world['iap_thresholds']), ('EPhishGen', self.world['eph_thresholds'])):
            for model, value in expected.items():
                for read in (results[(results.Detector == detector) & (results.Model == model)].threshold.unique()):
                    self.assertEqual(struct.pack('>d', read), struct.pack('>d', value))
                self.assertEqual(struct.pack('>d', manifest['thresholds'][detector][model]), struct.pack('>d', value))

    def test_resume_skips_finished_stages(self):
        self.assertEqual(self.code, 0, self.log)
        before = {s: json.loads(et.stage_path(self.output, s).read_text(encoding='utf-8'))['finished']
                  for s in ('prepare', 'checks', 'ephishgen', 'iap')}
        boom = mock.Mock(side_effect=AssertionError('finished stage re-ran'))
        with mock.patch.multiple(et, run_prepare=boom, run_checks=boom, run_ephishgen=boom, run_iap=boom):
            code, log = quiet(et.main, self.args(self.world, self.output))
        self.assertEqual(code, 0, log)
        after = {s: json.loads(et.stage_path(self.output, s).read_text(encoding='utf-8'))['finished'] for s in before}
        self.assertEqual(before, after)

    def test_partial_resume_runs_only_missing_stages(self):
        self.assertEqual(self.code, 0, self.log)
        output = self.tmp / 'runs' / 'partial' / 'ephishllm'
        shutil.copytree(self.output, output)
        et.stage_path(output, 'iap').unlink()
        (output / 'scores_iap.npz').unlink()
        boom = mock.Mock(side_effect=AssertionError('finished stage re-ran'))
        with mock.patch.multiple(et, run_prepare=boom, run_checks=boom, run_ephishgen=boom):
            code, log = quiet(et.main, self.args(self.world, output))
        self.assertEqual(code, 0, log)
        self.assertEqual(iap.file_sha256(output / 'results.csv'), iap.file_sha256(self.output / 'results.csv'))

    def test_foreign_config_is_refused(self):
        self.assertEqual(self.code, 0, self.log)
        with mock.patch.object(et, 'DEFINITION_VERSION', et.DEFINITION_VERSION + 1):
            code, log = quiet(et.main, self.args(self.world, self.output))
        self.assertEqual(code, 2)
        self.assertIn('different configuration', log)

    def test_data_hash_drift_scores_nothing(self):
        world = self.copy_world('drift')
        world['data'].write_bytes(world['data'].read_bytes().replace(b'"type": 0', b'"type": 1', 1))
        output = self.tmp / 'runs' / 'drift' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2)
        self.assertIn(dl.FILE_NAME, log)
        self.assertFalse(output.exists())

    def test_iap_reproduction_mismatch_refuses_before_scoring(self):
        world = self.copy_world('iap_mismatch')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'MLP', 'TP'] += 1
        frame.to_csv(path, index=False)
        output = self.tmp / 'runs' / 'iap_mismatch' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2, log)
        mismatch = pd.read_csv(output / et.MISMATCH_FILE)
        self.assertEqual(mismatch.check.tolist(), ['iap_confusion'])
        self.assertFalse((output / 'scores_iap.npz').exists())
        self.assertFalse((output / 'scores_ephishgen.npz').exists())
        self.assertEqual(json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['status'], 'refused')

    def tamper_iap(self, name, mutate):
        """Bản sao world có data_X_test bị sửa bởi mutate(X, models) -> chỉ số dòng; evaluation_results.csv và hash
        trong run_manifest được tính lại để chỉ phép kiểm 200 email có thể lệch."""
        from evaluate import classification_metrics, positive_scores
        world = self.copy_world(name)
        run = world['iap_run']
        model_dir = run / 'dumped_models' / 'classification'
        manifest_path = model_dir / 'run_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        models = {n: pickle.loads((model_dir / c['file']).read_bytes()) for n, c in manifest['models'].items()}
        X = np.load(run / 'data_X_test.npy')
        row = mutate(X, models, manifest)
        np.save(run / 'data_X_test.npy', X, allow_pickle=False)
        y = np.load(run / 'data_y_test.npy')
        pd.DataFrame([{'Model': n, **classification_metrics(y, positive_scores(m, X), manifest['models'][n]['threshold']),
                       'Threshold': manifest['models'][n]['threshold']} for n, m in models.items()]).to_csv(
            run / 'evaluation_results.csv', index=False)
        manifest['artifacts']['data_X_test.npy'] = iap.file_sha256(run / 'data_X_test.npy')
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        return world, row

    @staticmethod
    def far_from_threshold(X, model, threshold):
        from evaluate import positive_scores
        return int(np.argmax(np.abs(positive_scores(model, X) - threshold)))

    def test_doc2vec_difference_with_same_mlp_labels_passes(self):
        def mutate(X, models, manifest):
            row = self.far_from_threshold(X, models['MLP'], manifest['models']['MLP']['threshold'])
            X[row, 0] += 1e-3
            return row
        world, row = self.tamper_iap('doc2vec_differs', mutate)
        output = self.tmp / 'runs' / 'doc2vec_differs' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 0, log)
        features = pd.read_csv(output / 'reproduction_iap_features.csv').set_index('test_index')
        self.assertAlmostEqual(features.loc[row, 'doc2vec_max_abs_diff'], 1e-3, places=6)
        self.assertEqual(features.loc[row, 'engineered_max_abs_diff'], 0.0)
        self.assertTrue(features.loc[row, 'passed'])
        self.assertTrue(features.primary_label_match.all())
        self.assertGreater(features.loc[row, 'score_abs_diff:MLP'], 0.0)
        self.assertIn('label_flip:Logistic Regression', features.columns)
        self.assertNotIn('label_flip:MLP', features.columns)
        stage = json.loads(et.stage_path(output, 'checks').read_text(encoding='utf-8'))
        self.assertEqual(stage['primary_label_flips'], 0)
        self.assertGreater(stage['doc2vec_max_abs_diff'], 0.0)

    def test_mlp_label_flip_is_refused(self):
        from evaluate import positive_scores

        def mutate(X, models, manifest):
            threshold, dim = manifest['models']['MLP']['threshold'], manifest['settings']['doc2vec_dim']
            original = positive_scores(models['MLP'], X) >= threshold
            for row in range(len(X)):
                for scale in (-1e3, 1e3, -1e2, 1e2, -10.0, 10.0):
                    candidate = X[row].copy()
                    candidate[:dim] = scale
                    if (positive_scores(models['MLP'], candidate[None, :])[0] >= threshold) != original[row]:
                        X[row] = candidate
                        return row
            self.fail('no Doc2Vec change flips the synthetic MLP label')
        world, row = self.tamper_iap('mlp_flip', mutate)
        output = self.tmp / 'runs' / 'mlp_flip' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2, log)
        mismatch = pd.read_csv(output / et.MISMATCH_FILE)
        self.assertEqual(mismatch.check.tolist(), ['iap_features'])
        self.assertEqual(mismatch.test_index.tolist(), [row])
        self.assertFalse(mismatch.primary_label_match.iat[0])
        self.assertEqual(mismatch.engineered_max_abs_diff.iat[0], 0.0)
        self.assertFalse((output / 'scores_iap.npz').exists())
        self.assertFalse((output / 'scores_ephishgen.npz').exists())

    def test_engineered_difference_is_refused(self):
        def mutate(X, models, manifest):
            row = self.far_from_threshold(X, models['MLP'], manifest['models']['MLP']['threshold'])
            X[row, manifest['settings']['doc2vec_dim'] + 5] += 1e-3
            return row
        world, row = self.tamper_iap('engineered_differs', mutate)
        output = self.tmp / 'runs' / 'engineered_differs' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2, log)
        mismatch = pd.read_csv(output / et.MISMATCH_FILE)
        features = mismatch[mismatch.check == 'iap_features']
        self.assertEqual(features.test_index.tolist(), [row])
        self.assertAlmostEqual(features.engineered_max_abs_diff.iat[0], 1e-3, places=6)
        self.assertFalse((output / 'scores_iap.npz').exists())

    def test_ephishgen_reproduction_mismatch_refuses_before_scoring(self):
        world = self.copy_world('eph_mismatch')
        path = world['tfidf_run'] / 'test_scores.csv.gz'
        frame = pd.read_csv(path, float_precision='round_trip')
        frame.loc[5, 'MLP'] += 1e-4
        frame.to_csv(path, index=False, compression='gzip')
        manifest_path = world['tfidf_run'] / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['outputs_sha256']['test_scores.csv.gz'] = iap.file_sha256(path)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        output = self.tmp / 'runs' / 'eph_mismatch' / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2, log)
        mismatch = pd.read_csv(output / et.MISMATCH_FILE)
        self.assertEqual(mismatch.Model.tolist(), ['MLP'])
        summary = pd.read_csv(output / 'reproduction_ephishgen.csv').set_index('Model')
        self.assertFalse(summary.loc['MLP', 'passed'])
        self.assertTrue(summary.loc['LR', 'passed'])
        self.assertFalse((output / 'scores_ephishgen.npz').exists())
        self.assertFalse((output / 'scores_iap.npz').exists())

    def assert_refused(self, world, name, before_claim=False):
        output = self.tmp / 'runs' / name / 'ephishllm'
        code, log = quiet(et.main, self.args(world, output))
        self.assertEqual(code, 2, log)
        if before_claim:  # từ chối trước khi nhận thư mục: không ghi gì
            self.assertFalse(output.exists())
        else:
            self.assertEqual(json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['status'], 'refused')
            self.assertEqual(list(output.glob('scores_*.npz')), [])
        return log

    def test_edited_iap_artifact_is_refused(self):
        world = self.copy_world('artifact_edited')
        path = world['iap_run'] / 'dumped_models' / 'classification' / 'Logistic Regression.pkl'
        path.write_bytes(path.read_bytes() + b'\0')
        self.assertIn('changed since training', self.assert_refused(world, 'artifact_edited'))

    def test_failed_linearsvc_check_is_refused(self):
        world = self.copy_world('linearsvc_failed')
        path = world['tfidf_run'] / 'manifest.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        manifest['linearsvc_check']['passed'] = False
        path.write_text(json.dumps(manifest), encoding='utf-8')
        self.assertIn('LinearSVC', self.assert_refused(world, 'linearsvc_failed'))

    @staticmethod
    def edit_jsonl_gz(path, change):
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
        rows[0] = change(rows[0])
        write_jsonl_gz(path, rows)

    def test_edited_1b_fields_are_refused(self):
        world = self.copy_world('fields_edited')
        self.edit_jsonl_gz(world['tfidf_run'] / 'fields_train.jsonl.gz', lambda r: {**r, 'subject': r['subject'] + 'x'})
        self.assertIn('fields_train', self.assert_refused(world, 'fields_edited'))

    def test_edited_export_text_is_refused(self):
        world = self.copy_world('text_edited')
        self.edit_jsonl_gz(world['export'] / 'text_validation.jsonl.gz', lambda text: text + ' extra')
        self.assertIn('text_validation', self.assert_refused(world, 'text_edited', before_claim=True))

    def test_finished_stage_output_edited_is_refused_on_resume(self):
        self.assertEqual(self.code, 0, self.log)
        output = self.tmp / 'runs' / 'stage_edited' / 'ephishllm'
        shutil.copytree(self.output, output)
        with open(output / 'rows.csv', 'a', encoding='utf-8') as handle:
            handle.write('\n')
        code, log = quiet(et.main, self.args(self.world, output))
        self.assertEqual(code, 2, log)
        self.assertIn('changed after stage', log)

    def test_header_variants_must_give_identical_ephishgen_fields(self):
        emails = {(0, p, h): et.build_eml('Same subject', 'Same body\n' if h == 'bare' else 'Other body\n', h)
                  for p in et.PLACEHOLDERS for h in et.HEADERS}
        with self.assertRaises(et.ConfigMismatch):
            et.external_fields(emails, [0], 1)


if __name__ == '__main__':
    unittest.main()
