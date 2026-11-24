"""Test offline cho ephishgen_iap.py (baseline TF-IDF của E-PhishGen trên split IAP): đọc lại từng dạng Location,
từ chối khi khoá dedup khác, giữ subject rỗng, công tắc LinearSVC đạt/không đạt, ngưỡng chỉ từ validation, dòng
theo nguồn, bỏ qua so sánh IAP khi RecordId khác, chạy tiếp và từ chối khi cấu hình khác. Dữ liệu tổng hợp, không
cần mạng; test cần nltk được bỏ qua khi thiếu nltk."""
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ephishgen_baseline as eb  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
import load_data  # noqa: E402
from dataset_audit import record_id  # noqa: E402
from evaluate import select_threshold  # noqa: E402
from pipeline_cache import _process  # noqa: E402

try:  # nltk là phụ thuộc tạm thời, không có trong requirements.txt
    import nltk.stem  # noqa: F401
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
needs_nltk = unittest.skipUnless(HAS_NLTK, eb.NLTK_MESSAGE)

PHISH_WORDS = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT_WORDS = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED_WORDS = 'please thanks regarding today tomorrow week office email attached hello'.split()
META_COLUMNS = ['RecordId', 'Source', 'Location', 'LabelKind', 'LabelBasis', 'OriginalLabel', 'Class', '_dedup_key',
                '_group']


def dedup_key(raw):
    """Khoá dedup đúng như stage identity của pipeline (pipeline_cache._process)."""
    result = _process((raw, 'identity', False))
    assert '_error' not in result, result
    return result['_dedup_key']


def email_bytes(subject, body, html=False, envelope=False):
    head = b'From sender@example.com Mon Jan  1 00:00:00 2007\n' if envelope else b''
    lines = ['From: a@example.com', 'To: b@example.com']
    if subject is not None:
        lines.append(f'Subject: {subject}')
    lines.append('Content-Type: text/html; charset=utf-8' if html else 'Content-Type: text/plain; charset=utf-8')
    return head + ('\n'.join(lines) + '\n\n' + body + '\n').encode('utf-8')


def metadata_rows(rows):
    """rows: [(email bytes, Location, Source, Class)] -> metadata như train.py ghi."""
    records = []
    for raw, location, source, label in rows:
        records.append({'RecordId': record_id(location), 'Source': source, 'Location': location,
                        'LabelKind': 'phishing' if label else 'legitimate', 'LabelBasis': 'test',
                        'OriginalLabel': 'source_assigned', 'Class': int(label),
                        # Như export thật: pipeline_cache.EmailStore lưu email dạng chuỗi thành utf-8 (surrogatepass).
                        '_dedup_key': dedup_key(raw.encode('utf-8', 'surrogatepass') if isinstance(raw, str) else raw),
                        '_group': 0})
    return pd.DataFrame(records, columns=META_COLUMNS)


def build_location_corpus(root):
    """Một corpus nhỏ có đủ các dạng Location; trả về metadata dựng từ chính loader của load_data."""
    root = Path(root)
    (root / 'phishing').mkdir(parents=True)
    mbox = b''.join(email_bytes(f'Mbox message {i}', f'Body of message {i}', envelope=True) for i in range(3))
    (root / 'phishing' / 'phishing0.mbox').write_bytes(mbox)
    pd.DataFrame({'subject': ['CSV first', ''], 'body': ['Body of csv row one', '<p>Html <b>csv</b> body</p>'],
                  'label': [1, 0]}).to_csv(root / 'phishing' / 'Extra.csv', index=False)
    # Cột email thô (load_data trả về str, không phải bytes) có tiếng Việt: kiểm phép đổi str -> bytes utf-8.
    pd.DataFrame({'email text': ['From: a@example.com\nSubject: Xác minh tài khoản ngân hàng\n\n'
                                 'Vui lòng đăng nhập để xác minh tài khoản của bạn.\n'],
                  'label': [1]}).to_csv(root / 'phishing' / 'Raw.csv', index=False, encoding='utf-8')
    maildir = root / 'enron' / 'maildir' / 'user' / 'inbox'
    maildir.mkdir(parents=True)
    # Tên có dấu chấm cuối (như Enron): chỉ ghi được qua đường dẫn \\?\ trên Windows.
    with open(load_data._win_long_path(maildir / '1.'), 'wb') as handle:
        handle.write(email_bytes(None, 'Enron body without a subject'))
    (maildir / '2').write_bytes(email_bytes('Enron mbox file', 'Enron body two', envelope=True))
    trec = root / 'trec07p' / 'data'
    trec.mkdir(parents=True)
    (trec / 'inmail.1').write_bytes(email_bytes('Trec envelope', 'From the trec body', envelope=True))
    (root / 'trec07p' / 'full').mkdir()
    (root / 'trec07p' / 'full' / 'index').write_text('spam ../data/inmail.1\n', encoding='ascii')
    (root / 'EPVME_extracted' / 'EPVME_1').mkdir(parents=True)
    (root / 'EPVME_extracted' / 'EPVME_1' / 'x.eml').write_bytes(
        email_bytes('Synthetic', '<html><body><a href="http://x.example">Click</a></body></html>', html=True,
                    envelope=True))
    malspam = root / 'malspam' / '2020'
    malspam.mkdir(parents=True)
    with zipfile.ZipFile(malspam / '2020-01-02-test-malspam.zip', 'w') as archive:
        archive.writestr('a.eml', email_bytes('Malspam one', 'Open the attachment'))
        archive.writestr('b.eml', email_bytes('', ''))  # subject và body rỗng
        archive.writestr('notes.txt', b'not an email')
    rows = []
    for directory, kwargs in ((root / 'phishing', {'source_kind': 'phishing'}),
                              (root / 'enron', {'default_label': 0}),
                              (trec, {'source_kind': 'trec07p', 'single_message': True}),
                              (root / 'EPVME_extracted', {'source_kind': 'epvme', 'single_message': True})):
        for row in load_data._iter_rows(directory, **kwargs):
            rows.append((row[0], row[3], row[2], 1 if row[1] is None else row[1]))
    for row in load_data._iter_malspam_rows(root / 'malspam'):
        rows.append((row[0], row[3], row[2], row[1]))
    return metadata_rows(rows), rows


def synthetic_email(i, label, rng):
    words = PHISH_WORDS if label else LEGIT_WORDS
    subject = ' '.join(rng.choice(words, 3)) + f' {i}'
    body = ' '.join(list(rng.choice(words, 8)) + list(rng.choice(SHARED_WORDS, 4))) + f' ref{i}'
    if label and i % 3 == 0:
        body += ' CLICK NOW! http://x.example/a'
    return email_bytes(subject if i % 7 else '', body)


def build_export(root, sizes=(60, 30, 30), seed=0):
    """Export giả theo dạng train.py --features-only: mỗi email một file trong corpus/<nguồn>/, metadata 3 split và
    features_manifest.json có hash các file metadata."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    export = root / 'export'
    export.mkdir(parents=True)
    counter = 0
    files = {}
    metas = {}
    for split, size in zip(iap.SPLITS, sizes):
        rows = []
        for j in range(size):
            label = int(j % 3 == 0)
            source = 'srcP' if label else ('srcA' if j % 2 else 'srcB')
            folder = root / 'corpus' / source
            folder.mkdir(parents=True, exist_ok=True)
            raw = synthetic_email(counter, label, rng)
            path = folder / f'{counter}.eml'
            path.write_bytes(raw)
            rows.append((raw, f'{path}:message:0', source, label))
            counter += 1
        meta = metadata_rows(rows)
        meta.to_csv(export / f'{split}_metadata.csv', index=False)
        files[f'{split}_metadata.csv'] = iap.file_sha256(export / f'{split}_metadata.csv')
        metas[split] = meta
    (export / 'features_manifest.json').write_text(json.dumps({'kind': 'baseline_features', 'files': files}),
                                                   encoding='utf-8')
    return export, metas


def build_replication(root, f1_values, datasets=('DataA', 'DataB'), seeds=(7,)):
    """CSV của tác giả (tổng hợp, dễ tách) và một run 1a giả: run_config.json, manifest.json, results_raw.csv với
    F1 của SVM trên đường chéo bằng f1_values[dataset]."""
    root = Path(root)
    data = root / 'authors'
    replication = root / 'replication'
    data.mkdir(parents=True)
    replication.mkdir(parents=True)
    rng = np.random.default_rng(1)
    records = []
    for d, name in enumerate(datasets):
        rows = []
        for i in range(120):
            label = int(i < 60)
            words = PHISH_WORDS if label else LEGIT_WORDS
            rows.append({'subject': ' '.join(rng.choice(words, 3)) + f' {d}x{i}',
                         'text': ' '.join(list(rng.choice(words, 8)) + list(rng.choice(SHARED_WORDS, 3))) + f' r{i}',
                         'label': label})
        pd.DataFrame(rows).to_csv(data / f'{name}.csv', index=False)
        records.append({'name': name, 'file': f'{name}.csv', 'sha256': iap.file_sha256(data / f'{name}.csv')})
    raw = pd.DataFrame([{'trained_on': n, 'tested_on': n, 'model': 'SVM', 'seed': s, 'f1': f1_values[n]}
                        for n in datasets for s in seeds])
    raw.to_csv(replication / 'results_raw.csv', index=False)
    (replication / 'run_config.json').write_text(json.dumps({'kind': 'ephishgen_replication', 'seeds': list(seeds),
                                                             'datasets': records}), encoding='utf-8')
    (replication / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'outputs_sha256': {'results_raw.csv': iap.file_sha256(replication / 'results_raw.csv')}}),
        encoding='utf-8')
    return data, replication


def build_iap_run(root, test_meta, record_ids=None):
    """Run IAP giả cho phần so sánh: test_metadata.csv (hash trong run manifest), evaluation_results.csv và
    evaluation_by_source.csv của MLP."""
    run = Path(root) / 'iap_run'
    (run / 'dumped_models' / 'classification').mkdir(parents=True)
    meta = test_meta.copy()
    if record_ids is not None:
        meta['RecordId'] = record_ids
    meta.to_csv(run / 'test_metadata.csv', index=False)
    (run / 'dumped_models' / 'classification' / 'run_manifest.json').write_text(json.dumps({
        'selected_model': 'MLP', 'artifacts': {'test_metadata.csv': iap.file_sha256(run / 'test_metadata.csv')}}),
        encoding='utf-8')
    n = len(test_meta)
    positives = int(test_meta.Class.sum())
    pd.DataFrame([{'Model': 'MLP', 'Precision': 0.9, 'Recall': 0.95, 'F1-score': 0.92, 'FPR': 0.02, 'TN': n - positives,
                   'FP': 0, 'FN': 0, 'TP': positives, 'Threshold': 0.3},
                  {'Model': 'XGBoost', 'Precision': 0.5, 'Recall': 0.5, 'F1-score': 0.5, 'FPR': 0.5, 'TN': 0, 'FP': 0,
                   'FN': 0, 'TP': 0, 'Threshold': 0.5}]).to_csv(run / 'evaluation_results.csv', index=False)
    rows = [{'Model': 'MLP', 'Source': s, 'Count': int(c), 'Precision': 0.8, 'Recall': 0.9, 'F1-score': 0.85,
             'FPR': 0.01} for s, c in test_meta.Source.value_counts().items()]
    pd.DataFrame(rows).to_csv(run / 'evaluation_by_source.csv', index=False)
    return run


class LocationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        with redirect_stdout(StringIO()):
            self.meta, self.rows = build_location_corpus(self.tmp / 'Dataset')

    def reread(self, meta):
        with redirect_stdout(StringIO()):
            return iap.reread_split(meta.reset_index(drop=True), self.tmp / 'fields.jsonl.gz', 1)

    def read_fields(self):
        import gzip
        with gzip.open(self.tmp / 'fields.jsonl.gz', 'rt', encoding='utf-8') as handle:
            return [json.loads(line) for line in handle]

    def test_every_location_form_is_reread(self):
        locations = '\n'.join(self.meta.Location)
        self.assertIn('phishing0.mbox:message:2', locations)
        self.assertIn('Extra.csv:record:3', locations)
        self.assertRegex(locations, r'inbox.1\.:message:0')
        self.assertIn('inmail.1:message:0', locations)
        self.assertIn('2020-01-02-test-malspam.zip:message:1', locations)
        stats, failures = self.reread(self.meta)
        self.assertEqual(failures, [])
        self.assertEqual(stats['rows'], len(self.meta))
        fields = self.read_fields()
        self.assertEqual([f['RecordId'] for f in fields], list(self.meta.RecordId))
        by_location = dict(zip(self.meta.Location, fields))
        mbox = next(f for loc, f in by_location.items() if loc.endswith('phishing0.mbox:message:2'))
        self.assertEqual((mbox['subject'], mbox['text']), ('Mbox message 2', 'Body of message 2\n'))
        html = next(f for loc, f in by_location.items() if loc.endswith('Extra.csv:record:3'))
        self.assertEqual((html['subject'], html['text']), ('', 'Html csv body'))  # HTML được bỏ thẻ
        trec = next(f for loc, f in by_location.items() if loc.endswith('inmail.1:message:0'))
        self.assertEqual(trec['subject'], 'Trec envelope')  # thư mục một-email: không tách mbox
        enron = next(f for loc, f in by_location.items() if loc.endswith('2:message:0') and 'inbox' in loc)
        self.assertEqual(enron['subject'], 'Enron mbox file')  # file "From " ngoài thư mục một-email: tách mbox
        raw_csv = next(f for loc, f in by_location.items() if loc.endswith('Raw.csv:record:2'))
        self.assertIn('minh', raw_csv['subject'])  # header 8-bit: compat32 thay byte lạ, như pipeline
        self.assertIn('Vui lòng đăng nhập', raw_csv['text'])

    def test_string_csv_email_is_hashed_as_utf8_bytes(self):
        raw = next(r[0] for r in self.rows if r[1].endswith('Raw.csv:record:2'))
        self.assertIsInstance(raw, str)  # cột email thô: loader trả về chuỗi
        # Khoá của chuỗi khác khoá của bytes utf-8, nên bỏ phép đổi trong extract_fields sẽ làm test này sai.
        self.assertNotEqual(dedup_key(raw), dedup_key(raw.encode('utf-8', 'surrogatepass')))
        self.assertEqual(iap.extract_fields(raw)[2], dedup_key(raw.encode('utf-8', 'surrogatepass')))

    def test_two_workers_match_one_worker(self):
        meta = self.meta.copy()
        meta.loc[2, '_dedup_key'] = '0' * 64
        results = []
        for workers in (1, 2):
            path = self.tmp / f'fields_{workers}.jsonl.gz'
            with redirect_stdout(StringIO()):
                meta_one = meta.drop(index=2).reset_index(drop=True)
                iap.reread_split(meta_one, path, workers)
                stats, failures = iap.reread_split(meta, self.tmp / f'bad_{workers}.jsonl.gz', workers)
            results.append((path.read_bytes() if path.exists() else None, stats, failures))
        self.assertIsNotNone(results[0][0])
        import gzip
        self.assertEqual(gzip.decompress(results[1][0]), gzip.decompress(results[0][0]))
        self.assertEqual(results[1][1:], results[0][1:])
        self.assertEqual([f['reason'] for f in results[1][2]], ['dedup key mismatch'])

    def test_empty_subject_and_body_kept(self):
        stats, failures = self.reread(self.meta)
        self.assertEqual(failures, [])
        fields = self.read_fields()
        self.assertEqual(len(fields), len(self.meta))  # không lọc dòng như notebook
        empty = [f for f in fields if not f['subject'] and not f['text'].strip()]
        self.assertEqual(len(empty), 1)  # b.eml của malspam
        self.assertEqual(stats['empty_both'], 1)
        self.assertEqual(stats['empty_subject'], sum(1 for f in fields if not f['subject'].strip()))
        self.assertGreaterEqual(stats['empty_subject'], 3)  # Enron không Subject, CSV rỗng, malspam rỗng

    def test_long_path_prefix_ignored(self):
        meta = self.meta.copy()
        meta['Location'] = [iap.strip_long_prefix(loc) for loc in meta.Location]
        self.assertEqual(self.reread(meta)[1], [])
        if os.name == 'nt':
            meta['Location'] = [load_data._win_long_path(iap.parse_location(loc)[0]) + loc[len(
                iap.parse_location(loc)[0]):] for loc in meta.Location]
            self.assertEqual(self.reread(meta)[1], [])

    def test_dedup_key_mismatch_and_missing_file_refused(self):
        meta = self.meta.copy()
        meta.loc[1, '_dedup_key'] = '0' * 64
        missing = meta.iloc[[0]].copy()
        missing['Location'] = str(self.tmp / 'Dataset' / 'gone.eml') + ':message:0'
        missing['RecordId'] = 'missing-record'
        beyond = meta[meta.Location.str.contains('phishing0.mbox')].iloc[[0]].copy()
        beyond['Location'] = beyond.Location.str.replace(r':message:\d+$', ':message:9', regex=True)
        beyond['RecordId'] = 'beyond-record'
        meta = pd.concat([meta, missing, beyond], ignore_index=True)
        stats, failures = self.reread(meta)
        reasons = {f['RecordId']: f['reason'] for f in failures}
        self.assertEqual(reasons[meta.RecordId[1]], 'dedup key mismatch')
        self.assertTrue(reasons['missing-record'].startswith('cannot read file'))
        self.assertEqual(reasons['beyond-record'], 'record/message number not found in file')
        self.assertEqual(len(failures), 3)
        self.assertFalse((self.tmp / 'fields.jsonl.gz').exists())
        output = self.tmp / 'out'
        output.mkdir()
        metas = {split: meta for split in iap.SPLITS}
        with redirect_stdout(StringIO()), self.assertRaises(iap.RereadFailed) as caught:
            iap.run_reread(output, metas, 1)
        self.assertIn('missing-record', str(caught.exception))
        report = pd.read_csv(output / 'reread_failures.csv')
        self.assertEqual(len(report), 9)
        self.assertEqual(set(report.Split), set(iap.SPLITS))
        self.assertFalse(any((output / f'fields_{s}.json').exists() for s in iap.SPLITS))


class GuardTest(unittest.TestCase):
    """Các chốt từ chối, gọi trực tiếp (không cần nltk)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_check_export_refuses_edited_or_unrecorded_metadata(self):
        export, _ = build_export(self.tmp, sizes=(6, 3, 3))
        self.assertEqual(set(iap.check_export(export)), {f'{s}_metadata.csv' for s in iap.SPLITS})
        manifest_path = export / 'features_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        del manifest['files']['test_metadata.csv']
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(iap.ConfigMismatch):
            iap.check_export(export)
        with open(export / 'train_metadata.csv', 'a', encoding='utf-8') as handle:
            handle.write('\n')
        with self.assertRaisesRegex(iap.ConfigMismatch, 'train_metadata.csv'):
            iap.check_export(export)

    def test_claim_output_refuses_nested_or_foreign_folder(self):
        run = self.tmp / 'run'
        run.mkdir()
        (run / 'manifest.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(iap.ConfigMismatch, 'inside another run folder'):
            iap.claim_output(run / 'nested', {'kind': 'x'})
        foreign = self.tmp / 'foreign'
        foreign.mkdir()
        (foreign / 'something.txt').write_text('x', encoding='utf-8')
        with self.assertRaisesRegex(iap.ConfigMismatch, 'not empty'):
            iap.claim_output(foreign, {'kind': 'x'})
        self.assertEqual(iap.claim_output(self.tmp / 'new', {'kind': 'x'}), 'new')
        self.assertEqual(iap.claim_output(self.tmp / 'new', {'kind': 'x'}), 'resume')

    def test_load_stage1_refuses_edited_check(self):
        pd.DataFrame({'dataset': ['A'], 'abs_delta': [0.0]}).to_csv(self.tmp / 'linearsvc_check.csv', index=False)
        iap.save_json(self.tmp / 'linearsvc_check.json',
                      {'passed': True, 'linearsvc_check_sha256': iap.file_sha256(self.tmp / 'linearsvc_check.csv')})
        self.assertTrue(iap.load_stage1(self.tmp)['passed'])
        with open(self.tmp / 'linearsvc_check.csv', 'a', encoding='utf-8') as handle:
            handle.write('B,0.5\n')
        with self.assertRaisesRegex(iap.ConfigMismatch, 'changed after'):
            iap.load_stage1(self.tmp)

    def test_compare_to_iap_skips_on_wrong_manifest_hash(self):
        test_meta = pd.DataFrame({'RecordId': ['a', 'b'], 'Source': ['s', 's'], 'Class': [0, 1]})
        run = build_iap_run(self.tmp, test_meta)
        manifest_path = run / 'dumped_models' / 'classification' / 'run_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['artifacts']['test_metadata.csv'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        frame, info = iap.compare_to_iap(run, iap.check_iap_run(run), test_meta, pd.DataFrame(), pd.DataFrame())
        self.assertIsNone(frame)
        self.assertIn('differs from the hash in its run manifest', info['reason'])


class DecisionTest(unittest.TestCase):
    def rows(self, deltas):
        return [{'dataset': d, 'seed': s, 'delta': v, 'abs_delta': abs(v)} for d, values in deltas.items()
                for s, v in enumerate(values)]

    def test_pass_and_fail(self):
        self.assertTrue(iap.linearsvc_decision(self.rows({'A': [0.001, -0.002], 'B': [0.004, 0.0]}))['passed'])
        self.assertEqual(iap.linearsvc_decision(self.rows({'A': [0.001]}))['svm_used'], 'LinearSVC')
        failed = iap.linearsvc_decision(self.rows({'A': [0.03, 0.0], 'B': [0.0, 0.0]}))
        self.assertFalse(failed['passed'])  # cả hai điều kiện đều vượt
        self.assertEqual(failed['svm_used'], 'SVC(kernel="linear")')
        self.assertAlmostEqual(failed['dataset_mean_abs_delta_f1']['A'], 0.015)
        # Trung bình chung đạt nhưng một dataset vượt 0,01.
        decision = iap.linearsvc_decision(self.rows({'A': [0.012, 0.012], 'B': [0.0] * 2, 'C': [0.0] * 2,
                                                     'D': [0.0] * 2, 'E': [0.0] * 2}))
        self.assertLessEqual(decision['mean_abs_delta_f1'], iap.LINEARSVC_MEAN_TOLERANCE)
        self.assertFalse(decision['passed'])
        # Mỗi dataset đạt nhưng trung bình chung vượt 0,005.
        self.assertFalse(iap.linearsvc_decision(self.rows({'A': [0.009, 0.009], 'B': [0.008, 0.008]}))['passed'])


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        rng = np.random.default_rng(3)
        self.labels = {'validation': np.array([0, 1] * 50), 'test': np.array([0, 0, 1] * 20)}
        sources = np.array(['srcA', 'srcB', 'srcP'] * 20)
        self.metas = {'test': pd.DataFrame({'RecordId': [f'r{i}' for i in range(60)], 'Source': sources,
                                            'Class': self.labels['test']})}
        (self.tmp / 'scores').mkdir()
        self.records = {}
        for name in eb.MODELS:
            val = np.clip(self.labels['validation'] * 0.5 + rng.random(100) * 0.6, 0, 1)
            test = rng.random(60)
            self.write(name, val, test)

    def write(self, name, val, test):
        np.savez(iap.score_path(self.tmp, name), validation_scores=val, test_scores=test,
                 validation_predict=(val >= 0.5).astype(np.int8), test_predict=(test >= 0.5).astype(np.int8))
        self.records[name] = {'estimator': f'{name}Estimator()', 'score': 'positive_class_probability',
                              'convergence_warnings': []}

    def evaluate(self):
        return iap.evaluate_scores(self.tmp, self.metas, self.labels, self.records, 0.9)

    def test_threshold_from_validation_only(self):
        validation, evaluation, by_source, scores = self.evaluate()
        for name in eb.MODELS:
            with np.load(iap.score_path(self.tmp, name)) as stored:
                expected = select_threshold(self.labels['validation'], stored['validation_scores'], 0.9)['threshold']
            self.assertEqual(float(evaluation.set_index('Model').loc[name, 'Threshold']), expected)
            self.assertEqual(float(validation.set_index('Model').loc[name, 'threshold']), expected)
        # Đổi điểm và nhãn test không đổi ngưỡng.
        with np.load(iap.score_path(self.tmp, 'LR')) as stored:
            val = stored['validation_scores']
        self.write('LR', val, 1 - np.linspace(0, 1, 60))
        self.labels['test'] = 1 - self.labels['test']
        self.metas['test']['Class'] = self.labels['test']
        _, changed, _, _ = self.evaluate()
        self.assertEqual(changed.Threshold.tolist(), evaluation.Threshold.tolist())
        self.assertEqual(list(scores.columns), ['RecordId', 'Source', 'Class', *eb.MODELS])

    def test_per_source_rows(self):
        _, evaluation, by_source, _ = self.evaluate()
        self.assertEqual(len(by_source), len(eb.MODELS) * 3)
        for name in eb.MODELS:
            part = by_source[by_source.Model == name]
            self.assertEqual(part.Count.sum(), 60)
            self.assertEqual(int(part.TP.sum()), int(evaluation.set_index('Model').loc[name, 'TP']))
            self.assertEqual(set(part.Source), {'srcA', 'srcB', 'srcP'})
        for column in ('Precision', 'Recall', 'F1-score', 'FPR', 'ROC-AUC', 'TN', 'FP', 'FN', 'TP'):
            self.assertIn(column, by_source.columns)
            self.assertIn(column, evaluation.columns)
        self.assertIn('Precision@predict', evaluation.columns)

    def test_iap_comparison_and_skip(self):
        _, evaluation, by_source, _ = self.evaluate()
        test_meta = self.metas['test']
        run = build_iap_run(self.tmp, test_meta)
        frame, info = iap.compare_to_iap(run, iap.check_iap_run(run), test_meta, evaluation, by_source)
        self.assertFalse(info['skipped'])
        self.assertEqual(info['iap_model'], 'MLP')
        self.assertEqual(len(frame), len(eb.MODELS) * 4)  # ALL + 3 nguồn
        overall = frame[(frame.Source == 'ALL') & (frame.Model == 'NB')].iloc[0]
        nb = evaluation.set_index('Model').loc['NB']
        self.assertAlmostEqual(overall['F1-score'], nb['F1-score'])
        self.assertAlmostEqual(overall['IAP_F1-score'], 0.92)
        self.assertAlmostEqual(overall['Delta_F1-score'], nb['F1-score'] - 0.92)
        self.assertTrue(info['counts_match'])
        shutil.rmtree(run)
        ids = list(test_meta.RecordId)
        ids[0] = 'other'
        run = build_iap_run(self.tmp, test_meta, record_ids=ids)
        frame, info = iap.compare_to_iap(run, iap.check_iap_run(run), test_meta, evaluation, by_source)
        self.assertIsNone(frame)
        self.assertTrue(info['skipped'])
        self.assertIn('RecordIds differ', info['reason'])


@needs_nltk
class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """F1 thật của LinearSVC trên CSV tổng hợp của tác giả: run 1a giả ghi đúng giá trị đó (ΔF1 = 0, đạt) hoặc
        lệch 0,05 (không đạt)."""
        tmp = Path(tempfile.mkdtemp())
        try:
            data, replication_dir = build_replication(tmp, {'DataA': 0.0, 'DataB': 0.0})
            replication = iap.check_replication(replication_dir, data)
            with redirect_stdout(StringIO()):
                iap.run_linearsvc_check(tmp, data, replication_dir, replication)
            rows = pd.read_csv(tmp / 'linearsvc_check.csv')
            cls.linear_f1 = dict(zip(rows.dataset, rows.linearsvc_f1))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.export, self.metas = build_export(self.tmp)
        self.iap_run = build_iap_run(self.tmp, self.metas['test'])
        self.output = self.tmp / 'out'

    def run_main(self, mode, *extra):
        folder = self.tmp / f'rep_{mode}'
        if not folder.exists():
            offset = 0.0 if mode == 'pass' else -0.05
            build_replication(folder, {name: f1 + offset for name, f1 in self.linear_f1.items()})
        data, replication = folder / 'authors', folder / 'replication'
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = iap.main(['--export', str(self.export), '--output', str(self.output), '--authors-data', str(data),
                             '--replication', str(replication), '--iap-run', str(self.iap_run), '--workers', '1',
                             *extra])
        return code, out.getvalue(), err.getvalue()

    def test_linearsvc_pass_end_to_end_and_resume(self):
        code, out, err = self.run_main('pass')
        self.assertEqual(code, 0, err + out)
        check = pd.read_csv(self.output / 'linearsvc_check.csv')
        self.assertEqual(len(check), 2)
        self.assertTrue((check.abs_delta == 0).all(), check)
        self.assertEqual(list(check.dataset), ['DataA', 'DataB'])
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'complete')
        self.assertTrue(manifest['linearsvc_check']['passed'])
        self.assertTrue(manifest['models']['SVM']['estimator'].startswith('LinearSVC('))
        self.assertEqual(manifest['models']['SVM']['score'], 'decision_function')
        self.assertEqual(manifest['models']['LR']['score'], 'positive_class_probability')
        self.assertEqual(manifest['test_rows'], 30)
        self.assertEqual({s: r['dedup_key_mismatches'] for s, r in manifest['reread'].items()},
                         {s: 0 for s in iap.SPLITS})
        evaluation = pd.read_csv(self.output / 'evaluation_results.csv')
        self.assertEqual(list(evaluation.Model), list(eb.MODELS))
        self.assertTrue(((evaluation.TN + evaluation.FP + evaluation.FN + evaluation.TP) == 30).all())
        scores = pd.read_csv(self.output / 'test_scores.csv.gz')
        self.assertEqual(list(scores.RecordId), list(self.metas['test'].RecordId))
        self.assertEqual(list(scores.columns), ['RecordId', 'Source', 'Class', *eb.MODELS])
        comparison = pd.read_csv(self.output / 'comparison_to_iap.csv')
        self.assertEqual(set(comparison.Source), {'ALL', 'srcA', 'srcB', 'srcP'})
        self.assertFalse(list(self.output.rglob('*.pkl')))  # không lưu model
        # Chạy lại: mọi bước đã xong được bỏ qua.
        with mock.patch.object(iap, 'run_linearsvc_check', side_effect=AssertionError('stage 1 rerun')), \
                mock.patch.object(iap, 'reread_split', side_effect=AssertionError('stage 2 rerun')), \
                mock.patch.object(iap, 'train_and_score', side_effect=AssertionError('stage 3 rerun')):
            code, out, err = self.run_main('pass')
        self.assertEqual(code, 0, err + out)
        self.assertEqual(pd.read_csv(self.output / 'evaluation_results.csv').to_csv(), evaluation.to_csv())

    def test_linearsvc_fail_uses_svc(self):
        code, out, err = self.run_main('fail')
        self.assertEqual(code, 0, err + out)
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(manifest['linearsvc_check']['passed'])
        self.assertEqual(manifest['linearsvc_check']['svm_used'], 'SVC(kernel="linear")')
        self.assertTrue(manifest['models']['SVM']['estimator'].startswith('SVC('))
        self.assertEqual(manifest['models']['SVM']['score'], 'decision_function')

    def test_partial_resume_and_mismatch_refused(self):
        # Dừng sau khi NB đã chấm xong: lần sau chỉ chạy các model còn thiếu.
        real_save = iap.save_json
        calls = []

        def interrupt(path, value):
            real_save(path, value)
            if Path(path).parent.name == 'scores':
                calls.append(Path(path).stem)
                raise KeyboardInterrupt
        with mock.patch.object(iap, 'save_json', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.run_main('pass')
        self.assertEqual(calls, ['NB'])
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertFalse((self.output / 'lock').exists())
        fitted = []
        real_fit = iap.eb.build_transformer

        def tracking(model):
            fitted.append(type(model).__name__)
            return real_fit(model)
        with mock.patch.object(iap.eb, 'build_transformer', side_effect=tracking), \
                mock.patch.object(iap, 'run_linearsvc_check', side_effect=AssertionError('stage 1 rerun')), \
                mock.patch.object(iap, 'reread_split', side_effect=AssertionError('stage 2 rerun')):
            code, out, err = self.run_main('pass')
        self.assertEqual(code, 0, err + out)
        self.assertEqual(fitted, ['LogisticRegression'])  # chỉ biến thể TF-IDF + số, không fit lại NB
        # Cấu hình khác (ví dụ code) -> từ chối.
        with mock.patch.object(iap, 'DEFINITION_VERSION', iap.DEFINITION_VERSION + 1):
            code, out, err = self.run_main('pass')
        self.assertEqual(code, 2)
        self.assertIn('different configuration', err)
        # Cache đã sửa sau khi đọc lại -> từ chối.
        path = self.output / 'fields_test.jsonl.gz'
        path.write_bytes(path.read_bytes() + b'\x00')
        code, out, err = self.run_main('pass')
        self.assertEqual(code, 2)
        self.assertIn('changed after it was re-read', err)

    def test_replication_or_data_hash_mismatch_refused(self):
        data, replication = build_replication(self.tmp / 'rep_x', {'DataA': 1.0, 'DataB': 1.0})
        with open(data / 'DataA.csv', 'a', encoding='utf-8') as handle:
            handle.write('extra,row,1\n')
        code, out, err = self.run_main_with(data, replication)
        self.assertEqual(code, 2)
        self.assertIn('differs from the CSV hash', err)
        data, replication = build_replication(self.tmp / 'rep_y', {'DataA': 1.0, 'DataB': 1.0})
        (replication / 'results_raw.csv').write_text('changed\n', encoding='utf-8')
        code, out, err = self.run_main_with(data, replication)
        self.assertEqual(code, 2)
        self.assertIn('does not match the hash', err)
        self.assertFalse(self.output.exists())

    def run_main_with(self, data, replication):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = iap.main(['--export', str(self.export), '--output', str(self.output), '--authors-data', str(data),
                             '--replication', str(replication), '--iap-run', str(self.iap_run), '--workers', '1'])
        return code, out.getvalue(), err.getvalue()

    def test_iap_run_with_other_test_ids_skips_comparison(self):
        shutil.rmtree(self.iap_run)
        ids = list(self.metas['test'].RecordId)
        ids[-1] = 'not-in-export'
        self.iap_run = build_iap_run(self.tmp, self.metas['test'], record_ids=ids)
        code, out, err = self.run_main('pass')
        self.assertEqual(code, 0, err + out)
        self.assertIn('IAP comparison skipped', out)
        self.assertFalse((self.output / 'comparison_to_iap.csv').exists())
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(manifest['comparison_to_iap']['skipped'])


if __name__ == '__main__':
    unittest.main()
