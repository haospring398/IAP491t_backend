"""Test offline cho augment_training.py: ba phép biến đổi trên email multipart/HTML dựng tay, cờ changed, phép gán
tất định, build-export trên một corpus tổng hợp (export được train.load_exported_features chấp nhận, validation/test
giữ nguyên byte) với mọi dòng từ chối của bảng I/O trong spec, và compare trên hai run IAP tổng hợp cùng các run
3a/3b tổng hợp có results.csv dựng bằng chính external_test/phishfuzzer_test."""
import base64
import email
import email.policy
import gzip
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

import augment_training as at  # noqa: E402
import external_test as et  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402
import preprocess  # noqa: E402

RESAMPLES = 40


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(raw):
    return email.message_from_bytes(raw, policy=email.policy.compat32)


MULTIPART = b"""From sender@example.net Mon Jan  1 00:00:00 2024
Received: from mx.example.net by mail.example.org
Return-Path: <bounce@example.net>
From: "Bank Support" <support@bank-example.com>
To: victim@example.org
Reply-To: other@freemail.example
Date: Mon, 01 Jan 2024 10:00:00 +0000
Message-ID: <abc@example.net>
X-Mailer: Test 1.0
Authentication-Results: mx.example.org; spf=fail
Subject: Verify your account at http://phish.example.com/login now
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="OUTER"

--OUTER
Content-Type: multipart/alternative; boundary="INNER"

--INNER
Content-Type: text/plain; charset="utf-8"
Content-Transfer-Encoding: quoted-printable

Please visit http://phish.example.com/login?id=3D42 or www.bad.example/x to verify.
Thanks =E2=80=94 team

--INNER
Content-Type: text/html; charset="utf-8"
Content-Transfer-Encoding: base64

""" + base64.encodebytes(b'<html><body><p>Click <a href="https://phish.example.com/a?b=c">here</a>'
                         b'<img src="http://img.example.com/x.png"></p></body></html>') + b"""
--INNER--

--OUTER
Content-Type: text/plain; name="notes.txt"
Content-Disposition: attachment; filename="notes.txt"
Content-Transfer-Encoding: base64

""" + base64.encodebytes(b'attachment keeps http://attachment.example.com/link') + b"""
--OUTER--
"""

PLAIN_NO_URL = b"""From: Alice <alice@example.org>
To: bob@example.org
Subject: Lunch
Date: Tue, 02 Jan 2024 12:00:00 +0000

See you at noon.
"""

BARE_NO_URL = b"""Subject: Lunch
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

See you at noon.
"""


def leaf_payloads(raw):
    msg = parse(raw)
    out = {}
    for part in msg.walk():
        if part.is_multipart():
            continue
        key = (part.get_content_type(), part.get_filename())
        out[key] = part.get_payload(decode=True)
    return out


class TransformTest(unittest.TestCase):
    def test_strip_headers_keeps_only_the_four_mime_headers(self):
        raw, changed = at.transform_email(MULTIPART, 'strip_headers')
        self.assertTrue(changed)
        msg = parse(raw)
        self.assertEqual([k.lower() for k in msg.keys()], ['subject', 'mime-version', 'content-type'])
        self.assertIsNone(msg.get_unixfrom())
        self.assertFalse(raw.startswith(b'From '))
        # Body parts (links included) are untouched.
        self.assertEqual(leaf_payloads(raw), leaf_payloads(MULTIPART))
        self.assertIn('http://phish.example.com/login', msg['Subject'])

    def test_strip_links_removes_urls_in_text_parts_only(self):
        raw, changed = at.transform_email(MULTIPART, 'strip_links')
        self.assertTrue(changed)
        msg = parse(raw)
        self.assertEqual(msg.keys(), parse(MULTIPART).keys())  # headers kept, Subject URL included
        self.assertTrue(raw.startswith(b'From sender@example.net'))  # mbox envelope kept
        payloads = leaf_payloads(raw)
        plain = payloads[('text/plain', None)].decode('utf-8')
        html = payloads[('text/html', None)].decode('utf-8')
        self.assertNotIn('phish.example.com', plain)
        self.assertNotIn('www.bad.example', plain)
        self.assertIn('Please visit', plain)
        self.assertIn('— team', plain)  # charset round trip through quoted-printable
        self.assertNotIn('phish.example.com', html)
        self.assertIn('href=""', html)
        self.assertIn('src=""', html)
        self.assertIn('Click', html)
        # The attachment keeps its bytes (and its link).
        self.assertEqual(payloads[('text/plain', 'notes.txt')], leaf_payloads(MULTIPART)[('text/plain', 'notes.txt')])
        self.assertEqual(preprocess.URL_REGEX.findall(plain + html), [])

    def test_both_combines_the_two_rules(self):
        raw, changed = at.transform_email(MULTIPART, 'both')
        self.assertTrue(changed)
        msg = parse(raw)
        self.assertEqual([k.lower() for k in msg.keys()], ['subject', 'mime-version', 'content-type'])
        payloads = leaf_payloads(raw)
        self.assertNotIn(b'phish.example.com', payloads[('text/plain', None)])
        self.assertNotIn(b'phish.example.com', payloads[('text/html', None)])

    def test_unchanged_mail_keeps_its_bytes(self):
        for kind in ('strip_links', 'none'):
            raw, changed = at.transform_email(PLAIN_NO_URL, kind)
            self.assertFalse(changed)
            self.assertIs(raw, PLAIN_NO_URL)
        for kind in at.TRANSFORMS:
            raw, changed = at.transform_email(BARE_NO_URL, kind)
            self.assertFalse(changed, kind)
            self.assertIs(raw, BARE_NO_URL)
        raw, changed = at.transform_email(PLAIN_NO_URL, 'strip_headers')
        self.assertTrue(changed)
        self.assertEqual(parse(raw).keys(), ['Subject'])

    def test_crlf_line_endings_and_str_input_are_preserved(self):
        crlf = PLAIN_NO_URL.replace(b'\n', b'\r\n').replace(b'noon.', b'noon http://x.example/y')
        raw, changed = at.transform_email(crlf, 'strip_links')
        self.assertTrue(changed)
        self.assertIn(b'\r\n', raw)
        self.assertNotIn(b'x.example', raw)
        raw, changed = at.transform_email(crlf.decode('ascii'), 'strip_links')
        self.assertTrue(changed and isinstance(raw, bytes))

    def test_transformed_mail_is_extracted_without_header_and_url_evidence(self):
        names = list(preprocess.BASELINE_FEATURE_NAMES)
        _, original, error = at.extract(MULTIPART)
        self.assertIsNone(error)
        _, stripped, error = at.extract(at.transform_email(MULTIPART, 'both')[0])
        self.assertIsNone(error)
        self.assertGreater(original[names.index('num_urls')], 0)
        self.assertEqual(stripped[names.index('num_urls')], 0)  # body URLs only; the Subject URL is not counted
        self.assertEqual(original[names.index('reply_to_differs_from_sender')], 1)
        self.assertEqual(stripped[names.index('reply_to_differs_from_sender')], 0)
        self.assertEqual(original[names.index('num_attachments')], stripped[names.index('num_attachments')])


def identity_key(raw):
    """Khoá dedup đúng như stage identity của pipeline_cache (cách export v6 tính)."""
    import pipeline_cache
    return pipeline_cache._process((raw, 'identity', False))['_dedup_key']


class DedupKeyTest(unittest.TestCase):
    def test_key_matches_the_identity_stage_for_header_only_mail(self):
        # Email không có body: compute_dedup_key(byte thô) khác stage identity (lỗi của lần chạy thật đầu tiên).
        raw = b'From: a@example.org\nTo: b@example.org\nSubject: header only\n\n'
        self.assertNotEqual(preprocess.compute_dedup_key(raw), identity_key(raw))
        for sample in (raw, MULTIPART, PLAIN_NO_URL):
            self.assertTrue(at.process_row((sample, identity_key(sample), (), False))['key_ok'])
        self.assertFalse(at.process_row((raw, '0' * 64, (), False))['key_ok'])


class AssignmentTest(unittest.TestCase):
    def test_assignment_is_deterministic_and_follows_the_probabilities(self):
        first, second = at.assign_transforms(60000), at.assign_transforms(60000)
        self.assertTrue(np.array_equal(first, second))
        np.testing.assert_array_equal(first, np.random.default_rng(0).choice(4, size=60000,
                                                                             p=at.TRANSFORM_PROBABILITIES))
        shares = np.bincount(first, minlength=4) / len(first)
        np.testing.assert_allclose(shares, at.TRANSFORM_PROBABILITIES, atol=0.01)
        self.assertAlmostEqual(sum(at.TRANSFORM_PROBABILITIES), 1.0)
        self.assertTrue(np.array_equal(at.gate_indices(100, 10), at.gate_indices(100, 10)))
        self.assertEqual(len(at.gate_indices(5, 10)), 5)


# ---------------------------------------------------------------------------------------------------------------
# build-export trên corpus tổng hợp
# ---------------------------------------------------------------------------------------------------------------

SPLIT_SIZES = {'train': 16, 'validation': 4, 'test': 6}
GATE = 6


def synthetic_email(index, cls):
    """Email đa dạng: có/không header, có/không URL, một số multipart HTML."""
    kind = index % 4
    subject = f'Message {index}'
    if kind == 0:  # header đầy đủ, URL trong text/plain
        return (f'From: Sender {index} <s{index}@example.net>\nTo: r@example.org\nReply-To: x{index}@free.example\n'
                f'Date: Mon, 01 Jan 2024 10:00:00 +0000\nSubject: {subject}\n\nHello visit '
                f'http://site{index}.example.com/p?q={cls} now\n').encode()
    if kind == 1:  # chỉ Subject, không URL
        return f'Subject: {subject}\n\nPlain words number {index} and class {cls}.\n'.encode()
    if kind == 2:  # multipart, HTML có href
        return MULTIPART.split(b'\n', 1)[1].replace(b'Verify your account', f'Note {index}'.encode())
    return (f'From: a{index}@example.org\nSubject: {subject}\nContent-Type: text/html\n\n<html><body>'
            f'<a href="https://l{index}.example.com/">go</a> text {index}</body></html>\n').encode()


def build_source_export(root):
    """Corpus .eml + export train.py tổng hợp (cùng định dạng train.export_features) cho build-export."""
    import pipeline_cache
    import train
    root = Path(root)
    corpus, export = root / 'corpus', root / 'export'
    corpus.mkdir(parents=True)
    export.mkdir()
    frames, index = {}, 0
    for split, size in SPLIT_SIZES.items():
        rows = []
        for _ in range(size):
            cls = index % 2
            raw = synthetic_email(index, cls)
            path = corpus / f'mail_{index:03d}.eml'
            path.write_bytes(raw)
            text, vector, error = at.extract(raw)
            assert error is None, error
            rows.append({'RecordId': f'id{index:03d}', 'Source': 'synthetic', 'Location': f'{path}:message:0',
                         'LabelKind': 'phishing' if cls else 'legitimate', 'LabelBasis': 'test', 'OriginalLabel': cls,
                         'Class': cls, '_dedup_key': identity_key(raw), '_group': index,
                         'Text': text, 'Features': vector})
            index += 1
        frame = pd.DataFrame(rows)
        columns = [c for c in frame.columns if c not in ('Text', 'Features')]
        frame[columns].to_csv(export / f'{split}_metadata.csv', index=False)
        frames[split] = frame
    (export / 'split_manifest.csv').write_text('RecordId,Split\n', encoding='utf-8')
    signature, settings = pipeline_cache.preprocessing_signature()
    preprocessing = {'signature': signature, 'lemmatization': False, 'stopwords': settings['stopwords']}
    quiet(train.export_features, frames, preprocessing, export, 'phishing')
    return {'root': root, 'corpus': corpus, 'export': export}


def rehash_export(export):
    path = Path(export) / 'features_manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['files'] = {name: sha256(Path(export) / name) for name in manifest['files']}
    path.write_text(json.dumps(manifest), encoding='utf-8')


def run_build(world, output, **kwargs):
    with mock.patch.object(at, 'git_commit', return_value=None):
        return quiet(at.build_export, output, world['export'], workers=1, gate_size=kwargs.pop('gate', GATE),
                     **kwargs)


class BuildExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='augment_'))
        cls.world = build_source_export(cls.tmp / 'world')
        cls.output = cls.tmp / 'out'
        (cls.code, cls.log) = run_build(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        target = self.tmp / name
        shutil.copytree(self.world['root'], target)
        export = target / 'export'
        # Location trỏ tới corpus của bản sao.
        for split in SPLIT_SIZES:
            path = export / f'{split}_metadata.csv'
            frame = pd.read_csv(path)
            frame['Location'] = frame.Location.str.replace(str(self.world['corpus']), str(target / 'corpus'),
                                                           regex=False)
            frame.to_csv(path, index=False)
        rehash_export(export)
        return {'root': target, 'corpus': target / 'corpus', 'export': export}

    def test_full_build_is_accepted_by_train(self):
        import train
        self.assertEqual(self.code, 0, self.log)
        frames, manifest = train.load_exported_features(self.output)
        self.assertEqual(len(frames['train']), SPLIT_SIZES['train'])
        source = json.loads((self.world['export'] / 'features_manifest.json').read_text(encoding='utf-8'))
        for split in ('validation', 'test'):
            for name in at.split_files(split):
                self.assertEqual(manifest['files'][name], source['files'][name], name)
                self.assertEqual(sha256(self.output / name), sha256(self.world['export'] / name))
        for name in ('labels_train.npy', 'train_metadata.csv', 'split_manifest.csv'):
            self.assertEqual(sha256(self.output / name), sha256(self.world['export'] / name))
        self.assertEqual(manifest['preprocessing'], source['preprocessing'])
        self.assertEqual(manifest['feature_names'], source['feature_names'])
        state = json.loads((self.output / at.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'complete')
        self.assertEqual(state['config']['transform_rule'], at.TRANSFORM_RULE)
        self.assertEqual(state['config']['gate']['checked'], GATE)
        for name, digest in state['outputs_sha256'].items():
            self.assertEqual(sha256(self.output / name), digest, name)

    def test_augmentation_ledger_and_replaced_rows(self):
        ledger = pd.read_csv(self.output / 'augmentation.csv', keep_default_na=False)
        assignment = at.assign_transforms(SPLIT_SIZES['train'])
        self.assertEqual(ledger['transform'].tolist(), [at.TRANSFORMS[c] for c in assignment])
        meta = pd.read_csv(self.world['export'] / 'train_metadata.csv')
        self.assertEqual(ledger.RecordId.tolist(), meta.RecordId.tolist())
        old = np.load(self.world['export'] / 'features_train.npy')
        new = np.load(self.output / 'features_train.npy')
        changed = ledger.changed.astype(str).eq('True').to_numpy()
        self.assertTrue(changed.any())
        self.assertFalse(changed[ledger['transform'] == 'none'].any())
        np.testing.assert_array_equal(new[~changed], old[~changed])
        for i in np.flatnonzero(changed):
            raw = Path(meta.Location[i].rsplit(':', 2)[0]).read_bytes()
            transformed, flag = at.transform_email(raw, ledger['transform'][i])
            self.assertTrue(flag)
            np.testing.assert_array_equal(new[i], at.extract(transformed)[1])
        # Mail with no header to strip and no link (kind 1) is unchanged under every rule.
        plain = [i for i in range(SPLIT_SIZES['train']) if i % 4 == 1 and ledger['transform'][i] != 'none']
        self.assertTrue(plain)
        self.assertFalse(changed[plain].any())
        # Tóm tắt trong run_config.json và features_manifest.json khớp augmentation.csv (kèm nhãn).
        labels = meta.Class.to_numpy()
        errors = (ledger.error != '').to_numpy()
        expected = {'rows': SPLIT_SIZES['train']}
        for kind in at.TRANSFORMS:
            chosen = (ledger['transform'] == kind).to_numpy()
            expected[kind] = {'assigned': int(chosen.sum()), 'positive': int(labels[chosen].sum()),
                              'changed': int((chosen & changed).sum()),
                              'unchanged': int((chosen & ~changed & ~errors).sum()),
                              'errors': int((chosen & errors).sum())}
        state = json.loads((self.output / at.CONFIG).read_text(encoding='utf-8'))
        manifest = json.loads((self.output / 'features_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(state['summary']['train'], expected)
        self.assertEqual(manifest['augmentation']['summary']['train'], expected)

    def test_transformed_test_copies(self):
        test_meta = pd.read_csv(self.world['export'] / 'test_metadata.csv')
        original = np.load(self.world['export'] / 'features_test.npy')
        for kind in at.TEST_TRANSFORMS:
            folder = self.output / 'test_transformed' / kind
            rows = pd.read_csv(folder / 'rows.csv', keep_default_na=False)
            features = np.load(folder / 'features.npy')
            self.assertEqual(rows.RecordId.tolist(), test_meta.RecordId.tolist())
            self.assertEqual(features.shape, original.shape)
            changed = rows.changed.astype(str).eq('True').to_numpy()
            self.assertTrue(changed.any(), kind)
            np.testing.assert_array_equal(features[~changed], original[~changed])
            with gzip.open(folder / 'text.jsonl.gz', 'rt', encoding='utf-8') as handle:
                self.assertEqual(len(handle.readlines()), len(test_meta))
            expected = {'rows': len(test_meta), 'changed': int(changed.sum()),
                        'errors': int((rows.error != '').sum()),
                        'changed_positive': int((changed & (test_meta.Class.to_numpy() == 1)).sum())}
            for path, key in ((self.output / at.CONFIG, 'summary'),
                              (self.output / 'features_manifest.json', 'augmentation')):
                record = json.loads(path.read_text(encoding='utf-8'))[key]
                summary = record['summary'] if key == 'augmentation' else record
                self.assertEqual(summary['test_transformed'][kind], expected, (path.name, kind))

    def test_transform_failure_keeps_the_original_row(self):
        world = self.fresh('failure')
        real = at.transform_email

        def flaky(raw, kind):
            if b'Message 0' in raw or b'Message 4' in raw or b'Message 20' in raw:
                raise ValueError('malformed MIME')
            return real(raw, kind)

        with mock.patch.object(at, 'transform_email', flaky):
            code, log = run_build(world, world['root'] / 'out')
        self.assertEqual(code, 0, log)
        ledger = pd.read_csv(world['root'] / 'out' / 'augmentation.csv', keep_default_na=False)
        failed = ledger[ledger.error != '']
        self.assertTrue(len(failed))
        self.assertTrue(failed.error.str.contains('malformed MIME').all())
        self.assertFalse(failed.changed.astype(str).eq('True').any())
        old = np.load(world['export'] / 'features_train.npy')
        new = np.load(world['root'] / 'out' / 'features_train.npy')
        np.testing.assert_array_equal(new[failed.index], old[failed.index])
        rows = pd.read_csv(world['root'] / 'out' / 'test_transformed' / 'strip_links' / 'rows.csv',
                           keep_default_na=False)
        self.assertIn('malformed MIME', ' '.join(rows.error))

    def test_missing_raw_file_writes_only_reread_failures(self):
        world = self.fresh('missing')
        (world['corpus'] / 'mail_002.eml').unlink()
        code, log = run_build(world, world['root'] / 'out')
        self.assertEqual(code, 2, log)
        self.assertEqual(sorted(p.name for p in (world['root'] / 'out').iterdir()), ['reread_failures.csv'])
        failures = pd.read_csv(world['root'] / 'out' / 'reread_failures.csv')
        self.assertEqual(failures.RecordId.tolist(), ['id002'])

    def test_dedup_mismatch_writes_only_reread_failures(self):
        world = self.fresh('dedup')
        path = world['export'] / 'test_metadata.csv'
        frame = pd.read_csv(path)
        frame.loc[1, '_dedup_key'] = '0' * 64
        frame.to_csv(path, index=False)
        rehash_export(world['export'])
        code, log = run_build(world, world['root'] / 'out')
        self.assertEqual(code, 2, log)
        failures = pd.read_csv(world['root'] / 'out' / 'reread_failures.csv')
        self.assertEqual(failures.reason.tolist(), ['dedup key mismatch'])
        self.assertEqual(sorted(p.name for p in (world['root'] / 'out').iterdir()), ['reread_failures.csv'])

    def test_environment_mismatch_writes_nothing(self):
        world = self.fresh('env')
        features = np.load(world['export'] / 'features_train.npy')
        gate = at.gate_indices(SPLIT_SIZES['train'], GATE)
        features[gate[0], 0] += 1.0
        np.save(world['export'] / 'features_train.npy', features, allow_pickle=False)
        rehash_export(world['export'])
        code, log = run_build(world, world['root'] / 'out')
        self.assertEqual(code, 2, log)
        self.assertIn('.venv311', log)
        self.assertFalse((world['root'] / 'out').exists())

    def test_environment_mismatch_in_clean_text_writes_nothing(self):
        world = self.fresh('env_text')
        path = world['export'] / 'text_train.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            lines = handle.readlines()
        gate = at.gate_indices(SPLIT_SIZES['train'], GATE)
        lines[gate[0]] = json.dumps(json.loads(lines[gate[0]]) + ' extra') + '\n'
        with gzip.open(path, 'wt', encoding='utf-8') as handle:
            handle.writelines(lines)
        rehash_export(world['export'])
        code, log = run_build(world, world['root'] / 'out')
        self.assertEqual(code, 2, log)
        self.assertIn('.venv311', log)
        self.assertIn("'text_equal': False", log)
        self.assertFalse((world['root'] / 'out').exists())

    def test_tampered_export_or_non_empty_output_is_refused(self):
        world = self.fresh('tamper')
        out = world['root'] / 'out'
        out.mkdir()
        (out / 'x.txt').write_text('x', encoding='utf-8')
        code, log = run_build(world, out)
        self.assertEqual(code, 2, log)
        self.assertEqual([p.name for p in out.iterdir()], ['x.txt'])
        with open(world['export'] / 'labels_test.npy', 'ab') as handle:
            handle.write(b'\0')
        code, log = run_build(world, world['root'] / 'out2')
        self.assertEqual(code, 2, log)
        self.assertIn('labels_test.npy', log)
        self.assertFalse((world['root'] / 'out2').exists())


# ---------------------------------------------------------------------------------------------------------------
# compare trên hai run IAP tổng hợp và các run 3a/3b tổng hợp
# ---------------------------------------------------------------------------------------------------------------

IAP_THRESHOLDS = {'MLP': 0.5, 'XGBoost': 0.45}
EPHISHGEN_THRESHOLDS = {'MLP': 0.5}


def build_iap_run(root, name, export, selected):
    """Run IAP tổng hợp vượt et.check_iap_static: train.vectorize (Doc2Vec 100 chiều, 3 epoch) trên export, MLP và
    XGBoost nhỏ, model_dbow.pkl/feature_scaler.pkl để vector hoá bản test biến đổi."""
    import train
    from evaluate import classification_metrics, positive_scores
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier
    run = Path(root) / name
    model_dir = run / 'dumped_models' / 'classification'
    model_dir.mkdir(parents=True)
    frames, exported = train.load_exported_features(export)
    (arrays, doc2vec, scaler, settings), _ = quiet(train.vectorize, frames, exported['preprocessing'], epochs=3)
    X_train, y_train = arrays['train']
    X, y = arrays['test']
    models = {'MLP': MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=0).fit(X_train, y_train),
              'XGBoost': XGBClassifier(n_estimators=10, max_depth=2, n_jobs=1, random_state=0).fit(X_train, y_train)}
    for filename, value in [(f'{m}.pkl', model) for m, model in models.items()] + \
            [('model_dbow.pkl', doc2vec), ('feature_scaler.pkl', scaler)]:
        with open(model_dir / filename, 'wb') as handle:
            pickle.dump(value, handle)
    np.save(run / 'data_X_test.npy', X)
    np.save(run / 'data_y_test.npy', y)
    shutil.copyfile(Path(export) / 'test_metadata.csv', run / 'test_metadata.csv')
    pd.DataFrame([{'Model': m, **classification_metrics(y, positive_scores(model, X), IAP_THRESHOLDS[m]),
                   'Threshold': IAP_THRESHOLDS[m]} for m, model in models.items()]).to_csv(
        run / 'evaluation_results.csv', index=False)
    artifacts = ['data_X_test.npy', 'data_y_test.npy', 'test_metadata.csv'] + \
        [f'dumped_models/classification/{f}' for f in ('MLP.pkl', 'XGBoost.pkl', 'model_dbow.pkl',
                                                         'feature_scaler.pkl')]
    settings['features_from'] = str(export)
    manifest = {'status': 'complete', 'schema_version': 2, 'selected_model': selected,
                'test_used_for_selection': False,
                'models': {m: {'file': f'{m}.pkl', 'threshold': t} for m, t in IAP_THRESHOLDS.items()},
                'settings': settings, 'artifacts': {a: sha256(run / a) for a in artifacts}}
    (model_dir / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return run


def write_external(run, dataset, scores, results, rows, iap_run):
    run.mkdir(parents=True)
    scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    et.save_csv(run / 'results.csv', results)
    rows.to_csv(run / 'rows.csv', index=False)
    config = {'kind': 'external_test', 'dataset': dataset, 'definition_version': 1, 'data': {'file': 'x'},
              'export_sha256': {'a': 'b'}, 'tfidf_run_sha256': {'c': 'd'}, 'variants': {}, 'overlap': {},
              'iap_run_sha256': et.iap_pins(iap_run)}
    (run / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'config': config,
        'thresholds': {'IAP': IAP_THRESHOLDS, 'EPhishGen': EPHISHGEN_THRESHOLDS},
        'primary_models': {'IAP': 'MLP', 'EPhishGen': 'MLP'},
        'outputs_sha256': {n: sha256(run / n) for n in ('rows.csv', 'scores.csv.gz', 'results.csv')}}),
        encoding='utf-8')


def build_ephishllm(run, iap_run, shift, rng):
    n = 60
    languages = np.array(['en', 'en', 'it', 'de', 'fr'])[np.arange(n) % 5]
    y = (np.arange(n) % 2).astype(int)
    parts = []
    for placeholder, header in et.VARIANTS:
        part = pd.DataFrame({'row': np.arange(n) * 2, 'type': y, 'Language': languages,
                             'Slice': [et.language_slice(lang) for lang in languages], 'placeholder': placeholder,
                             'header': header})
        for model in IAP_THRESHOLDS:
            part[f'IAP:{model}'] = np.clip(0.4 * y + rng.normal(0.25, 0.2, n) + shift * y, 0, 1)
        part['EPhishGen:MLP'] = np.clip(0.4 * y + rng.normal(0.25, 0.2, n), 0, 1)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    results = et.results_table(scores, {'IAP': IAP_THRESHOLDS, 'EPhishGen': EPHISHGEN_THRESHOLDS},
                               {'IAP': 'MLP', 'EPhishGen': 'MLP'})
    rows = pd.DataFrame({'row': np.arange(2 * n), 'type': np.repeat(y, 2),
                         'kept': np.tile([True, False], n)})
    write_external(run, 'ephishllm', scores, results, rows, iap_run)


def build_phishfuzzer(run, iap_run, shift, rng):
    plan = [('Phishing', 'manual')] * 8 + [('Valid', 'manual')] * 8 + [('Spam', 'warranted')] * 2
    rows = []
    for number, (kind_type, family) in enumerate(plan, start=1):
        lang = 'de' if number % 4 == 0 else 'en'
        rows.append({'No.': number, 'kind': 'seed', 'Original_ID': number, 'Type': kind_type, 'seed_family': family,
                     'Language': lang, 'Lang': pf.language_slice(lang), 'Entity_Type': '', 'Length_Type': ''})
    number = 100
    for seed in list(rows):
        if seed['seed_family'] != 'manual':
            continue
        for entity, length in (('well_known', 'short'), ('fabricated', 'long')):
            rows.append({**seed, 'No.': number, 'kind': 'rephrased', 'Original_ID': seed['No.'],
                         'Entity_Type': entity, 'Length_Type': length})
            number += 1
    kept = pd.DataFrame(rows)
    y = (kept.Type == 'Phishing').to_numpy(dtype=int)
    parts = []
    for u, h in pf.VARIANTS:
        part = kept[pf.ROW_COLUMNS].copy()
        part['url'], part['header'] = u, h
        for model in IAP_THRESHOLDS:
            part[f'IAP:{model}'] = np.clip(0.4 * y + rng.normal(0.25, 0.2, len(kept)) + shift * y, 0, 1)
        part['EPhishGen:MLP'] = np.clip(0.4 * y + rng.normal(0.25, 0.2, len(kept)), 0, 1)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    results = pf.results_table(scores, {'IAP': IAP_THRESHOLDS, 'EPhishGen': EPHISHGEN_THRESHOLDS},
                               {'IAP': 'MLP', 'EPhishGen': 'MLP'})
    rows_frame = kept[['No.', 'Type']].assign(kept=True)
    write_external(run, 'phishfuzzer', scores, results, rows_frame, iap_run)


def rehash_external(run):
    path = Path(run) / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['outputs_sha256'] = {n: sha256(Path(run) / n) for n in manifest['outputs_sha256']}
    path.write_text(json.dumps(manifest), encoding='utf-8')


def edit_json(path, change):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    change(value)
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def rehash_augment_export(export):
    """Ghi lại hash trong features_manifest.json rồi outputs_sha256 của run_config.json sau khi sửa một file."""
    export = Path(export)
    edit_json(export / 'features_manifest.json',
              lambda m: m.update(files={n: sha256(export / n) for n in m['files']}))
    edit_json(export / at.CONFIG,
              lambda s: s.update(outputs_sha256={n: sha256(export / n) for n in s['outputs_sha256']}))


def compare_paths(root):
    root = Path(root)
    return {'augment_run': root / 'augmented', 'iap_run': root / 'frozen', 'external_augment': root / 'ext_aug',
            'ephishllm_run': root / 'ext_frozen' / 'ephishllm', 'phishfuzzer_run': root / 'ext_frozen' / 'phishfuzzer',
            'augment_export': root / 'aug_export'}


def run_compare(paths, output):
    with mock.patch.object(at, 'git_commit', return_value=None):
        return quiet(at.compare, output, paths['augment_run'], paths['external_augment'], paths['iap_run'],
                     paths['ephishllm_run'], paths['phishfuzzer_run'], paths['augment_export'], workers=1,
                     resamples=RESAMPLES)


class CompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='augment_cmp_'))
        world = build_source_export(cls.tmp / 'source')
        root = cls.tmp / 'world'
        root.mkdir()
        paths = compare_paths(root)
        code, log = run_build(world, paths['augment_export'])
        assert code == 0, log
        frozen = build_iap_run(root, 'frozen', world['export'], 'MLP')
        augmented = build_iap_run(root, 'augmented', paths['augment_export'], 'XGBoost')
        rng = np.random.default_rng(3)
        build_ephishllm(paths['ephishllm_run'], frozen, 0.0, rng)
        build_phishfuzzer(paths['phishfuzzer_run'], frozen, 0.0, rng)
        build_ephishllm(paths['external_augment'] / 'ephishllm', augmented, 0.3, rng)
        build_phishfuzzer(paths['external_augment'] / 'phishfuzzer', augmented, 0.3, rng)
        cls.root, cls.paths = root, paths
        cls.output = cls.tmp / 'compare'
        cls.code, cls.log = run_compare(paths, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        """Bản sao của thế giới; run mới trỏ features_from tới export của bản sao, và các run 3a/3b của nó ghim lại
        hash run_manifest mới."""
        target = self.tmp / name
        shutil.copytree(self.root, target)
        paths = compare_paths(target)
        path = et.iap_manifest_path(paths['augment_run'])
        manifest = json.loads(path.read_text(encoding='utf-8'))
        manifest['settings']['features_from'] = str(paths['augment_export'])
        path.write_text(json.dumps(manifest), encoding='utf-8')
        for name in ('ephishllm', 'phishfuzzer'):
            edit_json(paths['external_augment'] / name / 'manifest.json',
                      lambda m: m['config'].update(iap_run_sha256=et.iap_pins(paths['augment_run'])))
        return paths

    def assert_refused(self, paths, pattern):
        output = self.tmp / f'out_{pattern[:12].replace(" ", "_")}'
        code, log = run_compare(paths, output)
        self.assertEqual(code, 2, log)
        self.assertRegex(log, pattern)
        self.assertFalse(output.exists())

    def test_full_compare_outputs(self):
        from evaluate import classification_metrics
        self.assertEqual(self.code, 0, self.log)
        state = json.loads((self.output / at.CONFIG).read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'complete')
        for name in at.COMPARE_OUTPUTS:
            self.assertEqual(sha256(self.output / name), state['outputs_sha256'][name])
        self.assertEqual(state['config']['comparisons'],
                         [{'Comparison': 'MLP', 'augmented': 'MLP', 'frozen': 'MLP'},
                          {'Comparison': 'selected', 'augmented': 'XGBoost', 'frozen': 'MLP'}])
        frame = pd.read_csv(self.output / 'in_distribution.csv')
        self.assertEqual(sorted(set(frame.Comparison)), ['MLP', 'selected'])
        self.assertEqual(list(frame.Metric.unique()), list(at.METRICS))
        X = np.load(self.paths['augment_run'] / 'data_X_test.npy')
        y = np.load(self.paths['augment_run'] / 'data_y_test.npy')
        with open(self.paths['augment_run'] / 'dumped_models' / 'classification' / 'XGBoost.pkl', 'rb') as handle:
            model = pickle.load(handle)
        expected = classification_metrics(y, model.predict_proba(X)[:, 1], IAP_THRESHOLDS['XGBoost'])
        row = frame[(frame.Comparison == 'selected') & (frame.Metric == 'Recall')].iloc[0]
        self.assertAlmostEqual(row['New-value'], expected['Recall'])
        self.assertEqual(row['Frozen-model'], 'MLP')
        self.assertTrue((frame.Delta - (frame['New-value'] - frame['Frozen-value'])).abs().max() < 1e-12)
        transformed = pd.read_csv(self.output / 'transformed_test.csv')
        self.assertEqual(list(transformed.Transform.unique()), list(at.TEST_TRANSFORMS))
        checks = state['vectorization_checks']
        for kind in at.TEST_TRANSFORMS:
            self.assertLessEqual(checks[f'{kind}:augmented']['unchanged_engineered_max_abs_diff'] or 0, 1e-6)
            self.assertLessEqual(checks[f'{kind}:augmented']['unchanged_doc2vec_max_abs_diff'] or 0, 1e-6)

    def test_external_contrasts_follow_results_csv(self):
        frame = pd.read_csv(self.output / 'external_contrasts.csv', keep_default_na=False)
        self.assertEqual(sorted(frame.Dataset.unique()), ['ephishllm', 'phishfuzzer'])
        self.assertEqual(sorted(frame.Metric.unique()), sorted(at.EXTERNAL_METRICS))
        pf_frame = frame[frame.Dataset == 'phishfuzzer']
        self.assertNotIn('spam', set(pf_frame.Slice))
        self.assertEqual(len(frame[frame.Dataset == 'ephishllm'].Variant.unique()), len(et.VARIANTS))
        results = pd.read_csv(self.paths['external_augment'] / 'phishfuzzer' / 'results.csv')
        cell = results[(results.Detector == 'IAP') & (results.Model == 'MLP') & (results.url == 'body_only') &
                       (results.header == 'bare') & (results.Slice == 'manual_seed') & (results.Language == 'all')]
        row = pf_frame[(pf_frame.Variant == 'body_only+bare') & (pf_frame.Slice == 'manual_seed') &
                       (pf_frame.Language == 'all') & (pf_frame.Comparison == 'MLP') & (pf_frame.Metric == 'ROC-AUC')]
        self.assertAlmostEqual(float(row['New-value'].iat[0]), float(cell['ROC-AUC'].iat[0]))
        self.assertEqual(row.Unit.iat[0], 'Original_ID cluster')
        self.assertTrue(frame[frame.Primary_variant.astype(str) == 'True'].Variant.isin(
            ['strip+bare', 'urls+sender']).all())

    def test_misaligned_external_rows_are_refused(self):
        paths = self.fresh('rows')
        run = paths['external_augment'] / 'ephishllm'
        rows = pd.read_csv(run / 'rows.csv')
        rows.loc[0, 'kept'] = False
        rows.to_csv(run / 'rows.csv', index=False)
        rehash_external(run)
        self.assert_refused(paths, 'keep different rows')

    def test_arm_differing_from_results_csv_is_refused(self):
        paths = self.fresh('cell')
        run = paths['external_augment'] / 'phishfuzzer'
        results = pd.read_csv(run / 'results.csv')
        mask = (results.Detector == 'IAP') & (results.Model == 'XGBoost') & (results.Slice == 'rephrased')
        results.loc[mask, 'recall'] = 0.123
        et.save_csv(run / 'results.csv', results)
        rehash_external(run)
        self.assert_refused(paths, 'not aligned')

    def test_external_run_of_another_iap_run_is_refused(self):
        paths = self.fresh('pins')
        shutil.rmtree(paths['external_augment'] / 'ephishllm')
        shutil.copytree(paths['ephishllm_run'], paths['external_augment'] / 'ephishllm')
        self.assert_refused(paths, 'iap_run_sha256 differs')

    def test_tampered_export_or_confusion_is_refused(self):
        paths = self.fresh('export')
        with open(paths['augment_export'] / 'test_transformed' / 'both' / 'features.npy', 'ab') as handle:
            handle.write(b'\0')
        self.assert_refused(paths, 'differs from the hash')
        paths = self.fresh('confusion')
        frame = pd.read_csv(paths['iap_run'] / 'evaluation_results.csv')
        frame.loc[frame.Model == 'MLP', 'TP'] += 1
        frame.to_csv(paths['iap_run'] / 'evaluation_results.csv', index=False)
        self.assert_refused(paths, 'evaluation_results.csv records')

    def test_non_empty_output_is_refused(self):
        output = self.tmp / 'busy'
        output.mkdir()
        (output / 'x').write_text('x', encoding='utf-8')
        code, log = run_compare(self.paths, output)
        self.assertEqual(code, 2, log)
        self.assertEqual([p.name for p in output.iterdir()], ['x'])

    def test_fresh_copy_itself_is_accepted(self):
        paths = self.fresh('accepted')
        code, log = run_compare(paths, self.tmp / 'accepted_out')
        self.assertEqual(code, 0, log)

    def test_different_test_clusters_are_refused(self):
        paths = self.fresh('groups')
        path = paths['iap_run'] / 'test_metadata.csv'
        frame = pd.read_csv(path)
        frame.loc[0, '_group'] = 9999
        frame.to_csv(path, index=False)
        edit_json(et.iap_manifest_path(paths['iap_run']),
                  lambda m: m.update(artifacts={a: sha256(paths['iap_run'] / a) for a in m['artifacts']}))
        self.assert_refused(paths, 'different test rows, labels or _group')

    def test_export_test_metadata_of_another_run_is_refused(self):
        paths = self.fresh('export_meta')
        path = paths['augment_export'] / 'test_metadata.csv'
        frame = pd.read_csv(path)
        frame.loc[0, 'LabelBasis'] = 'edited'
        frame.to_csv(path, index=False)
        rehash_augment_export(paths['augment_export'])
        self.assert_refused(paths, 'is not the test_metadata.csv of')

    def test_unchanged_transformed_row_with_other_features_is_refused(self):
        paths = self.fresh('unchanged')
        folder = paths['augment_export'] / 'test_transformed' / 'both'
        rows = pd.read_csv(folder / 'rows.csv', keep_default_na=False)
        unchanged = np.flatnonzero(rows.changed.astype(str).ne('True').to_numpy())
        self.assertTrue(len(unchanged))
        features = np.load(folder / 'features.npy')
        features[unchanged[0], 0] += 1.0
        np.save(folder / 'features.npy', features, allow_pickle=False)
        rehash_augment_export(paths['augment_export'])
        self.assert_refused(paths, 'rows marked unchanged differ')

    def test_external_threshold_differing_from_run_manifest_is_refused(self):
        paths = self.fresh('threshold')
        edit_json(paths['external_augment'] / 'ephishllm' / 'manifest.json',
                  lambda m: m['thresholds']['IAP'].update(MLP=0.4))
        self.assert_refused(paths, 'threshold differs from the run_manifest')

    def test_external_runs_with_different_data_config_are_refused(self):
        paths = self.fresh('config')
        edit_json(paths['external_augment'] / 'phishfuzzer' / 'manifest.json',
                  lambda m: m['config'].update(data={'file': 'other'}))
        self.assert_refused(paths, r"differ in \['data'\]")

    def test_export_other_than_the_training_export_is_refused(self):
        paths = self.fresh('trained_from')
        other = paths['augment_export'].with_name('other_export')
        shutil.copytree(paths['augment_export'], other)
        self.assert_refused({**paths, 'augment_export': other}, 'is not the export the augmented run was trained')

    def test_parallel_vectorize_equals_inline(self):
        """Nhánh pool (luôn dùng ở run thật) cho đúng kết quả nhánh tại chỗ; chạy trong tiến trình con
        PYTHONHASHSEED=0 để tiến trình chính và các worker dùng cùng hash seed (suy luận Doc2Vec phụ thuộc hash())."""
        import os
        import subprocess
        script = (
            'import json, sys; sys.path.insert(0, sys.argv[1]); import numpy as np; import augment_training as at; '
            'from pathlib import Path; run, export = Path(sys.argv[2]), Path(sys.argv[3]); '
            'manifest = json.loads((run / "dumped_models/classification/run_manifest.json").read_text("utf-8")); '
            'folder = export / "test_transformed" / "both"; features = np.load(folder / "features.npy"); '
            'texts, n = at.read_lines(folder / "text.jsonl.gz"); texts = [texts[i] for i in range(n)]; '
            'inline = at.vectorize(run, manifest, features, texts, workers=1); '
            'pooled = at.vectorize(run, manifest, features, texts, workers=2, chunk=2); '
            'print(inline.shape == pooled.shape and bool(np.array_equal(inline, pooled)), inline.shape)')
        result = subprocess.run([sys.executable, '-c', script, str(ROOT), str(self.paths['augment_run']),
                                 str(self.paths['augment_export'])], capture_output=True, text=True,
                                env={**os.environ, 'PYTHONHASHSEED': '0'}, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith('True'), result.stdout + result.stderr)
        self.assertIn(f'({SPLIT_SIZES["test"]}, ', result.stdout)


class PairedRowsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = np.array([0, 1] * 15)
        self.units = np.repeat(np.arange(10), 3)
        self.new = np.clip(0.5 * self.y + rng.normal(0.3, 0.2, 30), 0, 1)
        self.old = np.clip(0.3 * self.y + rng.normal(0.3, 0.2, 30), 0, 1)
        self.pairs = [('MLP', ('augmented', 'MLP'), ('frozen', 'MLP'))]

    def test_identical_arms_give_zero_ci_and_no_disagreement(self):
        arms = {('augmented', 'MLP'): (self.new, 0.5), ('frozen', 'MLP'): (self.new.copy(), 0.5)}
        rows = at.paired_rows(self.y, self.units, arms, self.pairs, resamples=50, seed=0)
        self.assertEqual(len(rows), len(at.METRICS))
        for row in rows:
            self.assertEqual((row['Delta'], row['CI-low'], row['CI-high']), (0.0, 0.0, 0.0))
            self.assertFalse(row['CI_excludes_0'])
            self.assertEqual((row['Disagreements'], row['New-only-correct'], row['Frozen-only-correct']), (0, 0, 0))
            self.assertEqual(row['McNemar-p'], 1.0)

    def test_ci_and_contingency_match_a_hand_computation(self):
        import block_ablation as ba
        resamples, seed = 200, 3
        arms = {('augmented', 'MLP'): (self.new, 0.55), ('frozen', 'MLP'): (self.old, 0.45)}
        rows = {r['Metric']: r for r in at.paired_rows(self.y, self.units, arms, self.pairs, resamples=resamples,
                                                        seed=seed)}
        codes, uniques = pd.factorize(pd.Series(self.units))
        new_arm, old_arm = ba.WeightedArm(self.y, self.new, 0.55), ba.WeightedArm(self.y, self.old, 0.45)
        rng = np.random.default_rng(seed)
        deltas = {m: [] for m in at.METRICS}
        for _ in range(resamples):
            weights = ba.cluster_weights(codes, len(uniques), rng)
            a, b = new_arm.metrics(weights), old_arm.metrics(weights)
            for m in at.METRICS:
                deltas[m].append(a[m] - b[m])
        correct_new = (self.new >= 0.55) == (self.y == 1)
        correct_old = (self.old >= 0.45) == (self.y == 1)
        new_only, old_only = int((correct_new & ~correct_old).sum()), int((~correct_new & correct_old).sum())
        self.assertGreater(new_only + old_only, 0)
        for m in at.METRICS:
            values = np.asarray(deltas[m])
            low, high = np.percentile(values[np.isfinite(values)], [2.5, 97.5])
            self.assertAlmostEqual(rows[m]['CI-low'], low, places=12)
            self.assertAlmostEqual(rows[m]['CI-high'], high, places=12)
            self.assertEqual(rows[m]['CI_excludes_0'], bool(low > 0 or high < 0))
            full_new, full_old = at.point_metrics(self.y, self.new, 0.55), at.point_metrics(self.y, self.old, 0.45)
            self.assertAlmostEqual(rows[m]['Delta'], full_new[m] - full_old[m], places=12)
            self.assertEqual((rows[m]['New-only-correct'], rows[m]['Frozen-only-correct'],
                              rows[m]['Disagreements']), (new_only, old_only, new_only + old_only))
            self.assertAlmostEqual(rows[m]['McNemar-p'], ba.mcnemar_exact(new_only, old_only))
            self.assertEqual(rows[m]['Clusters'], 10)
        # Chiều: mới − đóng băng (arm mới tách lớp tốt hơn trong dữ liệu này).
        self.assertGreater(rows['ROC-AUC']['Delta'], 0)


if __name__ == '__main__':
    unittest.main()
