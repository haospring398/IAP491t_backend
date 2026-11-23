"""Test offline cho bản tái lập E-PhishGen: làm sạch text, feature số, bộ lọc, pipeline, giải mã mega,
chạy đầu-cuối trên dữ liệu tổng hợp rất nhỏ, resume và phép so với bài báo. Không cần mạng."""
import builtins
import hashlib
import os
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
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import download_ephishgen as dl  # noqa: E402
import ephishgen_baseline as eb  # noqa: E402
import replicate_ephishgen as rep  # noqa: E402

try:  # nltk là phụ thuộc tạm thời, không có trong requirements.txt
    import nltk.stem  # noqa: F401
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
needs_nltk = unittest.skipUnless(HAS_NLTK, eb.NLTK_MESSAGE)

PHISH_WORDS = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT_WORDS = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED_WORDS = 'please thanks regarding today tomorrow week office email attached hello'.split()


def synthetic_dataset(rows, seed, positives=None):
    rng = np.random.default_rng(seed)
    positives = rows // 2 if positives is None else positives
    records = []
    for i in range(rows):
        label = int(i < positives)
        words = PHISH_WORDS if label else LEGIT_WORDS
        pick = list(rng.choice(words, 6)) + list(rng.choice(SHARED_WORDS, 4))
        subject = ' '.join(rng.choice(words, 3)) + f' {i}'
        text = ' '.join(pick) + (' CLICK NOW! http://x.example/a' if label and i % 3 == 0 else '') + f' ref{i}'
        records.append({'subject': subject, 'text': text, 'label': label})
    return pd.DataFrame(records)


class CleanTextTest(unittest.TestCase):
    @needs_nltk
    def test_examples(self):
        self.assertEqual(eb.clean_text('Click HERE: http://evil.example/x now!!! www.bad.com Running'),
                         'click run')
        self.assertEqual(eb.clean_text('The accounts were verified, 123 times'), 'account verifi time')
        self.assertEqual(eb.clean_text('Ünïcode café', use_stemming=False), 'ncode caf')
        self.assertEqual(eb.clean_text(float('nan')), 'nan')  # str(x) như notebook

    def test_numeric_features(self):
        features = eb.numeric_features('Hello!', 'URGENT: visit https://a.b and http://c.d NOW! A $5 #1 & 50% ^^*')
        self.assertEqual(features, {'subject_length': 6, 'text_length': 63, 'num_exclamations': 1,
                                    'num_uppercase_words': 2, 'num_urls': 2, 'num_special_chars': 7})

    def test_nltk_missing_message(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name.startswith('nltk'):
                raise ImportError('No module named nltk')
            return real_import(name, *args, **kwargs)
        with mock.patch('builtins.__import__', side_effect=fake_import):
            with self.assertRaises(RuntimeError) as caught:
                eb.require_nltk()
            self.assertIn('temporary dependency', str(caught.exception))
            with redirect_stderr(StringIO()) as err:
                code = rep.main(['--data', 'missing', '--output', 'unused'])
        self.assertEqual(code, 3)
        self.assertIn('nltk', err.getvalue())


@needs_nltk
class FilterTest(unittest.TestCase):
    def test_row_filters_and_acceptance(self):
        frame = synthetic_dataset(120, 0)
        extra = pd.DataFrame([{'subject': frame.subject[0], 'text': frame.text[0], 'label': 1},  # trùng
                              {'subject': '   ', 'text': 'x', 'label': 0},                       # subject rỗng
                              {'subject': 's', 'text': np.nan, 'label': 0},                      # text thiếu
                              {'subject': 's2', 'text': 't2', 'label': 'oops'}])                 # nhãn hỏng
        prepared, info = eb.prepare_dataset(pd.concat([frame, extra], ignore_index=True))
        self.assertEqual((info['rows_read'], info['rows_numeric_label'], info['rows_non_empty'], info['rows']),
                         (124, 123, 121, 120))
        self.assertEqual(info['duplicates_removed'], 1)
        self.assertTrue(info['accepted'])
        self.assertEqual(list(prepared.index), list(range(120)))
        self.assertTrue(set(eb.FEATURE_COLUMNS) <= set(prepared.columns))

    def test_rejections(self):
        _, info = eb.prepare_dataset(synthetic_dataset(99, 0))
        self.assertEqual(info['skip_reasons'], ['not enough rows'])
        _, info = eb.prepare_dataset(synthetic_dataset(200, 0, positives=19))
        self.assertEqual(info['skip_reasons'], ['imbalanced classes'])
        _, info = eb.prepare_dataset(synthetic_dataset(150, 0, positives=0))
        self.assertEqual(info['skip_reasons'], ['missing class 0 or 1', 'imbalanced classes'])

    def test_precomputed_disagreements(self):
        frame = synthetic_dataset(120, 1)
        good, _ = eb.prepare_dataset(frame)
        archive = frame.merge(good[['subject', 'text'] + list(eb.FEATURE_COLUMNS)], on=['subject', 'text'])
        archive.loc[0, 'num_urls'] += 1
        archive.loc[1, 'text_clean'] = 'different'
        prepared, _ = eb.prepare_dataset(rep._rename_precomputed(archive))
        counts = rep.precomputed_disagreements(prepared)
        self.assertEqual(counts['num_urls'], 1)
        self.assertEqual(counts['text_clean'], 1)
        self.assertEqual(sum(counts.values()), 2)


class PipelineTest(unittest.TestCase):
    def test_models_and_columns(self):
        models = eb.load_models(28)
        self.assertEqual(list(models), list(eb.MODELS))
        self.assertEqual(models['SVM'].get_params()['kernel'], 'linear')
        self.assertEqual(models['SVM'].C, 0.05)
        self.assertEqual(models['RF'].random_state, 28)
        nb = eb.build_transformer(models['NB'])
        self.assertEqual([name for name, _, _ in nb.transformers], ['subject_tfidf', 'text_tfidf'])
        self.assertTrue(all(t.norm is None for _, t, _ in nb.transformers))
        other = eb.build_transformer(models['LR'])
        self.assertEqual([name for name, _, _ in other.transformers], ['subject_tfidf', 'text_tfidf', 'numerical'])
        self.assertEqual(other.transformers[0][1].norm, 'l2')
        self.assertEqual(other.transformers[0][1].max_features, 2000)
        self.assertEqual(other.transformers[1][1].max_features, 5000)
        self.assertIsInstance(other.transformers[2][1], StandardScaler)
        self.assertEqual(other.transformers[2][2], list(eb.NUMERIC_COLUMNS))
        self.assertIsInstance(eb.build_pipeline(models['NB'])[-1], MultinomialNB)


def make_mega_blob(plaintext, seed=0):
    """Mã hoá như mega: khoá 8 word = (key ^ nonce/mac), AES-CTR, meta-MAC gập từ CBC-MAC theo chunk."""
    rng = np.random.default_rng(seed)
    key_words = [int(x) for x in rng.integers(0, 2 ** 32, 4, dtype=np.uint64)]
    nonce = [int(x) for x in rng.integers(0, 2 ** 32, 2, dtype=np.uint64)]
    key = dl.from_words(key_words)
    Cipher, algorithms, modes = dl._crypto()
    encryptor = Cipher(algorithms.AES(key), modes.CTR(dl.from_words(nonce + [0, 0]))).encryptor()
    cipher = encryptor.update(plaintext) + encryptor.finalize()
    # meta-MAC tham chiếu, cài đặt độc lập từng khối 16 byte (như script đã kiểm trên archive thật)

    def ecb(block):
        e = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
        return e.update(block) + e.finalize()
    file_mac = b'\0' * 16
    for start, length in dl.chunk_bounds(len(plaintext)):
        mac = dl.from_words([nonce[0], nonce[1], nonce[0], nonce[1]])
        block = plaintext[start:start + length]
        block += b'\0' * (-len(block) % 16)
        for i in range(0, len(block), 16):
            mac = ecb(bytes(a ^ b for a, b in zip(mac, block[i:i + 16])))
        file_mac = ecb(bytes(a ^ b for a, b in zip(file_mac, mac)))
    m = dl.to_words(file_mac)
    meta_mac = [m[0] ^ m[1], m[2] ^ m[3]]
    link_words = [key_words[0] ^ nonce[0], key_words[1] ^ nonce[1], key_words[2] ^ meta_mac[0],
                  key_words[3] ^ meta_mac[1]] + nonce + meta_mac
    encoded = dl.base64.urlsafe_b64encode(struct.pack('>8I', *link_words)).decode().rstrip('=')
    return cipher, f'https://mega.nz/file/AbCd123_#{encoded}'


class MegaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # 3 chunk đủ + một phần (128K + 256K + 384K + lẻ) để thử ranh giới chunk
        self.plain = np.random.default_rng(1).integers(0, 256, 0x20000 * 6 + 1234, dtype=np.uint8).tobytes()
        self.cipher, self.link = make_mega_blob(self.plain)

    def test_decrypt_and_verify(self):
        file_id, key, nonce, meta_mac = dl.parse_link(self.link)
        self.assertEqual(file_id, 'AbCd123_')
        sha = hashlib.sha256(self.plain).hexdigest()
        pieces = [self.cipher[i:i + 70001] for i in range(0, len(self.cipher), 70001)]  # mảnh lệch ranh giới
        part = self.tmp / 'out.part'
        self.assertEqual(dl.decrypt_to_file(pieces, key, nonce, meta_mac, len(self.plain), sha, part), sha)
        self.assertEqual(part.read_bytes(), self.plain)
        self.assertEqual(dl.verify_file(part, key, nonce, meta_mac, len(self.plain), sha), sha)

    def test_tampered_blob_rejected_and_removed(self):
        _, key, nonce, meta_mac = dl.parse_link(self.link)
        bad = bytearray(self.cipher)
        bad[0x20000 * 3 + 5] ^= 1
        part = self.tmp / 'bad.part'
        with self.assertRaises(dl.VerificationError):
            dl.decrypt_to_file([bytes(bad)], key, nonce, meta_mac, len(self.plain), None, part)
        self.assertFalse(part.exists())
        with self.assertRaises(dl.VerificationError):
            dl.decrypt_to_file([self.cipher], key, nonce, meta_mac, len(self.plain), '0' * 64, part)
        self.assertFalse(part.exists())

    def test_safe_extraction(self):
        import zipfile
        archive = self.tmp / 'a.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('datasets/datasets_ML/Good.csv', 'subject,text,label\n')
            z.writestr('datasets/datasets_ML/Caripoti (not processed)/x.csv', 'x')
            z.writestr('datasets/datasets_BERT/Good.csv', 'bert')
        out = self.tmp / 'out'
        first = dl.extract(archive, out)
        self.assertEqual(sorted(first), ['Good.csv'])
        self.assertEqual(dl.extract(archive, out), first)  # idempotent
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['Good.csv'])
        evil = self.tmp / 'evil.zip'
        with zipfile.ZipFile(evil, 'w') as z:
            z.writestr('datasets/datasets_ML/..evil.csv', 'x')
        with self.assertRaises(dl.VerificationError):
            dl.extract(evil, self.tmp / 'out2')

    def test_existing_zip_with_wrong_hash_is_refused_without_network(self):
        out = self.tmp / 'dl'
        out.mkdir()
        (out / dl.ZIP_NAME).write_bytes(b'not the archive')
        with mock.patch.object(dl, 'download', side_effect=AssertionError('network used')), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
            code = dl.main(['--out-dir', str(out)])
        self.assertEqual(code, 2)
        self.assertIn('delete', err.getvalue())

    def _patched_archive(self, expected):
        import io
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as z:
            z.writestr('datasets/datasets_ML/A.csv', 'subject,text,label\na,b,1\n')
            z.writestr('datasets/datasets_ML/B.csv', 'subject,text,label\nc,d,0\n')
            z.writestr('datasets/datasets_BERT/A.csv', 'bert')
        plain = buffer.getvalue()
        _, link = make_mega_blob(plain, seed=3)
        source = self.tmp / 'source.zip'
        source.write_bytes(plain)
        patches = [mock.patch.object(dl, 'LINK', link), mock.patch.object(dl, 'ZIP_SIZE', len(plain)),
                   mock.patch.object(dl, 'ZIP_SHA256', hashlib.sha256(plain).hexdigest()),
                   mock.patch.object(dl, 'EXPECTED_CSVS', expected),
                   mock.patch.object(dl, 'download', side_effect=AssertionError('network used'))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return source, plain

    def run_dl(self, *args):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = dl.main(list(args))
        return code, out.getvalue() + err.getvalue()

    def test_from_zip_success(self):
        source, _ = self._patched_archive(('A.csv', 'B.csv'))
        out = self.tmp / 'dl'
        code, log = self.run_dl('--out-dir', str(out), '--from-zip', str(source))
        self.assertEqual(code, 0, log)
        self.assertEqual(sorted(p.name for p in (out / 'datasets_ML').iterdir()), ['A.csv', 'B.csv'])
        manifest = rep.json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['datasets_ML'], {name: dl.file_sha256(out / 'datasets_ML' / name)
                                                   for name in ('A.csv', 'B.csv')})
        self.assertEqual((out / dl.ZIP_NAME).read_bytes(), source.read_bytes())

    def test_from_zip_tampered_source(self):
        source, plain = self._patched_archive(('A.csv', 'B.csv'))
        tampered = bytearray(plain)
        tampered[len(plain) // 2] ^= 1
        source.write_bytes(bytes(tampered))
        out = self.tmp / 'dl'
        code, log = self.run_dl('--out-dir', str(out), '--from-zip', str(source))
        self.assertEqual(code, 2, log)
        self.assertEqual(list(out.iterdir()), [])

    def test_from_zip_missing_expected_csv(self):
        source, _ = self._patched_archive(('A.csv', 'B.csv', 'C.csv'))
        code, log = self.run_dl('--out-dir', str(self.tmp / 'dl'), '--from-zip', str(source))
        self.assertEqual(code, 2, log)
        self.assertIn('C.csv', log)

    def test_network_error_leaves_nothing(self):
        out = self.tmp / 'dl'
        with mock.patch.object(dl, 'download', side_effect=OSError('offline')), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            code = dl.main(['--out-dir', str(out)])
        self.assertEqual(code, 1)
        self.assertEqual(list(out.iterdir()), [])


@needs_nltk
class ReplicationRunTest(unittest.TestCase):
    """2 dataset × 1 seed (+ 1 dataset bị loại), chạy trong tiến trình (--jobs 1)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = self.tmp / 'data'
        self.data.mkdir()
        # Dùng tên file thật để so được với các ô Enron-v2 / Ling-v2 của bảng 2.
        synthetic_dataset(140, 2).to_csv(self.data / 'Giri_EnronSpamSubset.csv', index=False)
        synthetic_dataset(120, 3, positives=30).to_csv(self.data / 'Giri_LingSpam.csv', index=False)
        synthetic_dataset(150, 4, positives=0).to_csv(self.data / 'OnlyLegit.csv', index=False)
        self.output = self.tmp / 'runs' / 'out'

    def run_main(self, *extra):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = rep.main(['--data', str(self.data), '--output', str(self.output), '--jobs', '1',
                             '--seeds', '7', *extra])
        return code, out.getvalue() + err.getvalue()

    def test_end_to_end_resume_and_mismatch(self):
        code, log = self.run_main()
        self.assertEqual(code, 0, log)
        raw = pd.read_csv(self.output / 'results_raw.csv')
        self.assertEqual(len(raw), 2 * 2 * 5)
        self.assertEqual(list(raw.columns), rep.RAW_COLUMNS)
        self.assertTrue((raw.tn + raw.fp + raw.fn + raw.tp == raw.n_test).all())
        self.assertEqual(set(raw.trained_on), {'Enron-v2', 'Ling-v2'})
        # Split stratified 70/30: Enron-v2 140 dòng -> 98/42, Ling-v2 120 dòng -> 84/36.
        sizes = {'Enron-v2': (98, 42), 'Ling-v2': (84, 36)}
        for name, (n_train, n_test) in sizes.items():
            self.assertTrue((raw[raw.trained_on == name].n_train == n_train).all())
            self.assertTrue((raw[raw.tested_on == name].n_test == n_test).all())
        for model in eb.MODELS:
            matrix = pd.read_csv(self.output / f'f1_matrix_{model}.csv', index_col=0)
            self.assertEqual(list(matrix.index), ['Enron-v2', 'Ling-v2'])
            self.assertEqual(list(matrix.columns), ['Enron-v2', 'Ling-v2', 'average_drop'])
        comparison = pd.read_csv(self.output / 'comparison_to_paper.csv')
        self.assertEqual(len(comparison), 5 * 64)  # mọi ô của 5 model ML
        self.assertEqual(int((comparison.n_seeds > 0).sum()), 5 * 4)
        manifest = rep.json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(manifest['skipped_datasets'], {'OnlyLegit': ['missing class 0 or 1', 'imbalanced classes']})
        self.assertIn('nltk', manifest['config']['versions'])
        self.assertFalse(manifest['datasets']['Enron-v2']['matches_paper_table1'])
        self.assertFalse(manifest['datasets']['Ling-v2']['matches_paper_table1'])
        self.assertEqual(set(manifest['config']['code_sha256']), set(rep.CODE_FILES))
        self.assertFalse((self.output / 'lock').exists())
        self.assertFalse(list(self.output.rglob('*.pkl')))

        # Resume: chỉ job bị xoá được chạy lại, kết quả giống hệt.
        (self.output / 'jobs' / 'Ling-v2__seed7.csv').unlink()
        calls = []
        real = rep.run_job

        def counting(name, seed, prepared, rf_n_jobs=-2):
            calls.append((name, seed))
            return real(name, seed, prepared, rf_n_jobs)
        with mock.patch.object(rep, 'run_job', side_effect=counting):
            code, log = self.run_main()
        self.assertEqual(code, 0, log)
        self.assertEqual(calls, [('Ling-v2', 7)])
        pd.testing.assert_frame_equal(pd.read_csv(self.output / 'results_raw.csv'), raw)

        # Dữ liệu đổi -> từ chối, không chạy job nào.
        synthetic_dataset(140, 9).to_csv(self.data / 'Giri_EnronSpamSubset.csv', index=False)
        with mock.patch.object(rep, 'run_job', side_effect=AssertionError('must not train')):
            code, log = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn('different configuration', log)

    def test_matches_paper_table1_when_counts_equal(self):
        synthetic = {'Enron-v2': (140, 70, 70), 'Ling-v2': (120, 30, 90)}
        with mock.patch.dict(rep.PAPER_TABLE1, synthetic):
            for name, path in rep.discover(self.data):
                if name in synthetic:
                    _, _, info = rep.prepare_one(name, path)
                    self.assertTrue(info['matches_paper_table1'], name)

    def test_failed_job_recorded_and_resumed(self):
        real = rep.run_job

        def failing(name, seed, prepared, rf_n_jobs=-2):
            if (name, seed) == ('Ling-v2', 7):
                raise RuntimeError('boom')
            return real(name, seed, prepared, rf_n_jobs)
        with mock.patch.object(rep, 'run_job', side_effect=failing):
            code, log = self.run_main()
        self.assertEqual(code, 1, log)
        manifest = rep.json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertEqual([f['job'] for f in manifest['failed_jobs']], ['Ling-v2__seed7'])
        self.assertEqual(manifest['missing_jobs'], ['Ling-v2__seed7'])
        self.assertTrue((self.output / 'jobs' / 'Enron-v2__seed7.csv').exists())
        self.assertFalse((self.output / 'results_raw.csv').exists())
        code, log = self.run_main()
        self.assertEqual(code, 0, log)
        manifest = rep.json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'complete')

    def test_code_or_seed_mismatch_refused(self):
        config = rep.config_record(rep.discover(self.data), [7])
        self.assertEqual(rep.claim_output(self.output, config), 'new')
        self.assertEqual(rep.claim_output(self.output, config), 'resume')
        changed = {**config, 'code_sha256': {**config['code_sha256'], 'ephishgen_baseline.py': '0' * 64}}
        with self.assertRaises(rep.ConfigMismatch):
            rep.claim_output(self.output, changed)
        with self.assertRaises(rep.ConfigMismatch):
            rep.claim_output(self.output, {**config, 'seeds': [7, 28]})
        with self.assertRaises(rep.ConfigMismatch):  # không ghi vào thư mục con của một run khác
            rep.claim_output(self.output / 'nested', config)
        other = self.tmp / 'not_empty'
        other.mkdir()
        (other / 'x.txt').write_text('x')
        with self.assertRaises(rep.ConfigMismatch):
            rep.claim_output(other, config)

    def test_lock_refuses_second_process(self):
        config = rep.config_record(rep.discover(self.data), [7])
        rep.claim_output(self.output, config)
        (self.output / 'lock').write_text('pid=1')
        code, log = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn('another process', log)


class ArchiveManifestTest(unittest.TestCase):
    def test_csv_matches_extracted(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        data = tmp / 'datasets_ML'
        data.mkdir()
        synthetic_dataset(20, 0).to_csv(data / 'Giri_LingSpam.csv', index=False)
        synthetic_dataset(20, 1).to_csv(data / 'Giri_EnronSpamSubset.csv', index=False)
        hashes = {'Giri_LingSpam.csv': rep.file_sha256(data / 'Giri_LingSpam.csv'),
                  'Giri_EnronSpamSubset.csv': '0' * 64}
        (tmp / 'manifest.json').write_text(rep.json.dumps({'zip': dl.ZIP_NAME, 'zip_sha256': dl.ZIP_SHA256,
                                                             'datasets_ML': hashes}), encoding='utf-8')
        record = rep._archive_manifest(data, rep.config_record(rep.discover(data), [7]))
        self.assertEqual(record['csv_matches_extracted'], {'Giri_LingSpam.csv': True,
                                                           'Giri_EnronSpamSubset.csv': False})
        self.assertEqual(record['zip_sha256'], dl.ZIP_SHA256)


class ComparisonMathTest(unittest.TestCase):
    def test_compare_and_drop(self):
        rows = []
        for seed, (a, b, c, d) in zip((7, 28), ((0.90, 0.50, 0.40, 0.80), (0.94, 0.54, 0.42, 0.84))):
            for trained, tested, f1 in (('A', 'A', a), ('A', 'B', b), ('B', 'A', c), ('B', 'B', d)):
                rows.append({'trained_on': trained, 'tested_on': tested, 'model': 'LR', 'seed': seed, 'f1': f1})
        raw = pd.DataFrame(rows)
        paper = pd.DataFrame({'model': ['LR', 'LR', 'LR', 'DistilBERT'], 'trained_on': ['A', 'A', 'C', 'A'],
                              'tested_on': ['A', 'B', 'C', 'A'], 'f1': [0.91, 0.55, 0.9, 0.99]})
        result = rep.compare_to_paper(raw, paper).set_index(['trained_on', 'tested_on'])
        self.assertEqual(len(result), 3)  # DistilBERT không thuộc 5 model ML
        self.assertAlmostEqual(result.loc[('A', 'A'), 'our_mean_f1'], 0.92)
        self.assertAlmostEqual(result.loc[('A', 'A'), 'our_std_f1'], np.std([0.90, 0.94], ddof=1))
        self.assertAlmostEqual(result.loc[('A', 'A'), 'delta'], 0.01)
        self.assertFalse(result.loc[('A', 'A'), 'flag'])
        self.assertAlmostEqual(result.loc[('A', 'B'), 'delta'], -0.03)
        self.assertTrue(result.loc[('A', 'B'), 'flag'])
        self.assertEqual(result.loc[('C', 'C'), 'n_seeds'], 0)
        self.assertFalse(result.loc[('C', 'C'), 'flag'])
        matrix = rep.f1_matrix(raw, 'LR', ['A', 'B'])
        self.assertAlmostEqual(matrix.loc['A', 'average_drop'], 0.92 - 0.52)
        self.assertAlmostEqual(matrix.loc['B', 'average_drop'], 0.82 - 0.41)
        paper_drop = pd.DataFrame({'model': ['LR', 'LR', 'NB', 'DistilBERT'], 'trained_on': ['A', 'C', 'A', 'A'],
                                   'average_drop': [0.35, 0.2, 0.3, 0.1]})
        drop = rep.compare_avg_drop({'LR': matrix}, paper_drop)
        self.assertEqual(list(zip(drop.model, drop.trained_on)), [('LR', 'A'), ('LR', 'C')])
        self.assertAlmostEqual(drop.our_average_drop.iloc[0], 0.40)
        self.assertAlmostEqual(drop.delta.iloc[0], 0.40 - 0.35)  # ours - paper
        self.assertTrue(np.isnan(drop.our_average_drop.iloc[1]) and np.isnan(drop.delta.iloc[1]))
        diagonal = rep.diagonal_summary(raw.assign(model='MLP')).set_index('model')
        self.assertAlmostEqual(diagonal.loc['MLP', 'our_mean_f1'], np.mean([0.90, 0.80, 0.94, 0.84]))
        self.assertEqual(diagonal.loc['MLP', 'n_evaluations'], 4)
        self.assertEqual(diagonal.loc['MLP', 'paper_mean_text'], 0.977)

    def test_paper_table_reference(self):
        paper = pd.read_csv(rep.PAPER_TABLE)
        self.assertEqual(len(paper), 6 * 64)
        self.assertEqual(sorted(paper.model.unique()), sorted(list(eb.MODELS) + ['DistilBERT']))
        self.assertEqual(sorted(paper.trained_on.unique()), sorted(rep.PAPER_ORDER))
        self.assertEqual(sorted(paper.tested_on.unique()), sorted(rep.PAPER_ORDER))
        drop = pd.read_csv(rep.PAPER_AVG_DROP)
        for record in drop.itertuples():
            cells = paper[(paper.model == record.model) & (paper.trained_on == record.trained_on)]
            diag = cells[cells.tested_on == record.trained_on].f1.iloc[0]
            off = cells[cells.tested_on != record.trained_on].f1.mean()
            self.assertAlmostEqual(diag - off, record.average_drop, delta=0.011)
        diag = paper[(paper.trained_on == paper.tested_on)].groupby('model').f1.mean()
        self.assertAlmostEqual(diag['MLP'], 0.977, delta=0.005)
        self.assertAlmostEqual(diag['RF'], 0.978, delta=0.005)


if __name__ == '__main__':
    unittest.main()
