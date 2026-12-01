"""Test offline cho phishfuzzer_test.py và download_phishfuzzer.py (pha 3b, PhishFuzzer): hai trục .eml (URL, Sender),
không thêm URL hai lần, Sender thiếu/không parse được, phạm vi theo nguồn, kiểm near trên token của chính bộ làm sạch
export (có đối chứng dương) và lan truyền seed_excluded, spam tách khỏi FPR, seed_agreement, ghim hash khi tải, và một
lần chạy tổng hợp đầy đủ (chạy tiếp, dữ liệu bị sửa, cấu hình khác, tái lập lệch). Không cần mạng; test chạy toàn bộ
cần nltk (bỏ qua khi thiếu)."""
import email
import email.policy
import gzip
import hashlib
import json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import download_ephishllm as dl  # noqa: E402
import download_phishfuzzer as dlf  # noqa: E402
import ephishgen_baseline as eb  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
import external_test as et  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402
import test_ephishllm_external as base  # noqa: E402  (build_world của 3a; không đưa TestCase của nó vào đây)

needs_nltk = base.needs_nltk
HASH_SEED = base.HASH_SEED
PHISH, LEGIT, SHARED = base.PHISH, base.LEGIT, base.SHARED
SPAMWORDS = 'offer discount free winner prize cheap deal limited buy sale shipping exclusive'.split()


def quiet(function, *args, **kwargs):
    return base.quiet(function, *args, **kwargs)


def parse(raw):
    return email.message_from_bytes(raw, policy=email.policy.compat32)


def record(number, kind_type, source, subject, body, sender='Alice <alice@example.net>', urls=None,
           language='en', original=None, entity=None, length=None):
    data = {'No.': number, 'Subject': subject, 'Body': body, 'Sender': sender, 'URL': urls, 'File': None,
            'Type': kind_type, 'Created by': 'Human', 'Source': source, 'Year': 2025, 'Motivation': 'Unknown',
            'Language': language}
    if original is not None:
        data.update({'Original_ID': original, 'Entity_Type': entity, 'Length_Type': length})
    return data


def variants_of(seeds, start, rng):
    """6 biến thể (entity × length) cho mỗi seed, văn bản ngẫu nhiên theo lớp."""
    out, number = [], start
    for seed in seeds:
        words = {'Phishing': PHISH, 'Valid': LEGIT, 'Spam': SPAMWORDS}[seed['Type']]
        for entity in pf.ENTITY_TYPES:
            for length in pf.LENGTH_TYPES:
                body = base.sentence(rng, words, {'short': 15, 'medium': 25, 'long': 40}[length])
                urls = seed['URL']
                if urls and length == 'long':
                    body += f' Visit {urls[0]} today.'
                out.append(record(number, seed['Type'], 'Synthetic Entity-Seed Expansion 2026',
                                  base.sentence(rng, words, 3), body, seed['Sender'], urls, seed['Language'],
                                  seed['No.'], entity, length))
                number += 1
    return out


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class EmlTest(unittest.TestCase):
    def test_urls_axis_appends_only_missing_urls_once(self):
        body = 'Please log in at https://known.example/login now.'
        result, appended = pf.append_urls(body, ['https://known.example/login', 'https://new.example/a',
                                                 'https://new.example/a', ' https://other.example/b ', ''])
        self.assertEqual(appended, 2)
        self.assertEqual(result, body + '\n\nhttps://new.example/a\nhttps://other.example/b\n')
        self.assertEqual(result.count('https://known.example/login'), 1)
        self.assertEqual(pf.append_urls(body, None), (body, 0))
        self.assertEqual(pf.append_urls(body, ['https://known.example/login']), (body, 0))

    def test_record_emails_axes(self):
        rec = record(1, 'Phishing', 'Manual', 'Verify', 'Click the link.', 'Bank <alert@bank-secure.example>',
                     ['https://bad.example/x'])
        emails, info = pf.record_emails(rec)
        self.assertEqual(set(emails), set(pf.VARIANTS))
        self.assertEqual(info, {'urls_listed': 1, 'urls_appended': 1, 'sender_status': 'ok'})
        primary = parse(emails[('urls', 'sender')])
        self.assertEqual([k for k, _ in primary.items()], ['From', 'To', 'Date', 'Subject', 'MIME-Version',
                                                           'Content-Type'])
        self.assertEqual(primary['From'], 'Bank <alert@bank-secure.example>')
        self.assertEqual((primary['To'], primary['Date']), (dict(et.ENVELOPE_HEADERS)['To'],
                                                            dict(et.ENVELOPE_HEADERS)['Date']))
        self.assertIn(b'https://bad.example/x', emails[('urls', 'bare')])
        self.assertNotIn(b'https://bad.example/x', emails[('body_only', 'sender')])
        bare = parse(emails[('body_only', 'bare')])
        self.assertEqual([k for k, _ in bare.items()], ['Subject', 'MIME-Version', 'Content-Type'])
        # body_only+bare là đúng email strip+bare của 3a
        self.assertEqual(emails[('body_only', 'bare')], et.build_eml('Verify', 'Click the link.', 'bare'))
        # E-PhishGen chỉ đọc subject/body: field giống hệt giữa hai biến thể header
        for u in pf.URL_AXIS:
            self.assertEqual(iap.extract_fields(emails[(u, 'sender')])[:2], iap.extract_fields(emails[(u, 'bare')])[:2])

    def test_sender_fallback_and_encoding(self):
        self.assertEqual(pf.sender_header(None), (pf.FALLBACK_SENDER, 'missing'))
        self.assertEqual(pf.sender_header('  \n '), (pf.FALLBACK_SENDER, 'missing'))
        unparsable = ['Order Inquiry from Varelt SRL Peru', 'noat <nobody>']
        if iap.getaddresses_is_strict():  # parseaddr không strict (python.org 3.11.2, .venv) lấy địa chỉ đầu
            unparsable.append('x <a@b.example>, y <c@d.example>')
        for bad in unparsable:
            self.assertEqual(pf.sender_header(bad), (pf.FALLBACK_SENDER, 'unparsable'), bad)
        value, status = pf.sender_header('Ærlig Bånk <post@bank.example.no>')
        self.assertEqual(status, 'encoded')
        self.assertTrue(value.isascii())
        raw = pf.build_eml('Hei', 'Tekst\n', 'sender', value)
        decoded = str(email.header.make_header(email.header.decode_header(parse(raw)['From'])))
        self.assertEqual(decoded, 'Ærlig Bånk <post@bank.example.no>')
        # Xuống dòng trong Sender không chèn được header
        value, status = pf.sender_header('Mallory <m@evil.example>\nBcc: victim@example.org')
        raw = pf.build_eml('s', 'b\n', 'sender', value)
        self.assertNotIn('Bcc', [k for k, _ in parse(raw).items()])
        _, info = pf.record_emails(record(1, 'Valid', 'Manual', 's', 'b', sender=None))
        self.assertEqual(info['sender_status'], 'missing')
        emails, _ = pf.record_emails(record(1, 'Valid', 'Manual', 's', 'b', sender=None))
        self.assertEqual(parse(emails[('urls', 'sender')])['From'], pf.FALLBACK_SENDER)

    def test_build_eml_rejects_unknown_header_and_raw_sender(self):
        with self.assertRaises(ValueError):
            pf.build_eml('s', 'b', 'envelope', 'a@b.example')
        with self.assertRaises(ValueError):
            pf.build_eml('s', 'b', 'sender', 'Ærlig <a@b.example>')


class ScopeTest(unittest.TestCase):
    def test_source_family(self):
        cases = {'Manual': 'manual', 'Warranted SPAM Archive 05-2023.zip Email 3': 'warranted',
                 'WarrantedSpamDataset': 'warranted', 'SPAM Archive 2024-12.7z Email 1': 'spam_archive',
                 'Spam Archive 2025-06.7z Email 9': 'spam_archive', 'Nazario Line 10': 'out_of_scope',
                 'CEAS_08 Line 100': 'out_of_scope', 'SpamAssassin.csv': 'out_of_scope',
                 'spam_assassin.csv': 'out_of_scope', 'Kaggle SpamAssasin.csv': 'out_of_scope'}
        for source, family in cases.items():
            self.assertEqual(pf.source_family(source), family, source)
        with self.assertRaises(pf.ConfigMismatch):
            pf.source_family('Some New Corpus')

    def test_scope_by_seed_source(self):
        rng = np.random.default_rng(0)
        seeds = [record(1, 'Phishing', 'Manual', 's', 'b'), record(2, 'Spam', 'WarrantedSpamDataset', 's', 'b'),
                 record(3, 'Phishing', 'Nazario Line 4', 's', 'b'), record(4, 'Spam', 'Spam Archive 2025-06.7z Email 1',
                                                                            's', 'b'),
                 record(5, 'Valid', 'Kaggle SpamAssasin.csv', 's', 'b')]
        scope = pf.scope_records(seeds, variants_of(seeds, 6, rng)).set_index('No.')
        self.assertEqual(scope.loc[[1, 2, 4], 'scope'].tolist(), ['in_scope'] * 3)
        self.assertEqual(scope.loc[[3, 5], 'scope'].tolist(), ['source_out_of_scope'] * 2)
        by_seed = scope[scope.kind == 'rephrased'].groupby('Original_ID').scope.unique().map(list).to_dict()
        self.assertEqual(by_seed, {1: ['in_scope'], 2: ['variant_out_of_scope'], 3: ['source_out_of_scope'],
                                   4: ['variant_out_of_scope'], 5: ['source_out_of_scope']})
        self.assertTrue((scope[scope.kind == 'rephrased'].seed_Source != 'Synthetic Entity-Seed Expansion 2026').all())
        with self.assertRaises(pf.ConfigMismatch):
            pf.scope_records([record(1, 'Valid', 'WarrantedSpamDataset', 's', 'b')], [])


class OverlapTest(unittest.TestCase):
    """Exact, near (token của bộ làm sạch export, đối chứng dương), seed_excluded, trùng nội bộ, email ngắn."""
    BODY_ONLY_EXACT = ('Invoice ready', 'Please find the invoice for this month attached here\n')
    NEAR_BODY = 'alpha bravo charlie delta echo foxtrot golf hotel'
    NEAR_URLS = [f'https://u{i}.example/p{i}' for i in range(8)]

    def setUp(self):
        from pipeline_cache import _process
        self.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(1)
        self.exact = ('Account notice', 'Your account needs attention today please respond quickly to us\n')
        self.long_body = base.sentence(rng, PHISH, 40) + '\n'
        exported = {'train': [et.build_eml(*self.exact, 'envelope'),
                              et.build_eml('Other', 'completely unrelated words ' * 5, 'bare')],
                    'validation': [et.build_eml('Report', self.long_body, 'envelope')],
                    'test': [et.build_eml('Lunch', base.sentence(rng, LEGIT, 30), 'bare'),
                             et.build_eml(*self.BODY_ONLY_EXACT, 'bare'),
                             et.build_eml('Xray Whiskey', self.NEAR_BODY + '\n\n' + '\n'.join(self.NEAR_URLS) + '\n',
                                          'bare')]}
        self.export = self.tmp / 'export'
        self.export.mkdir()
        for split, raws in exported.items():
            pd.DataFrame({'RecordId': [f'{split}{i}' for i in range(len(raws))],
                          'Source': [f'src_{split}'] * len(raws),
                          '_dedup_key': [_process((r, 'identity', False))['_dedup_key'] for r in raws]}).to_csv(
                self.export / f'{split}_metadata.csv', index=False)
            with gzip.open(self.export / f'text_{split}.jsonl.gz', 'wt', encoding='utf-8') as handle:
                for raw in raws:
                    handle.write(json.dumps(_process((raw, 'features', False))['_clean_text']) + '\n')
        self.rng = rng

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def prepare(self, seeds, variants):
        output = self.tmp / 'out'
        output.mkdir()
        summary, _ = quiet(pf.run_prepare, output, seeds, variants, self.export, 1)
        rows = pd.read_csv(output / 'rows.csv').set_index('No.')
        excluded = pd.read_csv(output / 'excluded.csv').set_index('No.')
        return summary, rows, excluded

    def test_exact_near_seed_excluded_internal_and_short(self):
        # Đối chứng dương: cùng Subject/body với validation0 nhưng thêm dấu câu (khoá dedup giữ dấu câu nên khác, còn
        # bộ làm sạch bỏ dấu câu nên token giống hệt), Sender khác và hai URL (bản urls thêm token urltoken): chỉ kiểm
        # near trên token của bộ làm sạch export mới bắt được.
        seeds = [record(1, 'Phishing', 'Manual', *self.exact, sender=None),                         # exact (train0)
                 record(2, 'Phishing', 'Manual', 'Report', self.long_body.rstrip('\n') + ' !!!\n',
                        'Ops <ops@x.example>', ['https://a.example/1', 'https://b.example/2']),     # near
                 record(3, 'Valid', 'Manual', 'Hi', 'Short note', language='no'),                   # ngắn, giữ
                 record(4, 'Valid', 'Manual', 'Budget', base.sentence(self.rng, LEGIT, 30)),        # giữ
                 record(5, 'Valid', 'Manual', 'Hi', 'Short note', language='no'),                   # trùng nội bộ 3
                 record(6, 'Spam', 'WarrantedSpamDataset', 'Sale', base.sentence(self.rng, SPAMWORDS, 20))]
        variants = variants_of(seeds[:2], 7, self.rng)
        summary, rows, excluded = self.prepare(seeds, variants)
        self.assertEqual(excluded.loc[1, 'reason'], 'exact_iap')
        self.assertEqual((excluded.loc[1, 'matched_RecordId'], excluded.loc[1, 'matched_split']), ('train0', 'train'))
        self.assertEqual(excluded.loc[2, 'reason'], 'near_iap')
        self.assertEqual(excluded.loc[2, 'matched_RecordId'], 'validation0')
        self.assertEqual(excluded.loc[2, 'containment'], 1.0)             # body_only khớp trọn
        self.assertEqual(excluded.loc[2, 'matched_variant'], 'body_only')
        self.assertEqual(excluded.loc[5, 'reason'], 'internal_duplicate')
        self.assertEqual(int(excluded.loc[5, 'duplicate_of']), 3)
        seed_excluded = excluded[excluded.reason == 'seed_excluded']
        self.assertEqual(sorted(seed_excluded.Original_ID.unique().tolist()), [1, 2])
        self.assertEqual(len(seed_excluded), 12)
        self.assertEqual(set(seed_excluded.seed_reason), {'exact_iap', 'near_iap'})
        self.assertEqual(rows.loc[[3, 4, 6], 'kept'].tolist(), [True, True, True])
        self.assertTrue(rows.loc[3, 'near_check_skipped'])
        self.assertEqual(summary['excluded_by_reason'], {'exact_iap': 1, 'internal_duplicate': 1, 'near_iap': 1,
                                                         'seed_excluded': 12})
        self.assertEqual(summary['kept_spam_by_family'], {'warranted': 1})

    def test_exact_any_variant_and_near_through_appended_urls(self):
        # Khoá dedup chỉ gồm Subject/body (header không vào khoá), nên trục URL là trục duy nhất làm khoá khác nhau:
        # seed 1 có Sender thật và một URL được thêm vào bản urls; chỉ khoá của bản body_only trùng test1.
        # Seed 2: Subject khác test2 (khoá khác); text body_only chỉ có 1/3 shingle trong test2, text urls (thêm 8
        # dòng URL -> urltoken) có 9/11 shingle: chỉ vượt 0,8 nhờ URL được thêm.
        seeds = [record(1, 'Valid', 'Manual', *self.BODY_ONLY_EXACT, 'Billing <billing@corp.example>',
                        ['https://pay.example/inv']),
                 record(2, 'Phishing', 'Manual', 'Zulu Yankee', self.NEAR_BODY, 'Ops <ops@x.example>', self.NEAR_URLS)]
        _, rows, excluded = self.prepare(seeds, [])
        self.assertEqual((excluded.loc[1, 'reason'], excluded.loc[1, 'matched_variant'],
                          excluded.loc[1, 'matched_RecordId']), ('exact_iap', 'body_only_sender', 'test1'))
        self.assertEqual((excluded.loc[2, 'reason'], excluded.loc[2, 'matched_variant'],
                          excluded.loc[2, 'matched_RecordId']), ('near_iap', 'urls', 'test2'))
        self.assertAlmostEqual(excluded.loc[2, 'containment'], 9 / 11)
        from pipeline_cache import _process
        body_only = _process((pf.record_emails(seeds[1])[0][('body_only', 'sender')], 'features', False))
        best, _ = quiet(pf.near_overlap, self.export, {'body_only': body_only['_clean_text'].split()})[0]
        self.assertLess(best['body_only'][0], pf.NEAR_THRESHOLD)

    def test_near_tokens_are_the_export_cleaner(self):
        from pipeline_cache import _process
        raw = pf.build_eml('Can\'t Wait!', 'Visit https://x.example/a — WE\'RE ready, aren\'t we?\n', 'bare')
        self.assertEqual(pf._clean_texts([raw])[0], _process((raw, 'features', False))['_clean_text'])
        tokens = pf._clean_texts([raw])[0].split()
        self.assertIn('urltoken', tokens)
        self.assertNotEqual(tokens, et.near_tokens('Can\'t Wait! Visit https://x.example/a — WE\'RE ready, '
                                                   'aren\'t we?'))

    def test_near_check_on_variant_body(self):
        from pipeline_cache import _process
        text = _process((et.build_eml('Report', self.long_body, 'envelope'), 'features', False))['_clean_text']
        best, sizes = quiet(pf.near_overlap, self.export, {'same': text.split(), 'other': ['alpha'] * 3})[0]
        self.assertEqual(best['same'][0], 1.0)
        self.assertEqual(best['same'][1:], ('validation0', 'src_validation', 'validation'))
        self.assertNotIn('other', best)
        self.assertEqual(sizes['other'], 0)


class MetricsTest(unittest.TestCase):
    def test_spam_is_never_merged_into_fpr(self):
        types = ['Valid', 'Valid', 'Valid', 'Phishing', 'Phishing', 'Spam', 'Spam', 'Spam', 'Spam']
        scores = [0.1, 0.6, 0.2, 0.9, 0.4, 0.8, 0.9, 0.1, 0.7]
        result = pf.slice_metrics(types, scores, 0.5)
        self.assertEqual((result['n'], result['n_valid'], result['n_phishing'], result['n_spam']), (9, 3, 2, 4))
        self.assertEqual((result['TN'], result['FP'], result['FN'], result['TP']), (2, 1, 1, 1))
        self.assertAlmostEqual(result['FPR'], 1 / 3)
        self.assertEqual(result['recall'], 0.5)
        self.assertEqual((result['spam_flagged'], result['spam_flag_rate']), (3, 0.75))
        self.assertEqual((result['spam_flag_rate_ci_low'], result['spam_flag_rate_ci_high']), et.wilson(3, 4))
        self.assertEqual((result['FPR_ci_low'], result['FPR_ci_high']), et.wilson(1, 3))
        self.assertAlmostEqual(result['ROC-AUC'], 5 / 6)               # chỉ Phishing ∪ Valid
        self.assertIsNone(result['seed_agreement'])
        spam_only = pf.slice_metrics(['Spam', 'Spam'], [0.9, 0.1], 0.5)
        self.assertIsNone(spam_only['FPR'])
        self.assertIsNone(spam_only['ROC-AUC'])
        self.assertEqual(spam_only['spam_flag_rate'], 0.5)

    def test_seed_agreement(self):
        result = pf.slice_metrics(['Phishing'] * 4, [0.9, 0.2, 0.7, 0.4], 0.5, seed_scores=[0.8, 0.8, 0.1, 0.3])
        self.assertEqual((result['n_seed_pairs'], result['seed_agreed'], result['seed_agreement']), (4, 2, 0.5))
        with self.assertRaises(pf.ConfigMismatch):
            pf.slice_metrics(['Phishing'], [0.9], 0.5, seed_scores=[np.nan])

    def test_results_table_slices_and_seed_agreement(self):
        rows = pd.DataFrame({
            'No.': [1, 2, 3, 4, 10, 11, 12, 13],
            'kind': ['seed'] * 4 + ['rephrased'] * 4,
            'Original_ID': [1, 2, 3, 4, 1, 1, 2, 3],
            'Type': ['Phishing', 'Valid', 'Spam', 'Spam', 'Phishing', 'Phishing', 'Valid', 'Spam'],
            'seed_family': ['manual', 'manual', 'manual', 'warranted', 'manual', 'manual', 'manual', 'manual'],
            'Language': ['en', 'no', 'en', 'en', 'en', 'en', 'no', 'en'],
            'Lang': ['en', 'other', 'en', 'en', 'en', 'en', 'other', 'en'],
            'Entity_Type': ['', '', '', '', 'well_known', 'fabricated', 'well_known', 'fabricated'],
            'Length_Type': ['', '', '', '', 'short', 'long', 'short', 'long'], 'kept': [True] * 8})
        numbers = rows['No.'].to_numpy()
        iap_scores = {'rows': numbers}
        eph_scores = {'rows': numbers}
        values = np.array([0.9, 0.2, 0.7, 0.1, 0.8, 0.3, 0.6, 0.2])
        body_only = np.array([0.1, 0.2, 0.7, 0.1, 0.3, 0.3, 0.6, 0.9])   # điểm riêng của biến thể body_only
        other_model = np.array([0.1, 0.9, 0.2, 0.1, 0.2, 0.2, 0.9, 0.1])  # điểm riêng của EPhishGen:LR
        for u, h in pf.VARIANTS:
            iap_scores[f'MLP__{u}__{h}'] = body_only if u == 'body_only' else values
        for u in pf.URL_AXIS:
            for model in eb.MODELS:
                eph_scores[f'{model}__{u}'] = other_model if model == 'LR' else values
        scores = pf.score_table(rows, iap_scores, eph_scores, ['MLP'])
        thresholds = {'IAP': {'MLP': 0.5}, 'EPhishGen': {m: 0.5 for m in eb.MODELS}}
        results = pf.results_table(scores, thresholds, {'IAP': 'MLP', 'EPhishGen': 'MLP'})
        self.assertEqual(len(results), 6 * len(pf.VARIANTS) * len(pf.SLICES) * len(pf.LANGUAGES))
        mine = results[(results.Detector == 'IAP') & (results.url == 'urls') & (results.header == 'sender')]
        mine = mine.set_index(['Slice', 'Subslice', 'Language'])
        manual = mine.loc[('manual_seed', 'all', 'all')]
        self.assertEqual((manual.n_phishing, manual.TP, manual.n_valid, manual.FP), (1, 1, 1, 0))
        self.assertEqual((manual.n_spam, manual.spam_flagged), (1, 1))      # Spam Manual 3 bị gắn cờ
        spam = mine.loc[('spam', 'all', 'all')]
        self.assertEqual((spam.n_spam, spam.spam_flagged, spam.n_valid), (2, 1, 0))
        self.assertTrue(pd.isna(spam.FPR))
        self.assertEqual(mine.loc[('spam', 'warranted', 'all')].n_spam, 1)
        rephrased = mine.loc[('rephrased', 'all', 'all')]
        # 10 (0.8 vs seed 0.9: đồng ý), 11 (0.3 vs 0.9: khác), 12 (0.6 vs seed 0.2: khác), 13 (0.2 vs 0.7: khác)
        self.assertEqual((rephrased.n_seed_pairs, rephrased.seed_agreed), (4, 1))
        self.assertEqual(mine.loc[('rephrased', 'entity:well_known', 'all')].seed_agreed, 1)
        self.assertEqual(mine.loc[('rephrased', 'length:long', 'all')].n_seed_pairs, 2)
        self.assertEqual(mine.loc[('rephrased', 'all', 'en')].n, 3)
        # Mỗi biến thể được ghép với seed của chính nó ở cùng (url, header) và cùng model:
        # body_only: seed 1/2/3 có nhãn 0/0/1; 10 (0) và 11 (0) đồng ý, 12 (1 vs 0) khác, 13 (1 vs 1) đồng ý -> 3
        # (ghép nhầm với điểm seed của urls sẽ cho 1).
        def agreed(detector, model, url):
            row = results[(results.Detector == detector) & (results.Model == model) & (results.url == url) &
                          (results.header == 'sender') & (results.Slice == 'rephrased') &
                          (results.Subslice == 'all') & (results.Language == 'all')]
            return int(row.seed_agreed.iat[0])
        self.assertEqual(agreed('IAP', 'MLP', 'body_only'), 3)
        self.assertEqual(agreed('IAP', 'MLP', 'urls'), 1)
        self.assertEqual(agreed('EPhishGen', 'LR', 'urls'), 4)     # seed 1/2/3 nhãn 0/1/0, mọi biến thể đồng ý
        self.assertEqual(agreed('EPhishGen', 'NB', 'urls'), 1)
        primary = results[results.primary]
        self.assertEqual(sorted(set(primary.Detector + ':' + primary.Model)), ['EPhishGen:MLP', 'IAP:MLP'])
        self.assertTrue(((primary.url == 'urls') & (primary.header == 'sender')).all())


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.seed = b'[{"No.": 1}]'
        self.rephrased = b'[{"No.": 2, "Original_ID": 1}]'
        self.pins = mock.patch.multiple(dlf, SEED_SIZE=len(self.seed), SEED_SHA256=hashlib.sha256(self.seed).hexdigest(),
                                        REPHRASED_SIZE=len(self.rephrased),
                                        REPHRASED_SHA256=hashlib.sha256(self.rephrased).hexdigest())
        self.pins.start()

    def tearDown(self):
        self.pins.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_source(self, seed=None, rephrased=None):
        source = self.tmp / 'clone'
        source.mkdir(exist_ok=True)
        (source / dlf.SEED_FILE).write_bytes(self.seed if seed is None else seed)
        (source / dlf.REPHRASED_FILE).write_bytes(self.rephrased if rephrased is None else rephrased)
        return source

    def test_pins_match_the_spec(self):
        self.pins.stop()
        try:
            pins = dlf.pins()
            self.assertEqual((pins['seed']['bytes'], pins['rephrased']['bytes']), (8_218_997, 48_159_145))
            self.assertTrue(pins['seed']['sha256'].startswith('394d542e') and pins['seed']['sha256'].endswith('0765'))
            self.assertTrue(pins['rephrased']['sha256'].startswith('62f9c123') and
                            pins['rephrased']['sha256'].endswith('275d'))
            for pin in pins.values():
                self.assertEqual(pin['url'], f'https://raw.githubusercontent.com/DataPhish/PhishFuzzer/'
                                             f'2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5/{pin["file"]}')
        finally:
            self.pins.start()

    def test_source_import_and_offline_reverify(self):
        out = self.tmp / 'out'
        code, _ = quiet(dlf.main, ['--out-dir', str(out), '--source', str(self.write_source())])
        self.assertEqual(code, 0)
        manifest = json.loads((out / dlf.MANIFEST).read_text(encoding='utf-8'))
        self.assertEqual(manifest['commit'], dlf.COMMIT)
        self.assertIn('CC BY-NC 4.0', manifest['license'])
        self.assertIn('Toth', manifest['citation'])
        self.assertEqual(manifest['files']['seed']['sha256'], dlf.SEED_SHA256)
        self.assertTrue(manifest['files']['rephrased']['method'].startswith('source'))
        with mock.patch.object(dl, 'download', side_effect=AssertionError('no request may be sent')):
            code, text = quiet(dlf.main, ['--out-dir', str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(text.count('no request sent'), 2)
        manifest = json.loads((out / dlf.MANIFEST).read_text(encoding='utf-8'))
        self.assertTrue(manifest['files']['seed']['method'].startswith('source'))  # cách lấy ban đầu được giữ

    def test_tampered_files_are_refused_naming_the_file(self):
        out = self.tmp / 'out'
        source = self.write_source(rephrased=self.rephrased[:-1] + b' ')
        code, text = quiet(dlf.main, ['--out-dir', str(out), '--source', str(source)])
        self.assertEqual(code, 2)
        self.assertIn(dlf.REPHRASED_FILE, text)
        self.assertFalse((out / dlf.REPHRASED_FILE).exists())
        (out / dlf.REPHRASED_FILE).write_bytes(self.rephrased[:-1] + b' ')
        code, text = quiet(dlf.main, ['--out-dir', str(out)])
        self.assertEqual(code, 2)
        self.assertIn('delete', text)

    def test_download_uses_pinned_url_size_and_hash(self):
        class Response:
            def __init__(self, data):
                self.data = [data, b'']

            def read(self, _):
                return self.data.pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        bodies = {dlf.url_of(dlf.SEED_FILE): self.seed, dlf.url_of(dlf.REPHRASED_FILE): self.rephrased}
        requested = []

        def opener(url, timeout):
            requested.append(url)
            return Response(bodies[url])

        out = self.tmp / 'out'
        with mock.patch('urllib.request.urlopen', opener):
            code, _ = quiet(dlf.main, ['--out-dir', str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(sorted(requested), sorted(bodies))
        self.assertEqual((out / dlf.SEED_FILE).read_bytes(), self.seed)
        bodies[dlf.url_of(dlf.SEED_FILE)] = self.seed[:-1] + b'!'
        (out / dlf.SEED_FILE).unlink()
        with mock.patch('urllib.request.urlopen', opener):
            code, text = quiet(dlf.main, ['--out-dir', str(out)])
        self.assertEqual(code, 2)
        self.assertFalse((out / dlf.SEED_FILE).exists())
        self.assertFalse((out / (dlf.SEED_FILE + '.part')).exists())


class LoadRecordsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, seeds, variants):
        (self.tmp / dlf.SEED_FILE).write_text(json.dumps(seeds), encoding='utf-8')
        (self.tmp / dlf.REPHRASED_FILE).write_text(json.dumps(variants), encoding='utf-8')
        a, b = (self.tmp / dlf.SEED_FILE).read_bytes(), (self.tmp / dlf.REPHRASED_FILE).read_bytes()
        with mock.patch.multiple(dlf, SEED_SIZE=len(a), SEED_SHA256=hashlib.sha256(a).hexdigest(),
                                 REPHRASED_SIZE=len(b), REPHRASED_SHA256=hashlib.sha256(b).hexdigest()):
            return pf.load_records(self.tmp)

    def test_schema_is_checked(self):
        seed = record(1, 'Phishing', 'Manual', None, 'b', urls=['https://x.example'])
        variant = record(2, 'Phishing', 'Synthetic', 's', 'b', original=1, entity='fabricated', length='short')
        self.assertEqual(self.load([seed], [variant]), ([seed], [variant]))
        for bad_seed, bad_variant in (({**seed, 'Type': 'phishing'}, variant), ({**seed, 'URL': 'x'}, variant),
                                      ({**seed, 'No.': '1'}, variant), (seed, {**variant, 'Original_ID': 9}),
                                      (seed, {**variant, 'Length_Type': 'huge'}), (seed, {**variant, 'No.': 1})):
            with self.assertRaises(pf.ConfigMismatch):
                self.load([bad_seed], [bad_variant])

    def test_hash_drift_names_the_file(self):
        (self.tmp / dlf.SEED_FILE).write_bytes(b'[]')
        (self.tmp / dlf.REPHRASED_FILE).write_bytes(b'[]')
        with self.assertRaises(pf.ConfigMismatch) as caught:
            pf.load_records(self.tmp)
        self.assertIn(dlf.SEED_FILE, str(caught.exception))


class ReexecTest(unittest.TestCase):
    def test_main_reexecs_under_hash_seed_zero(self):
        argv = ['--output', 'somewhere', '--workers', '1']
        with mock.patch.dict('os.environ'), mock.patch.object(pf.subprocess, 'run') as run:
            import os
            os.environ.pop('PYTHONHASHSEED', None)
            run.return_value.returncode = 7
            self.assertEqual(pf.main(argv), 7)
        command, = run.call_args.args
        self.assertEqual(command, [sys.executable, str(Path(pf.__file__).resolve()), *argv])
        self.assertEqual(run.call_args.kwargs['env']['PYTHONHASHSEED'], '0')


# ---------------------------------------------------------------------------------------------------------------
# Toàn bộ: export, run IAP, run 1b của 3a và PhishFuzzer tổng hợp
# ---------------------------------------------------------------------------------------------------------------

def build_phishfuzzer(world):
    """Hai file JSON PhishFuzzer tổng hợp: seed Manual (một trùng exact với email train của export, một trùng nội
    bộ), một seed Warranted, một Spam Archive, một Nazario và một Kaggle (ngoài phạm vi), 6 biến thể mỗi seed."""
    rng = np.random.default_rng(11)
    exact_raw = (world['export'].parent / 'raw' / 'train_0.eml').read_bytes()
    exact_subject, exact_body = iap.extract_fields(exact_raw)[:2]
    manual = []
    for number, kind_type in enumerate(['Phishing', 'Valid', 'Spam', 'Phishing', 'Valid', 'Phishing', 'Valid',
                                        'Spam'], start=1):
        words = {'Phishing': PHISH, 'Valid': LEGIT, 'Spam': SPAMWORDS}[kind_type]
        manual.append(record(number, kind_type, 'Manual', base.sentence(rng, words, 3),
                             base.sentence(rng, words, 25), f'Sender {number} <s{number}@mail{number}.example>',
                             ['https://login-check.example/a'] if kind_type == 'Phishing' else None,
                             'no' if number == 5 else 'en'))
    manual[3]['Sender'] = None                                                   # From cố định
    manual[1]['Sender'] = 'Ærlig Avsender <post@avsender.example.no>'            # tên không ASCII
    manual[5].update({'Subject': exact_subject, 'Body': exact_body, 'Sender': None, 'URL': None,
                      'Type': 'Valid'})                                          # trùng exact train_0
    manual[6].update({k: manual[4][k] for k in ('Subject', 'Body', 'Sender', 'URL', 'Language')})  # trùng nội bộ 5
    others = [record(9, 'Spam', 'Warranted SPAM Archive 05-2023.zip Email 1', 'Big sale',
                     base.sentence(rng, SPAMWORDS, 20), 'Deals <deals@shop.example>'),
              record(10, 'Spam', 'Spam Archive 2025-06.7z Email 3', 'Winner', base.sentence(rng, SPAMWORDS, 20),
                     'Prize <prize@lottery.example>'),
              record(11, 'Phishing', 'Nazario Line 7', 'Verify', base.sentence(rng, PHISH, 20)),
              record(12, 'Valid', 'Kaggle SpamAssasin.csv', 'Notes', base.sentence(rng, LEGIT, 20))]
    seeds = manual + others
    variants = variants_of(seeds, 101, rng)
    data = world['root'] / 'pf_data'
    data.mkdir()
    (data / dlf.SEED_FILE).write_text(json.dumps(seeds, ensure_ascii=False), encoding='utf-8')
    (data / dlf.REPHRASED_FILE).write_text(json.dumps(variants, ensure_ascii=False), encoding='utf-8')
    return data, seeds, variants


def data_pins(data):
    a, b = (data / dlf.SEED_FILE).read_bytes(), (data / dlf.REPHRASED_FILE).read_bytes()
    return {'SEED_SIZE': len(a), 'SEED_SHA256': hashlib.sha256(a).hexdigest(), 'REPHRASED_SIZE': len(b),
            'REPHRASED_SHA256': hashlib.sha256(b).hexdigest()}


@needs_nltk
class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world, _ = quiet(base.build_world, cls.tmp / 'world')
        cls.data, cls.seeds, cls.variants = build_phishfuzzer(cls.world)
        cls.pins = mock.patch.multiple(dlf, **data_pins(cls.data))
        cls.pins.start()
        cls.env = mock.patch.dict('os.environ', HASH_SEED)
        cls.env.start()
        cls.output = cls.tmp / 'runs' / 'external' / 'phishfuzzer'
        with mock.patch('evaluate.select_threshold', side_effect=AssertionError('thresholds must be read')):
            (cls.code, cls.log) = quiet(pf.main, cls.args(cls.data, cls.world, cls.output))

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.pins.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def args(data, world, output, **overrides):
        values = {'--data': data, '--export': world['export'], '--iap-run': world['iap_run'],
                  '--tfidf-run': world['tfidf_run'], '--output': output, '--workers': 1}
        values.update(overrides)
        return [item for key, value in values.items() for item in (key, str(value))]

    def copy_world(self, name):
        target = self.tmp / name
        shutil.copytree(self.world['root'], target)
        world = {**self.world, 'root': target, **{k: target / Path(self.world[k]).relative_to(self.world['root'])
                                                  for k in ('export', 'iap_run', 'tfidf_run')}}
        return world, target / 'pf_data'

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        for name in ('emails.zip', 'rows.csv', 'excluded.csv', 'scores.csv.gz', 'results.csv', 'results_primary.csv',
                     'reproduction_iap_features.csv', 'reproduction_iap_confusion.csv', 'reproduction_ephishgen.csv'):
            self.assertTrue((self.output / name).exists(), name)
        self.assertFalse((self.output / pf.MISMATCH_FILE).exists())
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(manifest['config']['python_hash_seed'], '0')
        self.assertEqual(manifest['overlap']['excluded_by_reason'], {
            'exact_iap': 1, 'internal_duplicate': 1, 'seed_excluded': 12, 'source_out_of_scope': 14,
            'variant_out_of_scope': 12})
        self.assertEqual(manifest['overlap']['kept'], 6 + 2 + 36)
        self.assertEqual(manifest['overlap']['sender_status'].get('seed|missing'), 2)   # seed 4 và 6
        self.assertEqual(manifest['overlap']['sender_status'].get('seed|encoded'), 1)
        excluded = pd.read_csv(self.output / 'excluded.csv').set_index('No.')
        self.assertEqual((excluded.loc[6, 'reason'], excluded.loc[6, 'matched_split']), ('exact_iap', 'train'))
        self.assertEqual(int(excluded.loc[7, 'duplicate_of']), 5)
        results = pd.read_csv(self.output / 'results.csv')
        self.assertEqual(len(results), (2 + len(eb.MODELS)) * len(pf.VARIANTS) * len(pf.SLICES) * len(pf.LANGUAGES))
        primary = pd.read_csv(self.output / 'results_primary.csv')
        self.assertEqual(sorted(set(primary.Detector + ':' + primary.Model)), ['EPhishGen:MLP', 'IAP:MLP'])
        self.assertEqual({'manual_seed', 'spam', 'rephrased'}, set(primary.Slice))
        for column in ('FPR', 'FPR_ci_low', 'FPR_ci_high', 'recall', 'recall_ci_low', 'recall_ci_high',
                       'spam_flag_rate', 'spam_flag_rate_ci_low', 'spam_flag_rate_ci_high', 'seed_agreement'):
            self.assertIn(column, primary.columns)
        view = primary.set_index(['Detector', 'Slice', 'Subslice', 'Language'])
        self.assertEqual(view.loc[('IAP', 'manual_seed', 'all', 'all')].n, 6)
        self.assertEqual(view.loc[('IAP', 'spam', 'all', 'all')].n_spam, 4)            # Manual 3, 8 + 9 + 10
        self.assertEqual(view.loc[('IAP', 'spam', 'warranted', 'all')].n_spam, 1)
        self.assertTrue(pd.isna(view.loc[('IAP', 'spam', 'all', 'all')].FPR))
        self.assertEqual(view.loc[('IAP', 'rephrased', 'all', 'all')].n_seed_pairs, 36)
        self.assertTrue(0 <= view.loc[('EPhishGen', 'rephrased', 'all', 'all')].seed_agreement <= 1)
        scores = pd.read_csv(self.output / 'scores.csv.gz')
        for u in pf.URL_AXIS:
            sender = scores[(scores.url == u) & (scores.header == 'sender')]['EPhishGen:MLP'].to_numpy()
            bare = scores[(scores.url == u) & (scores.header == 'bare')]['EPhishGen:MLP'].to_numpy()
            np.testing.assert_array_equal(sender, bare)

    def test_external_scores_match_their_variant(self):
        from evaluate import positive_scores
        self.assertEqual(self.code, 0, self.log)
        number = 1  # phishing Manual có URL chưa nằm trong body
        manifest = json.loads((self.world['iap_run'] / 'dumped_models' / 'classification' /
                               'run_manifest.json').read_text(encoding='utf-8'))
        vectorizer = et.IapVectorizer(self.world['iap_run'], manifest)
        model = et.load_iap_model(self.world['iap_run'], manifest['models']['MLP'])
        emails = pf.read_emails(self.output / 'emails.zip', [number])
        self.assertIn(b'https://login-check.example/a', emails[(number, 'urls', 'sender')])
        self.assertIn(b'From: Sender 1 <s1@mail1.example>', emails[(number, 'urls', 'sender')])
        scores = pd.read_csv(self.output / 'scores.csv.gz', float_precision='round_trip')
        mine = scores[scores['No.'] == number].set_index(['url', 'header'])
        for u, h in pf.VARIANTS:
            X = vectorizer.transform(et._iap_features([emails[(number, u, h)]]))
            self.assertAlmostEqual(mine.loc[(u, h), 'IAP:MLP'], positive_scores(model, X)[0], delta=1e-6)
        # Điểm E-PhishGen theo trục URL: bản urls có thêm URL nên khác bản body_only
        self.assertNotEqual(mine.loc[('urls', 'sender'), 'EPhishGen:LR'], mine.loc[('body_only', 'sender'), 'EPhishGen:LR'])

    def test_thresholds_equal_inputs_bit_for_bit(self):
        self.assertEqual(self.code, 0, self.log)
        results = pd.read_csv(self.output / 'results.csv', float_precision='round_trip')
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf-8'))
        for detector, expected in (('IAP', self.world['iap_thresholds']), ('EPhishGen', self.world['eph_thresholds'])):
            self.assertEqual(set(results[results.Detector == detector].Model), set(expected))
            for model, value in expected.items():
                for read in results[(results.Detector == detector) & (results.Model == model)].threshold.unique():
                    self.assertEqual(struct.pack('>d', read), struct.pack('>d', value))
                self.assertEqual(struct.pack('>d', manifest['thresholds'][detector][model]), struct.pack('>d', value))

    def test_resume_skips_finished_stages(self):
        self.assertEqual(self.code, 0, self.log)
        before = {s: json.loads(et.stage_path(self.output, s).read_text(encoding='utf-8'))['finished']
                  for s in ('prepare', 'checks', 'ephishgen', 'iap')}
        boom = mock.Mock(side_effect=AssertionError('finished stage re-ran'))
        with mock.patch.multiple(pf, run_prepare=boom, run_ephishgen=boom, run_iap=boom), \
                mock.patch.object(et, 'run_checks', boom):
            code, log = quiet(pf.main, self.args(self.data, self.world, self.output))
        self.assertEqual(code, 0, log)
        after = {s: json.loads(et.stage_path(self.output, s).read_text(encoding='utf-8'))['finished'] for s in before}
        self.assertEqual(before, after)

    def test_finished_stage_output_edited_is_refused_on_resume(self):
        self.assertEqual(self.code, 0, self.log)
        output = self.tmp / 'runs' / 'stage_edited' / 'phishfuzzer'
        shutil.copytree(self.output, output)
        with open(output / 'excluded.csv', 'a', encoding='utf-8') as handle:
            handle.write('\n')
        code, log = quiet(pf.main, self.args(self.data, self.world, output))
        self.assertEqual(code, 2, log)
        self.assertIn('changed after stage', log)

    def test_foreign_config_is_refused(self):
        self.assertEqual(self.code, 0, self.log)
        with mock.patch.object(pf, 'DEFINITION_VERSION', pf.DEFINITION_VERSION + 1):
            code, log = quiet(pf.main, self.args(self.data, self.world, self.output))
        self.assertEqual(code, 2)
        self.assertIn('different configuration', log)

    def test_tampered_data_scores_nothing(self):
        world, data = self.copy_world('tampered')
        path = data / dlf.REPHRASED_FILE
        path.write_bytes(path.read_bytes().replace(b'"Valid"', b'"Phishing"', 1))
        output = self.tmp / 'runs' / 'tampered' / 'phishfuzzer'
        code, log = quiet(pf.main, self.args(data, world, output))
        self.assertEqual(code, 2)
        self.assertIn(dlf.REPHRASED_FILE, log)
        self.assertFalse(output.exists())

    def test_iap_reproduction_mismatch_refuses_before_scoring(self):
        world, data = self.copy_world('iap_mismatch')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'MLP', 'TP'] += 1
        frame.to_csv(path, index=False)
        output = self.tmp / 'runs' / 'iap_mismatch' / 'phishfuzzer'
        code, log = quiet(pf.main, self.args(data, world, output))
        self.assertEqual(code, 2, log)
        self.assertEqual(pd.read_csv(output / pf.MISMATCH_FILE).check.tolist(), ['iap_confusion'])
        self.assertEqual(list(output.glob('scores_*.npz')), [])
        self.assertEqual(json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['status'], 'refused')

    def test_ephishgen_reproduction_mismatch_refuses_before_scoring(self):
        world, data = self.copy_world('eph_mismatch')
        path = world['tfidf_run'] / 'test_scores.csv.gz'
        frame = pd.read_csv(path, float_precision='round_trip')
        frame.loc[3, 'MLP'] += 1e-4
        frame.to_csv(path, index=False, compression='gzip')
        manifest_path = world['tfidf_run'] / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['outputs_sha256']['test_scores.csv.gz'] = iap.file_sha256(path)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        output = self.tmp / 'runs' / 'eph_mismatch' / 'phishfuzzer'
        code, log = quiet(pf.main, self.args(data, world, output))
        self.assertEqual(code, 2, log)
        self.assertEqual(pd.read_csv(output / pf.MISMATCH_FILE).Model.tolist(), ['MLP'])
        self.assertEqual(list(output.glob('scores_*.npz')), [])

    def test_list_scope_needs_no_models(self):
        code, log = quiet(pf.main, ['--data', str(self.data), '--list-scope'])
        self.assertEqual(code, 0, log)
        self.assertIn('variant_out_of_scope', log)
        self.assertIn('Kaggle SpamAssasin.csv', log)


if __name__ == '__main__':
    unittest.main()
