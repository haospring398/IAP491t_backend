"""Test offline cho distilbert_external.py (DistilBERT 4a đóng băng trên tập ngoài 3a/3b): DistilBERT tí hon khởi tạo
ngẫu nhiên (không tải gì) chạy CPU với --allow-cpu, một run 4a tổng hợp (selected_model, token và điểm test) và hai
run 3a/3b tổng hợp có đúng layout (emails.zip, rows.csv, scores.csv.gz, results.csv dựng bằng chính
external_test/phishfuzzer_test). Kiểm mọi dòng của bảng I/O trong spec: chạy đủ, đầu ra 3a/3b bị sửa, checkpoint 4a
bị sửa, kiểm tái lập sai, field khác giữa các biến thể header, không có CUDA, chạy tiếp và sidecar bị sửa."""
import hashlib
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

import distilbert_baseline as db  # noqa: E402
import distilbert_external as dx  # noqa: E402
import download_distilbert as dl  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
import external_test as et  # noqa: E402
import phishfuzzer_test as pf  # noqa: E402

PHISH = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED = 'please thanks regarding today tomorrow week office email attached hello'.split()
SPAMWORDS = 'offer discount free winner prize cheap deal limited buy sale shipping exclusive'.split()
SPECIAL = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
INFERENCE = {'max_length': 24, 'char_window': 60, 'eval_batch_size': 16, 'fp16_autocast': True}
TEST_ROWS = 40
THRESHOLDS = {'IAP': {'XGBoost': 0.5, 'MLP': 0.4123456789012345}, 'EPhishGen': {'NB': 0.5, 'MLP': 0.4567890123456789}}
PRIMARY_MODELS = {'IAP': 'MLP', 'EPhishGen': 'MLP'}


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sentence(rng, words, n):
    return ' '.join(rng.choice(words, size=n))


def flip_last_byte(path):
    content = bytearray(Path(path).read_bytes())
    content[-1] ^= 1
    Path(path).write_bytes(bytes(content))


# ---------------------------------------------------------------------------------------------------------------
# Thế giới tổng hợp
# ---------------------------------------------------------------------------------------------------------------

def build_weights(folder):
    """DistilBERT 1 lớp, 32 chiều, vocab vài chục từ; chỉ 5 file ghim. Trả về pins {tên: {bytes, sha256}}."""
    import torch
    from transformers import DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizerFast
    folder = Path(folder)
    folder.mkdir(parents=True)
    vocab = SPECIAL + sorted(set(PHISH + LEGIT + SHARED + SPAMWORDS)) + list('abcdefghijklmnopqrstuvwxyz') + \
        ['!', '.', ',', ':', '/']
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


def build_distilbert_run(root, weights, pins):
    """Run 4a tổng hợp: checkpoint (đầu phân loại seed 0) xuất qua db.export_selected, token và điểm test CPU."""
    import torch
    from transformers import AutoModelForSequenceClassification
    run = Path(root) / 'distilbert'
    run.mkdir(parents=True)
    torch.manual_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(str(weights), num_labels=2, local_files_only=True,
                                                               use_safetensors=True)
    with torch.no_grad():  # đầu phân loại đủ lớn để điểm trải rộng quanh ngưỡng
        model.classifier.weight.mul_(20.0)
    path, _ = db.checkpoint_paths(run, 1)
    path.parent.mkdir()
    db._save_safetensors(path, model=model)
    checkpoint = db.file_sha256(path)
    selected = db.export_selected(run, weights, 1, checkpoint)
    tokenizer = db.load_tokenizer(weights)
    rng = np.random.default_rng(5)
    labels = np.arange(TEST_ROWS) % 2
    texts = [db.compose(sentence(rng, PHISH if y else LEGIT, 3), sentence(rng, (PHISH if y else LEGIT) + SHARED,
                                                                          int(rng.integers(3, 40))))
             for y in labels]
    encoded, _ = db.encode_texts(tokenizer, texts, INFERENCE['max_length'], INFERENCE['char_window'])
    lengths = np.asarray([len(e) for e in encoded])
    (run / 'tokens').mkdir()
    np.savez(run / 'tokens' / 'test.npz', ids=np.concatenate(encoded).astype(np.uint16),
             offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    tokens = db.load_tokens(run / 'tokens' / 'test.npz')
    margins = db.predict_margins(model, tokens, INFERENCE, torch.device('cpu'), tokenizer.pad_token_id)
    test_record = db.save_scores(run, 'test', margins, {'split': 'test', 'epoch': 1, 'checkpoint_sha256': checkpoint})
    threshold = float(np.median(db.probabilities(margins)))
    meta = pd.DataFrame({'RecordId': [hashlib.sha256(f't{i}'.encode()).hexdigest() for i in range(TEST_ROWS)],
                         'Source': 'src', 'Class': labels})
    db.save_csv_gz(run / 'test_scores.csv.gz', db.score_frame(meta, margins))
    state = {'config': {'kind': db.KIND, 'hyperparameters': {**db.HYPERPARAMETERS, **INFERENCE},
                        'weights': {'path': Path(weights).as_posix(), **dl.pins_record(pins)},
                        'libraries': db.library_versions()},
             'status': 'complete', 'test_used_for_selection': False,
             'tokens': {'test': {'rows': TEST_ROWS, 'sha256': sha256(run / 'tokens' / 'test.npz')}},
             'selected_epoch': 1, 'threshold': {'threshold': threshold}, 'selected_model': selected,
             'test_scores': test_record, 'test_rows': TEST_ROWS,
             'outputs_sha256': {'test_scores.csv.gz': sha256(run / 'test_scores.csv.gz')}}
    (run / 'run_config.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
    return run


def partner_scores(rng, y, header_shift):
    return np.clip(0.5 * y + rng.normal(0.25, 0.2, size=len(y)) + header_shift, 0, 1)


def write_manifest(run, dataset, kept):
    outputs = {name: sha256(run / name) for name in ('emails.zip', 'rows.csv', 'scores.csv.gz', 'results.csv',
                                                     'results_primary.csv')}
    (run / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'config': {'kind': 'external_test', 'dataset': dataset}, 'thresholds': THRESHOLDS,
        'primary_models': PRIMARY_MODELS, 'overlap': {'kept': kept}, 'outputs_sha256': outputs}), encoding='utf-8')


def build_ephishllm_run(root):
    """Run 3a tổng hợp: .eml bằng et.build_eml, điểm đối tác ngẫu nhiên, results.csv bằng et.results_table."""
    rng = np.random.default_rng(11)
    run = Path(root) / 'ephishllm'
    run.mkdir(parents=True)
    emails, rows = {}, []
    for row in range(26):
        label = row % 2
        words = PHISH if label else LEGIT
        subject = sentence(rng, words, 3).title()
        body = sentence(rng, words + SHARED, int(rng.integers(5, 40)))
        if label and row % 4 == 1:
            body += ' Click <<link>> to verify your <<Account Name>> now.'
        if row == 5:
            subject = 'Überprüfung Ihres Kontos'
        if row == 6:
            body = sentence(rng, words, 80)  # dài hơn char_window: nhánh cắt phần đầu
        for placeholder in et.PLACEHOLDERS:
            s, b = et.apply_placeholder(placeholder, subject, body)
            for header in et.HEADERS:
                emails[(row, placeholder, header)] = et.build_eml(s, b, header)
        language = ('en', 'en', 'it', 'de', 'fr')[row % 5]
        kept = row not in (3, 10)
        rows.append({'row': row, 'type': label, 'Language': language, 'Slice': et.language_slice(language),
                     'near_shingles': 10, 'near_check_skipped': False, 'near_best_containment': 0.0,
                     'near_best_split': None, 'kept': kept, 'reason': None if kept else 'internal_duplicate'})
    et.write_emails_zip(run / 'emails.zip', emails)
    rows = pd.DataFrame(rows)
    et.save_csv(run / 'rows.csv', rows)
    kept = rows[rows.kept].reset_index(drop=True)
    parts = []
    for placeholder, header in et.VARIANTS:
        part = pd.DataFrame({'row': kept.row, 'type': kept.type, 'Language': kept.Language, 'Slice': kept.Slice,
                             'placeholder': placeholder, 'header': header})
        y = kept.type.to_numpy()
        for detector, models in THRESHOLDS.items():
            for model in models:
                shift = 0.1 if detector == 'IAP' and header == 'envelope' else 0.0
                part[f'{detector}:{model}'] = partner_scores(rng, y, shift)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    results = et.results_table(scores, THRESHOLDS, PRIMARY_MODELS)
    et.save_csv(run / 'results.csv', results)
    et.save_csv(run / 'results_primary.csv', results[results.primary][et.PRIMARY_COLUMNS])
    write_manifest(run, 'ephishllm', len(kept))
    return run


def build_phishfuzzer_run(root):
    """Run 3b tổng hợp: seed Manual (phishing/hợp lệ/spam), seed spam Warranted/Spam Archive, 2 biến thể mỗi seed
    Manual; một seed bị loại kéo theo biến thể của nó; .eml bằng pf.record_emails, results.csv bằng
    pf.results_table."""
    rng = np.random.default_rng(13)
    run = Path(root) / 'phishfuzzer'
    run.mkdir(parents=True)
    seeds = []
    plan = [('Phishing', 'Manual')] * 5 + [('Valid', 'Manual')] * 5 + [('Spam', 'Manual')] * 3 + \
        [('Spam', 'Warranted Email 4'), ('Spam', 'Warranted Email 9'), ('Spam', 'Spam Archive 2019 Line 3')]
    senders = ['Alice <alice@example.net>', None, 'Jörg Müller <joerg@example.de>', 'Bank <alert@bank.example>']
    for number, (kind_type, source) in enumerate(plan, start=1):
        words = {'Phishing': PHISH, 'Valid': LEGIT, 'Spam': SPAMWORDS}[kind_type]
        urls = ['https://login.bank.example/verify'] if kind_type == 'Phishing' and number % 2 else None
        seeds.append({'No.': number, 'Subject': sentence(rng, words, 3), 'Body': sentence(rng, words + SHARED, 20),
                      'Sender': senders[number % len(senders)], 'URL': urls, 'Type': kind_type, 'Source': source,
                      'Language': 'de' if number % 4 == 0 else 'en'})
    variants, number = [], 100
    for seed in seeds:
        if seed['Source'] != 'Manual':
            continue
        words = {'Phishing': PHISH, 'Valid': LEGIT, 'Spam': SPAMWORDS}[seed['Type']]
        for entity, length in (('well_known', 'short'), ('fabricated', 'long')):
            variants.append({'No.': number, 'Subject': sentence(rng, words, 3),
                             'Body': sentence(rng, words + SHARED, 10 if length == 'short' else 30),
                             'Sender': seed['Sender'], 'URL': seed['URL'], 'Type': seed['Type'],
                             'Source': 'Synthetic Entity-Seed Expansion 2026', 'Language': seed['Language'],
                             'Original_ID': seed['No.'], 'Entity_Type': entity, 'Length_Type': length})
            number += 1
    emails, rows = {}, []
    excluded_seed = 7
    for record in seeds + variants:
        built, _ = pf.record_emails(record)
        for (u, h), raw in built.items():
            emails[(record['No.'], u, h)] = raw
        is_seed = 'Original_ID' not in record
        original = record['No.'] if is_seed else record['Original_ID']
        family = pf.source_family(seeds[original - 1]['Source'])
        reason = None
        if record['No.'] == excluded_seed:
            reason = 'near_iap'
        elif not is_seed and original == excluded_seed:
            reason = 'seed_excluded'
        elif record['No.'] == 101:
            reason = 'internal_duplicate'
        rows.append({'No.': record['No.'], 'kind': 'seed' if is_seed else 'rephrased', 'Original_ID': original,
                     'Type': record['Type'], 'seed_family': family, 'Language': record['Language'],
                     'Entity_Type': record.get('Entity_Type'), 'Length_Type': record.get('Length_Type'),
                     'Lang': pf.language_slice(record['Language']), 'kept': reason is None, 'reason': reason})
    et.write_emails_zip(run / 'emails.zip', emails)
    et.save_csv(run / 'rows.csv', pd.DataFrame(rows))
    frame = pf.read_rows(run)
    kept = frame[frame.kept].reset_index(drop=True)
    parts = []
    for u, h in pf.VARIANTS:
        part = kept[pf.ROW_COLUMNS].copy()
        part['url'], part['header'] = u, h
        y = (part.Type == 'Phishing').to_numpy(dtype=int)
        for detector, models in THRESHOLDS.items():
            for model in models:
                shift = 0.15 if detector == 'IAP' and (u, h) == pf.PRIMARY_VARIANT else 0.0
                part[f'{detector}:{model}'] = partner_scores(rng, y, shift)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
    results = pf.results_table(scores, THRESHOLDS, PRIMARY_MODELS)
    et.save_csv(run / 'results.csv', results)
    et.save_csv(run / 'results_primary.csv', results[results.primary][pf.PRIMARY_COLUMNS])
    write_manifest(run, 'phishfuzzer', len(kept))
    return run


def build_world(root):
    root = Path(root)
    root.mkdir(parents=True)
    pins = build_weights(root / 'weights')
    return {'root': root, 'weights': root / 'weights', 'pins': pins,
            'distilbert_run': build_distilbert_run(root, root / 'weights', pins),
            'ephishllm_run': build_ephishllm_run(root), 'phishfuzzer_run': build_phishfuzzer_run(root)}


def copy_world(world, target):
    shutil.copytree(world['root'], target)
    moved = {k: Path(target) / Path(world[k]).relative_to(world['root'])
             for k in ('weights', 'distilbert_run', 'ephishllm_run', 'phishfuzzer_run')}
    return {**world, 'root': Path(target), **moved}


def run_world(world, output, **overrides):
    """dx.run trên CPU (CUDA bị che), một tiến trình, pins của trọng số tí hon."""
    kwargs = {'distilbert_run': world['distilbert_run'], 'ephishllm_run': world['ephishllm_run'],
              'phishfuzzer_run': world['phishfuzzer_run'], 'weights': world['weights'], 'workers': 1,
              'allow_cpu': True, 'pins': world['pins']}
    kwargs.update(overrides)
    with mock.patch('torch.cuda.is_available', return_value=False), \
            mock.patch.object(dx, 'git_state', return_value={'git_commit': None, 'git_code_dirty': None}):
        return quiet(dx.run, output, **kwargs)


def state_of(output):
    return json.loads((Path(output) / dx.CONFIG).read_text(encoding='utf-8'))


def kept_rows(run, dataset):
    return dataset.read_kept(run)[1]


# ---------------------------------------------------------------------------------------------------------------
# Chạy đủ
# ---------------------------------------------------------------------------------------------------------------

class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world, _ = quiet(build_world, cls.tmp / 'world')
        cls.output = cls.tmp / 'runs' / 'distilbert_external'
        cls.code, cls.log = run_world(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def finished_copy(self, name):
        """Bản sao thư mục output đã xong; đầu vào vẫn là thế giới gốc (đường dẫn đầu vào nằm trong cấu hình)."""
        output = self.tmp / f'{name}_runs' / 'distilbert_external'
        shutil.copytree(self.output, output)
        return output

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        state = state_of(self.output)
        self.assertEqual(state['status'], 'complete')
        self.assertIs(state['threshold_selected_on_external_data'], False)
        self.assertFalse((self.output / 'lock').exists())
        reproduction = state['reproduction']
        self.assertTrue(reproduction['passed'])
        self.assertEqual((reproduction['rows'], reproduction['label_flips']), (TEST_ROWS, 0))
        self.assertIn('max_abs_margin_diff', reproduction)
        config = state['config']
        self.assertEqual(set(config['code_sha256']), set(dx.CODE_FILES))
        for key in ('libraries', 'python_hash_seed', 'device', 'weights', 'distilbert_run', 'datasets'):
            self.assertIn(key, config)
        self.assertEqual(config['distilbert_run']['inference'], INFERENCE)
        expected = {f'{d.name}/{f}' for d in dx.DATASETS for f in dx.DATASET_FILES}
        self.assertEqual(set(state['outputs_sha256']), expected)
        for name in expected:
            self.assertEqual(state['outputs_sha256'][name], sha256(self.output / name), name)

    def test_every_kept_row_has_a_score_in_every_variant(self):
        self.assertEqual(self.code, 0, self.log)
        for dataset in dx.DATASETS:
            rows = kept_rows(self.world[f'{dataset.name}_run'], dataset)
            scores = pd.read_csv(self.output / dataset.name / 'scores.csv.gz')
            self.assertEqual(len(scores), len(rows) * len(dataset.variants), dataset.name)
            for variant in dataset.variants:
                part = scores[(scores[dataset.axis] == variant[0]) & (scores.header == variant[1])]
                self.assertEqual(part[dataset.row_column].tolist(), rows)
            self.assertTrue(np.isfinite(scores[dx.MODEL_LABEL]).all())
            np.testing.assert_allclose(scores[dx.MODEL_LABEL], db.probabilities(scores[f'{dx.MODEL_LABEL}_margin']),
                                       rtol=0, atol=1e-15)
            # Header không tới model: điểm giống hệt giữa các biến thể header của cùng biến thể placeholder/URL.
            wide = scores.pivot_table(index=[dataset.row_column, dataset.axis], columns='header',
                                      values=dx.MODEL_LABEL)
            first, second = dataset.headers
            np.testing.assert_array_equal(wide[first].to_numpy(), wide[second].to_numpy())
            # Partner scores.csv.gz có cùng thứ tự dòng × biến thể.
            partner = pd.read_csv(self.world[f'{dataset.name}_run'] / 'scores.csv.gz')
            for column in (dataset.row_column, dataset.axis, 'header'):
                self.assertEqual(scores[column].tolist(), partner[column].tolist())

    def test_scores_equal_direct_model_scoring_of_the_eml(self):
        """Đọc lại vài .eml độc lập: extract_fields -> compose -> tokenizer(truncation) -> model -> logit1 - logit0."""
        import torch
        from transformers import AutoModelForSequenceClassification
        self.assertEqual(self.code, 0, self.log)
        tokenizer = db.load_tokenizer(self.world['weights'])
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self.world['distilbert_run'] / 'selected_model'), local_files_only=True, use_safetensors=True).eval()
        for dataset in dx.DATASETS:
            run = self.world[f'{dataset.name}_run']
            scores = pd.read_csv(self.output / dataset.name / 'scores.csv.gz')
            rows = kept_rows(run, dataset)
            with zipfile.ZipFile(run / 'emails.zip') as archive:
                for row in rows[:6] + rows[-3:]:
                    for value in dataset.axis_values:
                        subject, text = iap.extract_fields(archive.read(et.member_name(row, value,
                                                                                       dataset.headers[0])))[:2]
                        ids = tokenizer(db.compose(subject, text), truncation=True,
                                        max_length=INFERENCE['max_length'])['input_ids']
                        with torch.no_grad():
                            logits = model(input_ids=torch.tensor([ids])).logits[0]
                        expected = float(logits[1] - logits[0])
                        stored = scores[(scores[dataset.row_column] == row) & (scores[dataset.axis] == value)]
                        np.testing.assert_allclose(stored[f'{dx.MODEL_LABEL}_margin'], expected, atol=1e-5)

    def test_results_follow_the_3a_3b_metric_functions(self):
        self.assertEqual(self.code, 0, self.log)
        threshold = state_of(self.output)['config']['distilbert_run']['threshold']
        scores = pd.read_csv(self.output / 'ephishllm' / 'scores.csv.gz', dtype={'Language': str, 'Slice': str},
                             keep_default_na=False)
        results = pd.read_csv(self.output / 'ephishllm' / 'results.csv')
        self.assertEqual(len(results), len(et.VARIANTS) * len(et.SLICES))
        part = scores[(scores.placeholder == 'strip') & (scores.header == 'bare')]
        mask = et.slice_mask(part.Slice.to_numpy(), 'non_en')
        expected = et.rate_metrics(part.type.to_numpy()[mask], part[dx.MODEL_LABEL].to_numpy()[mask], threshold)
        row = results[(results.placeholder == 'strip') & (results.header == 'bare') & (results.Slice == 'non_en')]
        for key in ('n', 'FP', 'TP', 'FPR', 'recall', 'ROC-AUC', 'AP'):
            self.assertAlmostEqual(float(row[key].iat[0]), float(expected[key]), places=12)
        self.assertEqual(int(results.primary.sum()), len(et.SLICES))
        primary = pd.read_csv(self.output / 'ephishllm' / 'results_primary.csv')
        self.assertEqual(list(primary.columns), et.PRIMARY_COLUMNS)
        self.assertEqual(len(primary), len(et.SLICES))
        # 3b: seed_agreement so với điểm seed của chính DistilBERT, spam tách khỏi FPR.
        fz = pd.read_csv(self.output / 'phishfuzzer' / 'scores.csv.gz', dtype={'Type': str, 'Lang': str},
                         keep_default_na=False)
        fz_results = pd.read_csv(self.output / 'phishfuzzer' / 'results.csv')
        self.assertEqual(len(fz_results), len(pf.VARIANTS) * len(pf.SLICES) * len(pf.LANGUAGES))
        part = fz[(fz.url == 'urls') & (fz.header == 'sender')]
        seeds = part[part.kind == 'seed'].set_index('No.')[dx.MODEL_LABEL]
        rephrased = part[part.kind == 'rephrased']
        agree = ((rephrased[dx.MODEL_LABEL] >= threshold).to_numpy() ==
                 (rephrased.Original_ID.map(seeds) >= threshold).to_numpy()).mean()
        row = fz_results[(fz_results.url == 'urls') & (fz_results.header == 'sender') &
                         (fz_results.Slice == 'rephrased') & (fz_results.Subslice == 'all') &
                         (fz_results.Language == 'all')].iloc[0]
        self.assertAlmostEqual(row.seed_agreement, agree, places=12)
        spam = part[(part.kind == 'seed') & (part.Type == 'Spam')]
        row = fz_results[(fz_results.url == 'urls') & (fz_results.header == 'sender') & (fz_results.Slice == 'spam') &
                         (fz_results.Subslice == 'all') & (fz_results.Language == 'all')].iloc[0]
        self.assertEqual(int(row.n_spam), len(spam))
        self.assertAlmostEqual(row.spam_flag_rate, float((spam[dx.MODEL_LABEL] >= threshold).mean()), places=12)
        self.assertEqual(int(row.n_valid) + int(row.n_phishing), 0)

    def test_comparison_partner_values_equal_their_results_csv_cells(self):
        self.assertEqual(self.code, 0, self.log)
        for dataset in dx.DATASETS:
            keys = dataset.result_keys
            comparison = pd.read_csv(self.output / dataset.name / 'comparison.csv', dtype=str, keep_default_na=False)
            stored = pd.read_csv(self.world[f'{dataset.name}_run'] / 'results.csv', dtype=str, keep_default_na=False)
            mine = pd.read_csv(self.output / dataset.name / 'results.csv', dtype=str, keep_default_na=False)
            metrics = [c for c in stored.columns if c not in ('Detector', 'Model', 'primary', *keys)]
            self.assertEqual(len(comparison), len(mine))
            index = pd.MultiIndex.from_frame(comparison[keys])
            for _, detector, prefix in dx.PARTNERS:
                part = stored[(stored.Detector == detector) & (stored.Model == 'MLP')].set_index(keys).reindex(index)
                for metric in metrics:
                    self.assertEqual(comparison[f'{prefix}_{metric}'].tolist(), part[metric].tolist(),
                                     (dataset.name, detector, metric))
            for metric in metrics:
                self.assertEqual(comparison[f'{dx.MODEL_LABEL}_{metric}'].tolist(), mine[metric].tolist())
            numeric = pd.read_csv(self.output / dataset.name / 'comparison.csv')
            for _, _, prefix in dx.PARTNERS:
                delta = pd.to_numeric(numeric[f'{dx.MODEL_LABEL}_recall'], errors='coerce') - \
                    pd.to_numeric(numeric[f'{prefix}_recall'], errors='coerce')
                np.testing.assert_allclose(numeric[f'Delta_{prefix}_recall'], delta, equal_nan=True)
            summary = state_of(self.output)['datasets'][dataset.name]
            self.assertEqual(summary['partner_cells_equal_to_results_csv'], 2 * len(metrics) * len(comparison))

    def test_paired_tests(self):
        self.assertEqual(self.code, 0, self.log)
        state = state_of(self.output)
        threshold = state['config']['distilbert_run']['threshold']
        for dataset in dx.DATASETS:
            run = self.world[f'{dataset.name}_run']
            tests = pd.read_csv(self.output / dataset.name / 'paired_tests.csv')
            slices = dx.BOOTSTRAP[dataset.name]['slices']
            self.assertEqual(len(tests), len(slices) * 2 * len(dx.PAIRED_METRICS))
            self.assertEqual(sorted(set(tests.Partner)), ['E-PhishGen MLP', 'IAP MLP'])
            self.assertEqual(set(tests.Metric), set(dx.PAIRED_METRICS))
            self.assertEqual(sorted(set(tests.Slice)), sorted(slices))
            self.assertTrue((tests['Bootstrap-resamples'] == 1000).all() and (tests['Bootstrap-seed'] == 0).all())
            self.assertTrue((tests['Model-threshold'] == threshold).all())
            self.assertEqual(dict(zip(tests.Partner, tests['Partner-threshold'])),
                             {'IAP MLP': THRESHOLDS['IAP']['MLP'], 'E-PhishGen MLP': THRESHOLDS['EPhishGen']['MLP']})
            stored = pd.read_csv(run / 'results.csv')
            for name in slices:
                cell = dataset.primary_cell(name)
                mask = (stored.Detector == 'IAP') & (stored.Model == 'MLP')
                for key, value in cell.items():
                    mask &= stored[key] == value
                recall = tests[(tests.Slice == name) & (tests.Partner == 'IAP MLP') & (tests.Metric == 'Recall')]
                self.assertAlmostEqual(recall['Partner-value'].iat[0], stored[mask].recall.iat[0], places=12)
                self.assertEqual(int(recall.n_phishing.iat[0]), int(stored[mask].n_phishing.iat[0]))
        # 3a: mỗi email là một cụm; 3b: cụm là seed (Original_ID), spam không vào.
        tests = pd.read_csv(self.output / 'ephishllm' / 'paired_tests.csv')
        self.assertTrue((tests.Clusters == tests.n).all())
        fz = pd.read_csv(self.output / 'phishfuzzer' / 'scores.csv.gz', dtype={'Type': str}, keep_default_na=False)
        part = fz[(fz.url == 'urls') & (fz.header == 'sender') & (fz.Type != 'Spam')]
        tests = pd.read_csv(self.output / 'phishfuzzer' / 'paired_tests.csv')
        seeds = part[(part.kind == 'seed') & (part.seed_family == 'manual')]
        rephrased = part[part.kind == 'rephrased']
        manual = tests[tests.Slice == 'manual_seed']
        self.assertTrue((manual.Clusters == len(seeds)).all() and (manual.n == len(seeds)).all())
        re_rows = tests[tests.Slice == 'rephrased']
        self.assertTrue((re_rows.n == len(rephrased)).all())
        self.assertTrue((re_rows.Clusters == rephrased.Original_ID.nunique()).all())
        self.assertLess(rephrased.Original_ID.nunique(), len(rephrased))

    def test_resume_skips_finished_datasets(self):
        output = self.finished_copy('resume')
        before = state_of(output)['outputs_sha256']
        with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')), \
                mock.patch.object(db, 'encode_texts', side_effect=AssertionError('must not tokenize')), \
                mock.patch.object(et, 'external_fields', side_effect=AssertionError('must not read fields')), \
                mock.patch.object(pf, 'external_fields', side_effect=AssertionError('must not read fields')):
            code, log = run_world(self.world, output)
        self.assertEqual(code, 0, log)
        self.assertIn('already complete', log)
        self.assertEqual(state_of(output)['outputs_sha256'], before)

    def test_unfinished_dataset_reuses_its_token_and_score_sidecars(self):
        output = self.finished_copy('partial')
        before = {n: h for n, h in state_of(output)['outputs_sha256'].items() if not n.endswith('.gz')}
        (output / 'phishfuzzer' / dx.DATASET_RECORD).unlink()
        for name in dx.DATASET_FILES:
            (output / 'phishfuzzer' / name).unlink()
        with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')), \
                mock.patch.object(db, 'encode_texts', side_effect=AssertionError('must not tokenize')), \
                mock.patch.object(pf, 'external_fields', side_effect=AssertionError('must not read fields')):
            code, log = run_world(self.world, output)
        self.assertEqual(code, 0, log)
        after = {n: h for n, h in state_of(output)['outputs_sha256'].items() if not n.endswith('.gz')}
        self.assertEqual(after, before)

    def test_tampered_sidecars_are_refused(self):
        for target in ('ephishllm/scores/strip.npz', 'phishfuzzer/tokens/urls.npz', 'ephishllm/comparison.csv',
                       'phishfuzzer/scores.csv.gz', dx.REPRODUCTION):
            with self.subTest(target=target):
                output = self.finished_copy('tamper_' + target.replace('/', '_').replace('.', '_'))
                flip_last_byte(output / target)
                with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                    code, log = run_world(self.world, output)
                self.assertEqual(code, 2, log)
                self.assertIn(Path(target).name, log)
                self.assertEqual(state_of(output)['status'], 'refused')

    def test_tampered_sidecar_of_an_unfinished_dataset_is_refused(self):
        """dataset.json chưa có (tập chưa xong): chỉ hash trong sidecar token/điểm bảo vệ file đã lưu."""
        for target in ('phishfuzzer/tokens/urls.npz', 'phishfuzzer/scores/body_only.npz'):
            with self.subTest(target=target):
                output = self.finished_copy('unfinished_' + target.replace('/', '_').replace('.', '_'))
                (output / 'phishfuzzer' / dx.DATASET_RECORD).unlink()
                flip_last_byte(output / target)
                with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                    code, log = run_world(self.world, output)
                self.assertEqual(code, 2, log)
                self.assertIn(Path(target).name, log)
                self.assertEqual(state_of(output)['status'], 'refused')
                self.assertFalse((output / 'phishfuzzer' / dx.DATASET_RECORD).exists())

    def test_edited_4a_files_are_refused_on_resume(self):
        """Sidecar tái lập đã có nên không chấm lại test: hash của các file 4a là lớp bảo vệ duy nhất."""
        run = self.world['distilbert_run']

        def edit_config(path):
            state = json.loads(path.read_text(encoding='utf-8'))
            state['finished'] = 'edited'
            path.write_text(json.dumps(state), encoding='utf-8')

        for name, edit in (('scores/test.npz', flip_last_byte), ('test_scores.csv.gz', flip_last_byte),
                           ('run_config.json', edit_config)):
            with self.subTest(file=name):
                output = self.finished_copy('edit4a_' + name.replace('/', '_').replace('.', '_'))
                path = run / name
                original = path.read_bytes()
                try:
                    edit(path)
                    with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                        code, log = run_world(self.world, output)
                finally:
                    path.write_bytes(original)
                self.assertEqual(code, 2, log)
                self.assertIn('run_config_sha256' if name == 'run_config.json' else Path(name).name, log)
                self.assertEqual(state_of(output)['status'], 'complete')

    def test_stale_lock_is_refused(self):
        output = self.finished_copy('locked')
        (output / 'lock').write_text('pid=1\n', encoding='utf-8')
        code, log = run_world(self.world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('lock', log)
        self.assertTrue((output / 'lock').exists())

    def test_edited_pinned_input_or_module_refuses_before_scoring(self):
        with self.subTest(input='code_hash'):
            output = self.finished_copy('edit_code_hash')
            changed = {**dx.code_hashes(), 'phishfuzzer_test.py': '0' * 64}
            with mock.patch.object(dx, 'code_hashes', return_value=changed), \
                    mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                code, log = run_world(self.world, output)
            self.assertEqual(code, 2, log)
            self.assertIn('code_sha256.phishfuzzer_test.py', log)
            self.assertEqual(state_of(output)['status'], 'complete')
        edits = {'ephishllm_rows': lambda w: [w['ephishllm_run'] / 'rows.csv'],
                 'phishfuzzer_emails': lambda w: [w['phishfuzzer_run'] / 'emails.zip'],
                 'weights': lambda w: [w['weights'] / 'model.safetensors'],
                 'selected_model': lambda w: [w['distilbert_run'] / 'selected_model' / 'model.safetensors'],
                 'test_tokens': lambda w: [w['distilbert_run'] / 'tokens' / 'test.npz']}
        for name, locate in edits.items():
            with self.subTest(input=name):
                output = self.finished_copy('edit_' + name)
                path, = locate(self.world)
                original = path.read_bytes()
                try:
                    flip_last_byte(path)
                    with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                        code, log = run_world(self.world, output)
                finally:
                    path.write_bytes(original)  # thế giới gốc dùng chung cho các test khác
                self.assertEqual(code, 2, log)
                self.assertIn(path.name, log)
                self.assertEqual(state_of(output)['status'], 'complete')
        with self.subTest(input='results_csv_with_consistent_manifest'):
            output = self.finished_copy('edit_results')
            run = self.world['ephishllm_run']
            originals = {p: p.read_bytes() for p in (run / 'results.csv', run / 'manifest.json')}
            try:
                frame = pd.read_csv(run / 'results.csv')
                frame.loc[0, 'FPR'] = 0.123
                frame.to_csv(run / 'results.csv', index=False)
                manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
                manifest['outputs_sha256']['results.csv'] = sha256(run / 'results.csv')
                (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                    code, log = run_world(self.world, output)
            finally:
                for path, content in originals.items():
                    path.write_bytes(content)
            self.assertEqual(code, 2, log)
            self.assertIn('datasets.ephishllm.manifest_sha256', log)
            self.assertEqual(state_of(output)['status'], 'complete')


# ---------------------------------------------------------------------------------------------------------------
# Từ chối
# ---------------------------------------------------------------------------------------------------------------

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
        return copy_world(self.world, self.tmp / name), self.tmp / f'{name}_runs' / 'distilbert_external'

    def assert_nothing_written(self, code, log, output, name=None):
        self.assertEqual(code, 2, log)
        if name is not None:
            self.assertIn(name, log)
        self.assertFalse(output.exists())

    def test_tampered_3a_or_3b_output_scores_nothing(self):
        for key, name in (('ephishllm_run', 'rows.csv'), ('ephishllm_run', 'emails.zip'),
                          ('phishfuzzer_run', 'scores.csv.gz'), ('phishfuzzer_run', 'results.csv')):
            with self.subTest(file=f'{key}/{name}'):
                world, output = self.fresh(f'tamper_{key}_{name.replace(".", "_")}')
                flip_last_byte(world[key] / name)
                with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                    code, log = run_world(world, output)
                self.assert_nothing_written(code, log, output, name)

    def test_tampered_4a_checkpoint_scores_nothing(self):
        world, output = self.fresh('checkpoint')
        flip_last_byte(world['distilbert_run'] / 'selected_model' / 'model.safetensors')
        with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
            code, log = run_world(world, output)
        self.assert_nothing_written(code, log, output, 'model.safetensors')

    def test_semantic_input_refusals_write_nothing(self):
        world, output = self.fresh('semantic')
        config_path = world['distilbert_run'] / 'run_config.json'
        manifest_path = world['ephishllm_run'] / 'manifest.json'

        def edit_json(path, change):
            value = json.loads(path.read_text(encoding='utf-8'))
            change(value)
            path.write_text(json.dumps(value), encoding='utf-8')

        def drop_fp16(state):
            del state['config']['hyperparameters']['fp16_autocast']

        cases = {
            'status': (config_path, lambda s: s.update(status='running'), 'not a complete'),
            'test_used_for_selection': (config_path, lambda s: s.update(test_used_for_selection=True),
                                        'not a complete'),
            'threshold': (config_path, lambda s: s['threshold'].update(threshold=1.5), 'threshold'),
            'missing_hyperparameter': (config_path, drop_fp16, 'fp16_autocast'),
            'selected_epoch': (config_path, lambda s: s.update(selected_epoch=2), 'do not belong together'),
            'test_rows': (config_path, lambda s: s.update(test_rows=TEST_ROWS + 1), 'test_rows'),
            'transformers_version': (config_path, lambda s: s['config']['libraries'].update(transformers='0.0.1'),
                                     'transformers'),
            'primary_models': (manifest_path, lambda m: m['primary_models'].update(IAP='XGBoost'), 'primary models'),
        }
        for name, (path, change, message) in cases.items():
            with self.subTest(case=name):
                original = path.read_bytes()
                try:
                    edit_json(path, change)
                    with mock.patch.object(db, 'predict_margins', side_effect=AssertionError('must not score')):
                        code, log = run_world(world, output)
                finally:
                    path.write_bytes(original)
                self.assert_nothing_written(code, log, output, message)

    def test_misaligned_partner_scores_are_refused(self):
        world, output = self.fresh('partner')
        run = world['ephishllm_run']
        scores = pd.read_csv(run / 'scores.csv.gz', keep_default_na=False, dtype={'Language': str, 'Slice': str},
                             float_precision='round_trip')
        threshold = THRESHOLDS['IAP']['MLP']
        primary = scores[(scores.placeholder == 'strip') & (scores.header == 'bare')]
        flagged = primary['IAP:MLP'] >= threshold
        first = primary[(primary.type == 0) & flagged].index
        second = primary[(primary.type == 1) & ~flagged].index
        if not len(first) or not len(second):
            first = primary[(primary.type == 0) & ~flagged].index
            second = primary[(primary.type == 1) & flagged].index
        a, b = first[0], second[0]
        scores.loc[[a, b], 'IAP:MLP'] = scores.loc[[b, a], 'IAP:MLP'].to_numpy()
        scores.to_csv(run / 'scores.csv.gz', index=False, compression='gzip')
        manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        manifest['outputs_sha256']['scores.csv.gz'] = sha256(run / 'scores.csv.gz')
        (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('not aligned', log)
        self.assertEqual(state_of(output)['status'], 'refused')
        for name in dx.DATASET_FILES:
            self.assertFalse((output / 'ephishllm' / name).exists(), name)

    def test_wrong_dataset_run_is_refused(self):
        world, output = self.fresh('swapped')
        code, log = run_world(world, output, ephishllm_run=world['phishfuzzer_run'])
        self.assert_nothing_written(code, log, output, 'phishfuzzer')

    def test_no_cuda_without_allow_cpu_is_refused(self):
        world, output = self.fresh('no_cuda')
        code, log = run_world(world, output, allow_cpu=False)
        self.assert_nothing_written(code, log, output, 'CUDA')

    def test_reproduction_label_flip_writes_no_external_score(self):
        world, output = self.fresh('reproduction')
        run = world['distilbert_run']
        state = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        threshold = state['threshold']['threshold']
        with np.load(run / 'scores' / 'test.npz') as archive:
            margins = archive['margin'].copy()
        index = 3
        margins[index] = -50.0 if db.probabilities(margins[index]) >= threshold else 50.0
        np.savez(run / 'scores' / 'test.npz', margin=margins)
        # Run 4a tự nhất quán (hash điểm test đã ghi lại): chỉ phép kiểm tái lập mới bắt được.
        state['test_scores']['sha256'] = sha256(run / 'scores' / 'test.npz')
        (run / 'run_config.json').write_text(json.dumps(state), encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('reproduction failed', log)
        result = state_of(output)
        self.assertEqual(result['status'], 'refused')
        self.assertEqual(result['reproduction']['label_flips'], 1)
        self.assertFalse(result['reproduction']['passed'])
        mismatch = pd.read_csv(output / dx.MISMATCH_FILE)
        self.assertEqual(mismatch.test_index.tolist(), [index])
        self.assertFalse((output / dx.REPRODUCTION).exists())
        for dataset in dx.DATASETS:
            self.assertFalse((output / dataset.name).exists(), dataset.name)

    def test_fields_differing_across_header_variants_score_nothing_for_that_dataset(self):
        world, output = self.fresh('fields')
        run = world['ephishllm_run']
        with zipfile.ZipFile(run / 'emails.zip') as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        name = et.member_name(0, 'strip', 'envelope')
        members[name] = members[name].replace(b'Subject: ', b'Subject: Changed ', 1)
        emails = {}
        for member, data in members.items():
            row, placeholder, header = member[:-4].split('_', 1)[0], *member[:-4].split('_', 1)[1].rsplit('_', 1)
            emails[(int(row), placeholder, header)] = data
        et.write_emails_zip(run / 'emails.zip', emails)
        manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        manifest['outputs_sha256']['emails.zip'] = sha256(run / 'emails.zip')
        (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('differ across header variants', log)
        self.assertEqual(state_of(output)['status'], 'refused')
        self.assertFalse((output / 'ephishllm' / 'scores').exists())
        self.assertFalse((output / 'ephishllm' / 'tokens').exists())
        self.assertFalse((output / 'phishfuzzer').exists())


class ReexecTest(unittest.TestCase):
    def test_main_reexecs_under_hash_seed_zero(self):
        argv = ['--output', 'somewhere']
        with mock.patch.dict('os.environ'), mock.patch.object(dx.subprocess, 'run') as run:
            os.environ.pop('PYTHONHASHSEED', None)
            run.return_value.returncode = 5
            self.assertEqual(dx.main(argv), 5)
        command, = run.call_args.args
        self.assertEqual(command, [sys.executable, str(Path(dx.__file__).resolve()), *argv])
        self.assertEqual(run.call_args.kwargs['env']['PYTHONHASHSEED'], '0')


if __name__ == '__main__':
    unittest.main()
