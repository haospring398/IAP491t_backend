"""Test offline cho ephishgen_ablation.py (ablation bỏ từng nguồn của baseline TF-IDF E-PhishGen): masks/split_counts
khớp thư mục ablation IAP giả, từ chối khi định nghĩa, export hoặc split_counts khác, kiểm run 1b, phép tính so sánh
trên bảng dựng tay, ngưỡng chỉ từ validation, summarize chạy được trên output, chạy tiếp bỏ qua thí nghiệm đã xong,
thí nghiệm lỗi được ghi lại mà hàng đợi vẫn chạy, khoá cũ bị từ chối. Corpus tổng hợp, không cần mạng; test cần train
được bỏ qua khi thiếu nltk."""
import json
import os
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

import dataset_ablation as da  # noqa: E402
import ephishgen_ablation as ablation  # noqa: E402
import ephishgen_baseline as eb  # noqa: E402
import ephishgen_iap as iap  # noqa: E402
from dataset_audit import record_id  # noqa: E402
from evaluate import select_threshold, validation_rank  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from pipeline_cache import _process  # noqa: E402

try:  # nltk là phụ thuộc tạm thời, không có trong requirements.txt
    import nltk.stem  # noqa: F401
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
needs_nltk = unittest.skipUnless(HAS_NLTK, eb.NLTK_MESSAGE)

# Một Source cho mỗi nhóm của dataset_ablation.
SOURCES = {'phishing-2020': 1, 'phishing_pot': 1, 'EPVME': 1, 'malspam': 1, 'enron': 0, 'spamassassin': 0,
           'trec07p': 0, 'CEAS_08.csv': 0, 'Ling.csv': 0}
ROWS = 20  # dòng mỗi Source mỗi tập: đối chứng random_like bốc 20 dòng, cụm 1 dòng <= 5% mục tiêu
PHISH_WORDS = 'verify account password urgent click suspended invoice login bank confirm security update'.split()
LEGIT_WORDS = 'meeting schedule report project agenda budget lunch review team quarterly draft notes'.split()
SHARED_WORDS = 'please thanks regarding today tomorrow week office email attached hello'.split()
HASH_SEED = {'PYTHONHASHSEED': '0'}


def email_bytes(subject, body):
    return (f'From: a@example.com\nTo: b@example.com\nSubject: {subject}\n'
            f'Content-Type: text/plain; charset=utf-8\n\n{body}\n').encode('utf-8')


def dedup_key(raw):
    result = _process((raw, 'identity', False))
    assert '_error' not in result, result
    return result['_dedup_key']


def build_export(root, seed=0):
    """Export giả dạng train.py --features-only (phishing mode): mỗi email một file thô, metadata 3 split có Group
    suy ra được, mỗi dòng một cụm _group, features_manifest.json có hash các file metadata."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    export = root / 'export'
    export.mkdir(parents=True)
    files, counter = {}, 0
    for split in da.SPLITS:
        records = []
        for source, label in SOURCES.items():
            folder = root / 'corpus' / source
            folder.mkdir(parents=True, exist_ok=True)
            for _ in range(ROWS):
                words = PHISH_WORDS if label else LEGIT_WORDS
                subject = ' '.join(rng.choice(words, 3)) + f' {counter}'
                body = ' '.join(list(rng.choice(words, 8)) + list(rng.choice(SHARED_WORDS, 4))) + f' ref{counter}'
                if label and counter % 3 == 0:
                    body += ' CLICK NOW! http://x.example/a'
                if source == 'phishing-2020':  # dấu để nhận ra dòng Nazario trong feature đã làm sạch
                    subject += ' nazariomark'
                raw = email_bytes(subject, body)
                path = folder / f'{counter}.eml'
                path.write_bytes(raw)
                location = f'{path}:message:0'
                records.append({'RecordId': record_id(location), 'Source': source, 'Location': location,
                                'LabelKind': 'phishing' if label else 'legitimate',
                                'LabelBasis': 'epvme; attack_family=xss (heuristic)' if source == 'EPVME' else 'test',
                                'OriginalLabel': label, 'Class': label, '_dedup_key': dedup_key(raw),
                                '_group': counter})
                counter += 1
        pd.DataFrame(records).to_csv(export / f'{split}_metadata.csv', index=False)
        files[f'{split}_metadata.csv'] = iap.file_sha256(export / f'{split}_metadata.csv')
    manifest = {'kind': 'baseline_features', 'schema': 1, 'target_mode': 'phishing', 'files': files}
    (export / 'features_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return export


def build_iap_ablation(root, export):
    """Thư mục ablation IAP giả: 18 thí nghiệm hoàn tất, split_counts tính bằng chính dataset_ablation, điểm test
    giả của MLP (được chọn) và XGBoost, các CSV của dataset_ablation.test_metrics."""
    folder = Path(root) / 'iap_ablation'
    folder.mkdir(parents=True)
    digest = iap.file_sha256(Path(export) / 'features_manifest.json')
    (folder / da.MARKER).write_text(json.dumps({'export_digest': digest}), encoding='utf-8')
    metadata, _ = da.load_metadata(export)
    test = metadata['test'].reset_index(drop=True)
    y = test.Class.to_numpy()
    for index, (name, definition) in enumerate(da.EXPERIMENTS.items()):
        rng = np.random.default_rng(100 + index)
        drawn = {}
        counts = da.split_counts(metadata, da.removal_masks(metadata, definition, drawn))
        scores = {'MLP': np.clip(0.7 * y + rng.normal(0.15, 0.2, len(y)), 0, 1),
                  'XGBoost': np.clip(0.6 * y + rng.normal(0.2, 0.25, len(y)), 0, 1)}
        decisions = {m: {'threshold': 0.5, 'precision': 0.9, 'recall': 0.9, 'f2': 0.9, 'precision_target': 0.9,
                         'precision_target_met': True, 'average_precision': 0.9} for m in scores}
        overall, by_group, by_source = da.test_metrics(test, scores, decisions, definition)
        target = folder / name
        target.mkdir()
        overall.to_csv(target / 'test_overall.csv', index=False)
        by_group.to_csv(target / 'test_by_group.csv', index=False)
        by_source.to_csv(target / 'test_by_source.csv', index=False)
        pd.DataFrame([{'Model': m, 'candidate': 0, **d} for m, d in decisions.items()]).to_csv(
            target / 'validation_results.csv', index=False)
        np.savez(target / 'test_scores.npz', **{m: s.astype(np.float32) for m, s in scores.items()})
        stored = {'name': name, 'definition': definition, 'definition_version': da.DEFINITION_VERSION,
                  'export_digest': digest, 'doc2vec_epochs': 40, 'python_hash_seed': '0', 'status': 'complete',
                  'selected_model': 'MLP',
                  'models': {m: {**d, 'threshold_constraint_met': True} for m, d in decisions.items()},
                  'held_out_groups': da.held_out_groups(definition), 'split_counts': counts,
                  'test_record_ids_sha256': ablation.record_ids_digest(test),
                  'test_scores_sha256': iap.file_sha256(target / 'test_scores.npz')}
        if drawn:
            stored['random_control'] = drawn
        (target / 'experiment.json').write_text(json.dumps(stored), encoding='utf-8')
    return folder


def build_tfidf_run(root, export, fields_from=None, passed=True):
    """Run 1b giả: manifest.json (status, bước kiểm LinearSVC, hash linearsvc_check.csv, hash fields) và CSV kiểm;
    fields_from: thư mục có fields_<split>.jsonl.gz để chép sang (như run 1b thật)."""
    folder = Path(root) / 'tfidf_run'
    folder.mkdir(parents=True)
    fields_sha256 = None
    if fields_from is not None:
        fields_sha256 = {}
        for split in da.SPLITS:
            shutil.copyfile(Path(fields_from) / f'fields_{split}.jsonl.gz', folder / f'fields_{split}.jsonl.gz')
            fields_sha256[split] = iap.file_sha256(folder / f'fields_{split}.jsonl.gz')
    pd.DataFrame([{'dataset': 'DataA', 'seed': 7, 'abs_delta': 0.0}]).to_csv(folder / 'linearsvc_check.csv',
                                                                             index=False)
    fields_sha256 = fields_sha256 or {split: 'unknown' for split in da.SPLITS}
    manifest = {'status': 'complete', 'linearsvc_check': {'passed': passed, 'mean_abs_delta_f1': 0.0004},
                'outputs_sha256': {'linearsvc_check.csv': iap.file_sha256(folder / 'linearsvc_check.csv')},
                'reread': {split: {'sha256': h} for split, h in fields_sha256.items()},
                'config': {'export_sha256': iap.check_export(export)}}
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


def edit_json(path, change):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    change(value)
    Path(path).write_text(json.dumps(value), encoding='utf-8')


class CheckTest(unittest.TestCase):
    """Kiểm đầu vào, không train (không cần nltk)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.export = build_export(cls.tmp)
        cls.iap_dir = build_iap_ablation(cls.tmp, cls.export)
        cls.metadata, _ = da.load_metadata(cls.export)
        cls.digest = iap.file_sha256(cls.export / 'features_manifest.json')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def copy_iap(self, label):
        target = self.tmp / f'iap_{label}'
        shutil.copytree(self.iap_dir, target)
        self.addCleanup(shutil.rmtree, target, ignore_errors=True)
        return target

    def test_masks_and_split_counts_match_the_iap_folder(self):
        plan, pins = ablation.check_iap_ablation(self.iap_dir, self.metadata, self.digest)
        self.assertEqual(list(plan), list(da.EXPERIMENTS))
        self.assertEqual(set(pins), set(da.EXPERIMENTS))
        for name, entry in plan.items():
            stored = json.loads((self.iap_dir / name / 'experiment.json').read_text(encoding='utf-8'))
            self.assertEqual(entry['counts'], stored['split_counts'], name)
            self.assertFalse(entry['masks']['test'].any(), name)  # tập test luôn đầy đủ
            self.assertEqual(pins[name]['test_scores_sha256'], stored['test_scores_sha256'])
        masks = plan['without_nazario']['masks']
        for split in ('train', 'validation'):
            groups = self.metadata[split].Group.to_numpy()
            self.assertTrue(np.array_equal(masks[split], groups == 'nazario'))
        random = plan['random_like_nazario']
        self.assertEqual(sum(random['counts']['train']['removed'].values()), ROWS)
        self.assertIn('train', random['drawn'])

    def test_definition_or_digest_drift_names_the_experiment(self):
        cases = {'definition': lambda v: v.update(definition={'kind': 'without', 'groups': ['trec'], 'seed': 42}),
                 'definition_version': lambda v: v.update(definition_version=da.DEFINITION_VERSION + 1),
                 'export_digest': lambda v: v.update(export_digest='0' * 64),
                 'status': lambda v: v.update(status='failed'),
                 'test_record_ids_sha256': lambda v: v.update(test_record_ids_sha256='0' * 64)}
        for label, change in cases.items():
            with self.subTest(label):
                folder = self.copy_iap(label)
                edit_json(folder / 'without_ling' / 'experiment.json', change)
                with self.assertRaisesRegex(ablation.DefinitionDrift, 'without_ling'):
                    ablation.check_iap_ablation(folder, self.metadata, self.digest)
        with self.subTest('lock'):
            folder = self.copy_iap('lock')
            (folder / 'without_ling' / 'lock').write_text('pid=1', encoding='utf-8')
            with self.assertRaisesRegex(ablation.DefinitionDrift, 'without_ling is locked'):
                ablation.check_iap_ablation(folder, self.metadata, self.digest)
        with self.subTest('random_control'):
            folder = self.copy_iap('random_control')

            def change(value):
                value['random_control']['train']['removed_clusters'] += 1
            edit_json(folder / 'random_like_nazario' / 'experiment.json', change)
            with self.assertRaisesRegex(ablation.DefinitionDrift, 'random_like_nazario: random_control differs'):
                ablation.check_iap_ablation(folder, self.metadata, self.digest)

    def test_split_count_drift_refused(self):
        folder = self.copy_iap('counts')

        def change(value):
            value['split_counts']['train']['kept']['0'] += 1
        edit_json(folder / 'random_like_nazario' / 'experiment.json', change)
        with self.assertRaisesRegex(ablation.DefinitionDrift, 'random_like_nazario: split_counts differ'):
            ablation.check_iap_ablation(folder, self.metadata, self.digest)

    def test_edited_scores_or_missing_experiment_refused(self):
        folder = self.copy_iap('scores')
        with open(folder / 'only_epvme' / 'test_scores.npz', 'ab') as handle:
            handle.write(b'\x00')
        with self.assertRaisesRegex(ablation.DefinitionDrift, 'only_epvme'):
            ablation.check_iap_ablation(folder, self.metadata, self.digest)
        folder = self.copy_iap('missing')
        shutil.rmtree(folder / 'without_malspam')
        with self.assertRaisesRegex(ablation.DefinitionDrift, 'without_malspam'):
            ablation.check_iap_ablation(folder, self.metadata, self.digest)

    def test_tfidf_run_must_be_complete_with_a_passed_linearsvc_check(self):
        good = build_tfidf_run(self.tmp / 'good', self.export)
        self.assertEqual(ablation.check_tfidf_run(good)['linearsvc_check_sha256'],
                         iap.file_sha256(good / 'linearsvc_check.csv'))
        failed = build_tfidf_run(self.tmp / 'failed', self.export, passed=False)
        with self.assertRaisesRegex(iap.ConfigMismatch, 'did not pass'):
            ablation.check_tfidf_run(failed)
        edited = build_tfidf_run(self.tmp / 'edited', self.export)
        with open(edited / 'linearsvc_check.csv', 'a', encoding='utf-8') as handle:
            handle.write('DataB,7,0.5\n')
        with self.assertRaisesRegex(iap.ConfigMismatch, 'does not match the hash'):
            ablation.check_tfidf_run(edited)
        incomplete = build_tfidf_run(self.tmp / 'incomplete', self.export)
        edit_json(incomplete / 'manifest.json', lambda v: v.update(status='incomplete'))
        with self.assertRaisesRegex(iap.ConfigMismatch, 'status complete'):
            ablation.check_tfidf_run(incomplete)

    def test_unknown_experiment_is_an_argparse_error(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            ablation.main(['--export', 'x', '--iap-ablation', 'y', '--tfidf-run', 'z', '--output', 'w',
                           '--experiments', 'reference', 'without_mystery'])
        self.assertEqual(caught.exception.code, 2)

    def test_thresholds_use_only_validation_scores(self):
        rng = np.random.default_rng(3)
        y_val = np.array([0, 1] * 30)
        results = {'A': {'validation_scores': y_val * 0.5 + rng.random(60) * 0.6, 'test_scores': rng.random(10),
                         'convergence_warnings': []},
                   'B': {'validation_scores': rng.random(60), 'test_scores': rng.random(10),
                         'convergence_warnings': ['x']}}
        decisions = ablation.choose_thresholds(y_val, results, 0.9)
        for name, result in results.items():
            expected = select_threshold(y_val, result['validation_scores'], 0.9)
            self.assertEqual({k: decisions[name][k] for k in expected}, expected)
            self.assertAlmostEqual(decisions[name]['average_precision'],
                                   average_precision_score(y_val, result['validation_scores']))
        self.assertTrue(decisions['B']['convergence_warning'])
        # Đổi điểm test không đổi gì.
        changed = {n: {**r, 'test_scores': r['test_scores'][::-1] + 5} for n, r in results.items()}
        self.assertEqual(ablation.choose_thresholds(y_val, changed, 0.9), decisions)


class ComparisonMathTest(unittest.TestCase):
    """build_comparison trên bảng dựng tay."""

    @staticmethod
    def frame(rows, selected):
        frame = pd.DataFrame(rows, columns=['Experiment', 'Model', 'Group', 'Rate', 'Class', 'held_out'])
        frame['Selected-on-validation'] = [selected[e] == m for e, m in zip(frame.Experiment, frame.Model)]
        return frame

    def test_deltas_seed_band_and_drop_gap(self):
        ours = self.frame([
            ('reference', 'RF', 'nazario', 0.90, 1, False), ('reference', 'MLP', 'nazario', 0.95, 1, False),
            ('reference_seed43', 'RF', 'nazario', 0.88, 1, False), ('reference_seed43', 'MLP', 'nazario', 0.9, 1, False),
            ('reference_seed44', 'RF', 'nazario', 0.91, 1, False), ('reference_seed44', 'MLP', 'nazario', 0.9, 1, False),
            ('without_nazario', 'RF', 'nazario', 0.60, 1, True), ('without_nazario', 'MLP', 'nazario', 0.70, 1, True),
            ('without_enron', 'RF', 'nazario', 0.895, 1, False), ('without_enron', 'MLP', 'nazario', 0.5, 1, False)],
            {'reference': 'RF', 'reference_seed43': 'RF', 'reference_seed44': 'MLP', 'without_nazario': 'MLP',
             'without_enron': 'RF'})
        theirs = self.frame([
            ('reference', 'MLP', 'nazario', 0.99, 1, False), ('reference', 'XGBoost', 'nazario', 0.97, 1, False),
            ('reference_seed43', 'MLP', 'nazario', 0.98, 1, False),
            ('reference_seed44', 'MLP', 'nazario', 0.995, 1, False),
            ('without_nazario', 'MLP', 'nazario', 0.80, 1, True), ('without_nazario', 'XGBoost', 'nazario', 0.9, 1, True),
            ('without_enron', 'MLP', 'nazario', 0.97, 1, False),
            ('only_epvme', 'MLP', 'nazario', 0.5, 1, True)],  # chưa chạy ở phía E-PhishGen: không có dòng
            {'reference': 'MLP', 'reference_seed43': 'MLP', 'reference_seed44': 'MLP',
             'without_nazario': 'XGBoost', 'without_enron': 'MLP', 'only_epvme': 'MLP'})
        result = ablation.build_comparison(ours, theirs, ['Group'], 'Rate', {'EPhishGen': 'RF', 'IAP': 'MLP'},
                                           descriptors=('Class', 'held_out'))
        self.assertEqual(list(result.Experiment),
                         ['reference', 'reference_seed43', 'reference_seed44', 'without_nazario', 'without_enron'])
        row = result.set_index('Experiment').loc['without_nazario']
        self.assertTrue(row.held_out)
        self.assertEqual((row.EPhishGen_fixed_family, row.IAP_fixed_family), ('RF', 'MLP'))
        self.assertAlmostEqual(row.EPhishGen_Rate, 0.60)
        self.assertAlmostEqual(row.EPhishGen_delta, 0.60 - 0.90)
        self.assertAlmostEqual(row.IAP_delta, 0.80 - 0.99)
        self.assertAlmostEqual(row.Drop_gap, (0.60 - 0.90) - (0.80 - 0.99))
        self.assertEqual((row.EPhishGen_seed_min, row.EPhishGen_seed_max), (0.88, 0.91))
        self.assertEqual((row.IAP_seed_min, row.IAP_seed_max), (0.98, 0.995))
        self.assertTrue(row.EPhishGen_outside_seed_range)
        self.assertTrue(row.IAP_outside_seed_range)
        self.assertEqual((row.EPhishGen_selected_model, row.EPhishGen_selected_Rate), ('MLP', 0.70))
        self.assertEqual((row.IAP_selected_model, row.IAP_selected_Rate), ('XGBoost', 0.9))
        inside = result.set_index('Experiment').loc['without_enron']
        self.assertFalse(inside.EPhishGen_outside_seed_range)  # 0,895 nằm trong [0,88; 0,91]
        self.assertTrue(inside.IAP_outside_seed_range)  # 0,97 < 0,98
        reference = result.set_index('Experiment').loc['reference']
        self.assertTrue(pd.isna(reference.EPhishGen_delta) and pd.isna(reference.Drop_gap))
        self.assertTrue(pd.isna(reference.EPhishGen_outside_seed_range))
        seed = result.set_index('Experiment').loc['reference_seed43']
        self.assertAlmostEqual(seed.EPhishGen_delta, 0.88 - 0.90)  # seed vẫn có delta so với reference
        self.assertTrue(pd.isna(seed.IAP_outside_seed_range))

    def test_single_seed_leaves_the_band_empty(self):
        ours = self.frame([('reference', 'RF', 'enron', 0.01, 0, False),
                           ('without_enron', 'RF', 'enron', 0.03, 0, True)],
                          {'reference': 'RF', 'without_enron': 'RF'})
        result = ablation.build_comparison(ours, ours, ['Group'], 'Rate', {'EPhishGen': 'RF', 'IAP': 'RF'})
        row = result.set_index('Experiment').loc['without_enron']
        self.assertTrue(pd.isna(row.EPhishGen_seed_min) and pd.isna(row.EPhishGen_outside_seed_range))
        self.assertAlmostEqual(row.Drop_gap, 0.0)


@needs_nltk
class RunTest(unittest.TestCase):
    """Chạy CLI thật (train 5 model) trên corpus tổng hợp."""
    FIRST = ['reference', 'reference_seed43', 'without_nazario']

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.export = build_export(cls.tmp)
        cls.iap_dir = build_iap_ablation(cls.tmp, cls.export)
        # Fields của "run 1b" = một lần đọc lại riêng: kiểm cờ fields_match_tfidf_run và tính tất định.
        reread_dir = cls.tmp / 'reread'
        reread_dir.mkdir()
        with redirect_stdout(StringIO()):
            iap.run_reread(reread_dir, iap.load_metadata(cls.export), 1)
        cls.tfidf = build_tfidf_run(cls.tmp, cls.export, fields_from=reread_dir)
        cls.output = cls.tmp / 'out'
        # Bọc fit_and_score (chạy thật) để kiểm tập con mà mỗi thí nghiệm nhận được.
        real, cls.calls = ablation.fit_and_score, []

        def recording(frames, labels, seed):
            cls.calls.append({'seed': seed, 'lengths': {s: len(labels[s]) for s in da.SPLITS},
                              'frame_lengths': {s: len(frames[s]) for s in da.SPLITS},
                              'train_subjects': list(frames['train'].subject_clean)})
            return real(frames, labels, seed)
        with mock.patch.object(ablation, 'fit_and_score', side_effect=recording):
            cls.first = cls.run_main(cls.output, *(['--experiments'] + cls.FIRST))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def run_main(cls, output, *extra, iap_dir=None):
        out, err = StringIO(), StringIO()
        with mock.patch.dict(os.environ, HASH_SEED), redirect_stdout(out), redirect_stderr(err):
            code = ablation.main(['--export', str(cls.export), '--iap-ablation', str(iap_dir or cls.iap_dir),
                                  '--tfidf-run', str(cls.tfidf), '--output', str(output), '--workers', '1', *extra])
        return code, out.getvalue(), err.getvalue()

    def manifest(self, output=None):
        return json.loads(((output or self.output) / 'manifest.json').read_text(encoding='utf-8'))

    def test_outputs_match_iap_rows_and_summarize_runs(self):
        code, out, err = self.first
        self.assertEqual(code, 0, err + out)
        manifest = self.manifest()
        self.assertEqual(manifest['status'], 'partial')  # 3 của 18 thí nghiệm
        # Cùng nội dung; hash file .gz khác vì header gzip ghi mtime.
        self.assertEqual({s: v['content_identical'] for s, v in manifest['fields_match_tfidf_run'].items()},
                         {s: True for s in da.SPLITS})
        self.assertFalse(manifest['comparison']['skipped'])
        for name in self.FIRST:
            folder = self.output / name
            for file in ablation.EXPERIMENT_FILES:
                self.assertTrue((folder / file).exists(), f'{name}/{file}')
            stored = json.loads((folder / 'experiment.json').read_text(encoding='utf-8'))
            theirs = json.loads((self.iap_dir / name / 'experiment.json').read_text(encoding='utf-8'))
            self.assertEqual(stored['status'], 'complete')
            self.assertEqual(stored['test_record_ids_sha256'], theirs['test_record_ids_sha256'])
            self.assertEqual(stored['split_counts'], theirs['split_counts'])
            self.assertIsNone(stored['doc2vec_epochs'])
            self.assertEqual(stored['python_hash_seed'], '0')
            self.assertEqual(set(stored['models']), set(eb.MODELS))
            self.assertTrue(stored['models']['SVM']['estimator'].startswith('LinearSVC('))
            self.assertEqual(stored['models']['SVM']['score'], 'decision_function')
            self.assertIn(stored['selected_model'], eb.MODELS)
            self.assertEqual(stored['selected_model'],
                             max(stored['models'], key=lambda m: validation_rank(stored['models'][m])))
            with np.load(folder / 'test_scores.npz') as scores:
                self.assertEqual(set(scores.files), set(eb.MODELS))
                self.assertEqual(scores['LR'].dtype, np.float32)
                self.assertEqual(len(scores['LR']), len(SOURCES) * ROWS)
        self.assertEqual(json.loads((self.output / 'without_nazario' / 'experiment.json').read_text(
            encoding='utf-8'))['held_out_groups'], ['nazario'])
        for file in ('summary_overall.csv', 'summary_by_group.csv', 'summary_fixed_classifier.csv', 'seed_spread.csv',
                     'summary_operating_points.csv', *ablation.COMPARISON_FILES):
            self.assertTrue((self.output / file).exists(), file)
        self.assertFalse(list(self.output.rglob('*.pkl')))
        self.assertFalse((self.output / 'lock').exists())
        # Thư mục IAP chỉ được đọc.
        self.assertFalse((self.iap_dir / 'summary_overall.csv').exists())

    def test_each_experiment_trains_on_its_masked_subset_and_scores_the_full_test(self):
        self.assertEqual(len(self.calls), len(self.FIRST))
        full_test = len(SOURCES) * ROWS
        for name, call in zip(self.FIRST, self.calls):
            counts = json.loads((self.iap_dir / name / 'experiment.json').read_text(encoding='utf-8'))['split_counts']
            for split in ('train', 'validation'):
                kept = sum(counts[split]['kept'].values())
                self.assertEqual(call['lengths'][split], kept, f'{name} {split}')
                self.assertEqual(call['frame_lengths'][split], kept, f'{name} {split}')
            self.assertEqual(call['lengths']['test'], full_test, name)
            self.assertEqual(call['frame_lengths']['test'], full_test, name)
            self.assertEqual(call['seed'], da.EXPERIMENTS[name]['seed'])
        by_name = dict(zip(self.FIRST, self.calls))
        self.assertTrue(any('nazariomark' in s for s in by_name['reference']['train_subjects']))
        self.assertFalse(any('nazariomark' in s for s in by_name['without_nazario']['train_subjects']))
        self.assertLess(by_name['without_nazario']['lengths']['train'], by_name['reference']['lengths']['train'])

    def test_summarize_refused_when_iap_inputs_changed(self):
        changed = self.tmp / 'iap_changed_csv'
        shutil.copytree(self.iap_dir, changed)
        path = changed / 'without_ling' / 'test_by_group.csv'
        path.write_text(path.read_text(encoding='utf-8').replace('False', 'false', 1), encoding='utf-8')
        code, out, err = self.run_main(self.output, '--summarize', iap_dir=changed)
        self.assertEqual(code, 2, err + out)
        self.assertIn('other inputs', err)

    def test_code_edited_during_the_queue_fails_the_experiment(self):
        output = self.tmp / 'out_code_edit'
        real, calls = ablation.loaded_code, []

        def edited():
            calls.append(1)
            hashes = real()
            if len(calls) > 1:  # lần đầu là run_config.json; sau đó code "đã sửa"
                hashes['train.py'] = '0' * 64
            return hashes
        with mock.patch.object(ablation, 'loaded_code', side_effect=edited), \
                mock.patch.object(ablation, 'fit_and_score', side_effect=AssertionError('trained')):
            code, out, err = self.run_main(output, '--experiments', 'without_trec')
        self.assertEqual(code, 1, err + out)
        stored = json.loads((output / 'without_trec' / 'experiment.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['status'], 'failed')
        self.assertIn('Code files changed', stored['error'])
        self.assertFalse((output / 'without_trec' / 'lock').exists())
        self.assertFalse((output / 'without_trec' / 'test_scores.npz').exists())
        self.assertFalse((output / 'lock').exists())

    def test_comparison_uses_each_sides_own_reference_and_family(self):
        by_group = pd.read_csv(self.output / 'comparison_by_group.csv')
        self.assertEqual(set(by_group.Experiment), set(self.FIRST))
        family = json.loads((self.output / 'reference' / 'experiment.json').read_text(encoding='utf-8'))[
            'selected_model']
        self.assertTrue((by_group.EPhishGen_fixed_family == family).all())
        self.assertTrue((by_group.IAP_fixed_family == 'MLP').all())
        rows = by_group[by_group.Experiment == 'without_nazario'].set_index('Group')
        self.assertTrue(rows.loc['nazario', 'held_out'])
        self.assertFalse(rows.loc['enron', 'held_out'])
        ours = pd.read_csv(self.output / 'without_nazario' / 'test_by_group.csv')
        ours_ref = pd.read_csv(self.output / 'reference' / 'test_by_group.csv')
        theirs = pd.read_csv(self.iap_dir / 'without_nazario' / 'test_by_group.csv')
        theirs_ref = pd.read_csv(self.iap_dir / 'reference' / 'test_by_group.csv')

        def rate(frame, model, group):
            return frame[(frame.Model == model) & (frame.Group == group)].Rate.iloc[0]
        for group in ('nazario', 'enron'):
            ours_delta = rate(ours, family, group) - rate(ours_ref, family, group)
            theirs_delta = rate(theirs, 'MLP', group) - rate(theirs_ref, 'MLP', group)
            self.assertAlmostEqual(rows.loc[group, 'EPhishGen_delta'], ours_delta)
            self.assertAlmostEqual(rows.loc[group, 'IAP_delta'], theirs_delta)
            self.assertAlmostEqual(rows.loc[group, 'Drop_gap'], ours_delta - theirs_delta)
        overall = pd.read_csv(self.output / 'comparison_overall.csv')
        self.assertEqual(set(overall.Scope), {'all', 'without_epvme'})
        self.assertEqual(set(overall.Metric), set(da.COMPARED))
        self.assertEqual(overall[overall.Experiment == 'without_nazario'].held_out_groups.iloc[0], 'nazario')
        points = pd.read_csv(self.output / 'comparison_operating_points.csv')
        self.assertTrue((points.View == ablation.DIAGNOSTIC_VIEW).all())
        # Chỉ góc nhìn chính: nhóm dương ở FPR cố định, nhóm hợp lệ ở recall cố định.
        self.assertEqual(set(points[points.Class == 1]['Operating-point']), {'fixed_FPR'})
        self.assertEqual(set(points[points.Class == 0]['Operating-point']), {'fixed_recall'})

    def test_resume_skips_complete_experiments_and_summarize_cli(self):
        with mock.patch.object(ablation, 'fit_and_score', side_effect=AssertionError('retrained')), \
                mock.patch.object(iap, 'reread_split', side_effect=AssertionError('re-read again')):
            code, out, err = self.run_main(self.output, '--experiments', *self.FIRST)
        self.assertEqual(code, 0, err + out)
        self.assertIn('3 of 3 selected experiments already complete', out)
        code, out, err = self.run_main(self.output, '--summarize')
        self.assertEqual(code, 0, err + out)
        self.assertIn('Comparison written', out)

    def test_failed_experiment_is_recorded_and_the_queue_continues(self):
        output = self.tmp / 'out_failure'
        real = ablation.fit_and_score
        calls = []

        def flaky(frames, labels, seed):
            calls.append(len(labels['train']))
            if len(calls) == 1:
                raise ValueError('boom')
            return real(frames, labels, seed)
        with mock.patch.object(ablation, 'fit_and_score', side_effect=flaky):
            code, out, err = self.run_main(output, '--experiments', 'without_ling', 'reference')
        self.assertEqual(code, 1, err + out)
        failed = json.loads((output / 'without_ling' / 'experiment.json').read_text(encoding='utf-8'))
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('boom', failed['traceback'])
        self.assertEqual(json.loads((output / 'reference' / 'experiment.json').read_text(encoding='utf-8'))['status'],
                         'complete')
        self.assertEqual(self.manifest(output)['status'], 'incomplete')
        self.assertFalse((output / 'without_ling' / 'lock').exists())
        # Chạy lại: thí nghiệm lỗi chạy lại từ đầu, thí nghiệm xong được bỏ qua.
        code, out, err = self.run_main(output, '--experiments', 'without_ling', 'reference')
        self.assertEqual(code, 0, err + out)
        self.assertIn('reference: complete, skipped', out)
        self.assertEqual(json.loads((output / 'without_ling' / 'experiment.json').read_text(
            encoding='utf-8'))['status'], 'complete')
        # Khoá cũ (tiến trình bị giết) bị từ chối với thông báo rõ.
        (output / 'lock').write_text('pid=1\n', encoding='utf-8')
        code, out, err = self.run_main(output, '--experiments', 'reference')
        self.assertEqual(code, 2)
        self.assertIn('lock', err)
        (output / 'lock').unlink()
        (output / 'reference' / 'lock').write_text('pid=1\n', encoding='utf-8')
        code, out, err = self.run_main(output, '--experiments', 'reference')
        self.assertEqual(code, 2)
        self.assertIn('stale experiment lock', err)
        self.assertFalse((output / 'lock').exists())

    def test_definition_drift_trains_nothing(self):
        drifted = self.tmp / 'iap_drift'
        shutil.copytree(self.iap_dir, drifted)
        edit_json(drifted / 'without_epvme' / 'experiment.json', lambda v: v.update(export_digest='f' * 64))
        output = self.tmp / 'out_drift'
        code, out, err = self.run_main(output, '--experiments', 'reference', iap_dir=drifted)
        self.assertEqual(code, 2)
        self.assertIn('without_epvme', err)
        self.assertFalse(output.exists())

    def test_other_configuration_refused(self):
        with mock.patch.object(ablation, 'DEFINITION_VERSION', ablation.DEFINITION_VERSION + 1):
            code, out, err = self.run_main(self.output, '--experiments', 'reference')
        self.assertEqual(code, 2)
        self.assertIn('different configuration', err)


if __name__ == '__main__':
    unittest.main()
