"""Test offline cho deployment_cost.py (chi phí triển khai): lấy mẫu tất định, thống kê độ trễ, các phép kiểm có chặn
(mỗi lệch -> exit 2, không ghi bảng kết quả), từ chối thư mục output, giao thức tiến trình con với bộ phát hiện giả
(stub, cả đường stdout -> stdin và tiến trình hỏng), và bảng thời gian train với dòng "not recorded". Không cần dữ liệu
thật, mạng hay GPU."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import deployment_cost as dc  # noqa: E402

IDS = [f'r{i}' for i in range(6)]


def quiet(function, *args, **kwargs):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = function(*args, **kwargs)
    return result, out.getvalue() + err.getvalue()


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='cost_'))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class SampleTest(unittest.TestCase):
    def test_sample_is_deterministic_sorted_and_unique(self):
        first, second = dc.draw_sample(78398, 1000, 0), dc.draw_sample(78398, 1000, 0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 1000)
        self.assertEqual(len(np.unique(first)), 1000)
        self.assertTrue((np.diff(first) > 0).all())
        self.assertTrue(first.min() >= 0 and first.max() < 78398)
        expected = np.sort(np.random.default_rng(0).choice(78398, size=1000, replace=False))
        np.testing.assert_array_equal(first, expected)

    def test_other_seed_gives_another_sample(self):
        self.assertFalse(np.array_equal(dc.draw_sample(5000, 100, 0), dc.draw_sample(5000, 100, 1)))

    def test_invalid_size_raises(self):
        for size in (0, 11):
            with self.assertRaises(ValueError):
                dc.draw_sample(10, size, 0)


class StatsTest(unittest.TestCase):
    def test_summary_in_milliseconds(self):
        seconds = np.arange(1, 101) / 1000.0  # 1..100 ms
        stats = dc.summarize_ms(seconds.reshape(4, 25))
        self.assertAlmostEqual(stats['Median_ms'], 50.5)
        self.assertAlmostEqual(stats['P95_ms'], 95.05)  # nội suy tuyến tính
        self.assertAlmostEqual(stats['Mean_ms'], 50.5)
        self.assertAlmostEqual(stats['Max_ms'], 100.0)

    def test_empty_summary(self):
        self.assertEqual(dc.summarize_ms([]), {'Median_ms': None, 'P95_ms': None, 'Mean_ms': None, 'Max_ms': None})

    def test_measure_times_each_stage(self):
        ticks = iter(range(10000))
        raws = [b'abc', b'abcdefgh', b'x']
        detector = dc.StubDetector({})
        detector.load()
        memory = {}
        (arrays, kept), _ = quiet(dc.measure, detector, raws, 2, 3, memory, clock=lambda: next(ticks))
        self.assertEqual(arrays['latency'].shape, (3, 3, 4))
        np.testing.assert_array_equal(arrays['latency'][:, :, :3], 1.0)  # mỗi bước đúng một nhịp đồng hồ
        np.testing.assert_array_equal(arrays['latency'][:, :, 3], 3.0)
        np.testing.assert_array_equal(arrays['batch_seconds'], [[1, 1, 1, 3]] * 3)
        expected = (np.array([3, 8, 1]) % 7) / 7
        np.testing.assert_allclose(arrays['scores'], [expected] * 3)
        np.testing.assert_allclose(arrays['batch_scores'], [expected] * 3)
        self.assertEqual([float(k[0]) for k in kept], [3.0, 8.0, 1.0])
        self.assertIn('after_latency', memory)
        self.assertGreater(memory['after_throughput']['peak_working_set'], 0)


class MessageFieldsTest(unittest.TestCase):
    """message_fields phải cho đúng (subject, body) của ephishgen_iap.extract_fields (chỉ bỏ khoá dedup)."""

    def test_same_fields_as_extract_fields(self):
        import ephishgen_iap as iap
        multipart = MIMEMultipart('alternative')
        multipart['Subject'] = 'Xác minh tài khoản'
        multipart['From'] = 'Bank <bank@example.com>'
        multipart.attach(MIMEText('Plain body\nline two', 'plain', 'utf-8'))
        multipart.attach(MIMEText('<html><body><p>Click <a href="http://x.test">here</a></p></body></html>',
                                  'html', 'utf-8'))
        plain = MIMEText('Only text', 'plain', 'utf-8')
        html_only = MIMEText('<html><head><style>p {color: red}</style></head><body><p>Verify <b>now</b></p>'
                             '<script>x()</script></body></html>', 'html', 'utf-8')
        html_only['Subject'] = 'HTML only'
        latin = MIMEText('Café crème à régler', 'plain', 'iso-8859-1')
        latin['Subject'] = 'Facture réglée'
        cp1251 = (b'Subject: =?windows-1251?b?z/Do4uXy?=\nMIME-Version: 1.0\n'
                  b'Content-Type: text/plain; charset=windows-1251\nContent-Transfer-Encoding: 8bit\n\n'
                  + 'Привет мир'.encode('cp1251') + b'\n')
        self.assertIn('Verify', dc.message_fields(html_only.as_bytes())[1])
        self.assertIn('Привет', dc.message_fields(cp1251)[1])
        raws = [html_only.as_bytes(), latin.as_bytes(), cp1251,
                multipart.as_bytes(), plain.as_bytes(), b'Subject: hi\n\nbody text\n',
                'Subject: str input\n\nbody é\n']
        for raw in raws:
            self.assertEqual(dc.message_fields(raw), iap.extract_fields(raw)[:2])


class VerificationTest(TempDirTest):
    def iap_inputs(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(6, 10)).astype(np.float32)
        stored_scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
        scores = np.tile(stored_scores, (3, 1))
        return X, X.copy(), scores, scores.copy(), stored_scores

    def passed(self, rows):
        return dc.gated_failures(pd.DataFrame(rows)) == 0

    def test_iap_passes_and_doc2vec_difference_is_not_gated(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        X_ours[:, :4] += 0.5  # 4 cột Doc2Vec khác: chỉ ghi lại
        rows = dc.verify_iap('MLP', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4)
        self.assertTrue(self.passed(rows))
        doc2vec = next(r for r in rows if r['Check'] == 'doc2vec_columns_max_abs_diff')
        self.assertAlmostEqual(doc2vec['Value'], 0.5, places=5)
        self.assertFalse(doc2vec['Gated'])

    def test_iap_engineered_difference_is_gated(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        X_ours[2, 7] += 2e-5
        rows = dc.verify_iap('MLP', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4)
        self.assertFalse(self.passed(rows))
        row = next(r for r in rows if r['Check'] == 'engineered_columns_max_abs_diff')
        self.assertEqual((row['Mismatches'], row['First_mismatch_RecordIds']), (1, 'r2'))

    def test_iap_label_flip_in_any_repeat_is_gated(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        scores[2, 4] = 0.6  # 0.3 -> 0.6 ở lần lặp thứ ba
        rows = dc.verify_iap('XGBoost', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4)
        self.assertFalse(self.passed(rows))
        row = next(r for r in rows if r['Check'] == 'labels_equal_stored_vector_labels')
        self.assertEqual(row['First_mismatch_RecordIds'], 'r4')

    def test_iap_batch_path_flip_is_recorded_only(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        batch[:, 0] = 0.95
        rows = dc.verify_iap('MLP', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4)
        self.assertTrue(self.passed(rows))
        row = next(r for r in rows if r['Path'] == 'batch' and r['Check'] == 'label_flips_vs_reference')
        self.assertEqual(row['Mismatches'], 1)

    def test_ephishgen_tolerance_and_labels(self):
        reference = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
        scores = np.tile(reference, (3, 1))
        self.assertTrue(self.passed(dc.verify_ephishgen(scores, scores.copy(), reference, 0.5, IDS)))
        near = scores.copy()
        near[1, 0] += 9e-7
        self.assertTrue(self.passed(dc.verify_ephishgen(near, scores, reference, 0.5, IDS)))
        far = scores.copy()
        far[0, 0] += 2e-6
        self.assertFalse(self.passed(dc.verify_ephishgen(far, scores, reference, 0.5, IDS)))
        flipped = scores.copy()
        flipped[0, 4] = 0.5000001  # |Δ| > atol và nhãn đổi
        rows = dc.verify_ephishgen(flipped, scores, reference, 0.5, IDS)
        self.assertEqual(next(r for r in rows if r['Check'] == 'labels_equal_1b')['Mismatches'], 1)

    def distilbert_inputs(self):
        tokens = [np.array([101, 7, 8, 102]), np.array([101, 102]), np.array([101, 5, 102])]
        reference = np.array([-10.0, 3.0, -2.0])
        margins = np.tile(reference, (3, 1))
        return tokens, [t.copy() for t in tokens], margins, margins.copy(), reference

    def test_distilbert_token_difference_is_recorded_only_on_every_device(self):
        """Quyết định 2026-12-03: token khác 4a (html.parser 3.11.2 vs 3.11.16) chỉ ghi lại, không chặn."""
        for device in ('cuda', 'cpu'):
            tokens, reference_tokens, margins, batch, reference = self.distilbert_inputs()
            self.assertTrue(self.passed(dc.verify_distilbert(device, True, tokens, reference_tokens, margins, batch,
                                                             reference, 0.5, IDS[:3])))
            tokens[1] = np.array([101, 9, 102])
            rows = dc.verify_distilbert(device, True, tokens, reference_tokens, margins, batch, reference, 0.5,
                                        IDS[:3])
            self.assertTrue(self.passed(rows), device)
            row = next(r for r in rows if r['Check'] == 'tokens_equal_4a')
            self.assertEqual((row['Mismatches'], row['First_mismatch_RecordIds'], row['Gated'], row['Passed']),
                             (1, 'r1', False, False))
            self.assertIn('html.parser', row['Note'])
            folder = self.tmp / device
            folder.mkdir()
            self.assertEqual(dc.finish(folder, pd.DataFrame(rows), self.tables), 0)  # bảng kết quả vẫn được ghi

    def test_distilbert_label_flip_gated_on_cuda_only(self):
        tokens, reference_tokens, margins, batch, reference = self.distilbert_inputs()
        margins[0, 2] = 1.0  # p 0.12 -> 0.73
        cuda = dc.verify_distilbert('cuda', True, tokens, reference_tokens, margins, batch, reference, 0.5, IDS[:3])
        cpu = dc.verify_distilbert('cpu', True, tokens, reference_tokens, margins, batch, reference, 0.5, IDS[:3])
        self.assertFalse(self.passed(cuda))
        self.assertTrue(self.passed(cpu))
        self.assertEqual(next(r for r in cpu if r['Check'] == 'labels_equal_4a')['Mismatches'], 1)

    def test_unavailable_device_is_not_gated(self):
        rows = dc.verify_distilbert('cuda', False, [], [np.array([1])], None, None, np.array([0.0]), 0.5, None)
        self.assertEqual(len(rows), 1)
        self.assertTrue(self.passed(rows))
        self.assertEqual(rows[0]['Check'], 'not_run')

    def tables(self):
        return {name: pd.DataFrame({'a': [1]}) for name in dc.RESULT_TABLES}

    def test_finish_refuses_and_writes_only_verification(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        X_ours[0, 9] += 1.0
        verification = pd.DataFrame(dc.verify_iap('MLP', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4))
        called = []
        code = dc.finish(self.tmp, verification, lambda: called.append(1) or self.tables())
        self.assertEqual(code, 2)
        self.assertEqual(called, [])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), [dc.VERIFICATION])

    def test_finish_writes_every_table_when_checks_pass(self):
        X_ours, X_stored, scores, batch, stored = self.iap_inputs()
        verification = pd.DataFrame(dc.verify_iap('MLP', X_ours, X_stored, scores, batch, stored, 0.5, IDS, 4))
        self.assertEqual(dc.finish(self.tmp, verification, self.tables), 0)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), sorted([dc.VERIFICATION, *dc.RESULT_TABLES]))


class OutputRefusalTest(TempDirTest):
    def main(self, *argv):
        with mock.patch.dict(os.environ, {'PYTHONHASHSEED': '0'}):
            return quiet(dc.main, ['--iap-python', sys.executable, '--torch-python', sys.executable, *argv])

    def test_non_empty_output_is_refused_and_untouched(self):
        output = self.tmp / 'out'
        output.mkdir()
        (output / 'keep.txt').write_text('x')
        code, log = self.main('--output', str(output), '--export', str(self.tmp / 'missing_export'))
        self.assertEqual(code, 2)
        self.assertIn('not an empty folder', log)
        self.assertEqual([p.name for p in output.iterdir()], ['keep.txt'])

    def test_output_inside_an_input_is_refused(self):
        export = self.tmp / 'export'
        export.mkdir()
        code, log = self.main('--output', str(export / 'cost'), '--export', str(export))
        self.assertEqual(code, 2)
        self.assertIn('overlap', log)
        self.assertFalse((export / 'cost').exists())

    def test_bad_input_writes_nothing(self):
        output = self.tmp / 'new'
        code, log = self.main('--output', str(output), '--export', str(self.tmp / 'missing_export'))
        self.assertEqual(code, 2)
        self.assertIn('Refused', log)
        self.assertFalse(output.exists())

    def test_missing_interpreter_is_refused(self):
        with mock.patch.dict(os.environ, {'PYTHONHASHSEED': '0'}):
            code, log = quiet(dc.main, ['--output', str(self.tmp / 'o'), '--iap-python', str(self.tmp / 'nope.exe')])
        self.assertEqual(code, 2)
        self.assertIn('does not exist', log)


class RereadFailureTest(TempDirTest):
    """Dòng I/O "Re-read fails": file thô không đọc được và khoá dedup khác -> chỉ reread_failures.csv, exit 2,
    không tiến trình con nào chạy."""

    def test_reread_failures_only_file_and_exit_2(self):
        import ephishgen_iap as iap
        meta = pd.DataFrame({'RecordId': ['missing', 'changed'], 'Source': ['enron', 'enron'],
                             'Location': ['a.eml:message:0', 'b.eml:message:0'], 'Class': [0, 1],
                             '_dedup_key': ['k0', 'k1']})

        def iter_split_raw(sample):
            yield 0, None, 'cannot read file (FileNotFoundError: a.eml)'
            yield 1, b'Subject: x\n\nbody', None

        output = self.tmp / 'out'
        args = dc.build_parser().parse_args(['--output', str(output), '--iap-python', sys.executable,
                                             '--torch-python', sys.executable, '--sample-size', '2',
                                             '--export', str(self.tmp / 'export')])
        with mock.patch.object(iap, 'load_metadata', return_value={'test': meta}), \
                mock.patch.object(dc, 'check_inputs', return_value={}), \
                mock.patch.object(iap, 'iter_split_raw', iter_split_raw), \
                mock.patch.object(iap, 'extract_fields', return_value=('x', 'body', 'other-key')), \
                mock.patch.object(dc, 'run_workers', side_effect=AssertionError('worker started')) as workers:
            code, log = quiet(dc.run, args)
        self.assertEqual(code, 2)
        self.assertIn('2 sampled row(s)', log)
        workers.assert_not_called()
        self.assertEqual([p.name for p in output.iterdir()], [dc.REREAD_FAILURES])
        failures = pd.read_csv(output / dc.REREAD_FAILURES)
        self.assertEqual(failures.RecordId.tolist(), ['missing', 'changed'])
        self.assertTrue(failures.reason.iat[0].startswith('cannot read file'))
        self.assertEqual(failures.reason.iat[1], 'dedup key mismatch')


class WorkerProtocolTest(TempDirTest):
    RAWS = [b'Subject: a\n\nbody', b'Subject: bb\n\nlonger body text', b'x' * 13, b'Subject: c\n\n']

    def setUp(self):
        super().setUp()
        self.work, self.logs = self.tmp / '_work', self.tmp / 'logs'
        self.work.mkdir()
        self.logs.mkdir()
        dc.write_emails(self.work / 'emails.zip', self.RAWS)
        dc.save_json(self.tmp / dc.CONFIG, {'config': {}, 'status': 'running'})

    def spec(self, name, device='cpu', **job):
        spec = {'name': name, 'kind': job.pop('kind', 'stub'), 'detector': 'Stub', 'model': name, 'device': device,
                'python': 'stub'}
        if 'stdin_from' in job:
            spec['stdin_from'] = job.pop('stdin_from')
        payload = {'name': name, 'kind': spec['kind'], 'detector': 'Stub', 'model': name, 'device': device,
                   'emails': str(self.work / 'emails.zip'), 'warmup': 2, 'repeats': 2,
                   'result_json': str(self.work / f'{name}.json'), 'result_npz': str(self.work / f'{name}.npz'),
                   **job}
        return spec, payload

    def run_specs(self, *pairs):
        specs = [spec for spec, _ in pairs]
        jobs = {spec['name']: job for spec, job in pairs}
        return quiet(dc.run_measurements, self.tmp, specs, jobs, {'stub': Path(sys.executable)}, self.work,
                     self.logs, 0.0)

    def test_stub_worker_round_trip_and_tables(self):
        pairs = [self.spec('producer', kind='stub_producer', payload='model-bytes'),
                 self.spec('measured', stdin_from='producer', read_stdin=True),
                 self.spec('gpu', device='cuda', unavailable=True)]
        results, _ = self.run_specs(*pairs)
        self.assertIsNotNone(results)
        record, arrays = results['measured']['record'], results['measured']['arrays']
        self.assertTrue(record['available'])
        self.assertEqual(record['info']['received'], 'model-bytes')  # stdout của producer -> stdin
        self.assertEqual(record['sample_emails'], 4)
        self.assertEqual(arrays['latency'].shape, (2, 4, 4))
        expected = (np.array([len(r) for r in self.RAWS]) % 7) / 7
        np.testing.assert_allclose(arrays['scores'], [expected, expected])
        self.assertGreater(record['memory']['end']['peak_working_set'], 0)
        self.assertGreaterEqual(record['memory']['end']['peak_working_set'],
                                record['memory']['after_load']['working_set'])
        self.assertEqual(record['environment']['python_hash_seed'], '0')
        self.assertFalse(results['gpu']['record']['available'])
        self.assertIsNone(results['gpu']['arrays'])
        specs = [spec for spec, _ in pairs]
        latency = dc.latency_table(specs, results)
        self.assertEqual(sorted(set(latency.Model)), ['gpu', 'measured'])  # producer is not measured
        self.assertEqual(len(latency), 8)
        self.assertFalse(latency[latency.Model == 'gpu'].Available.any())
        self.assertTrue(latency[latency.Model == 'gpu'].Median_ms.isna().all())
        self.assertTrue((latency[latency.Model == 'measured'].Measurements == 8).all())
        throughput = dc.throughput_table(specs, results)
        self.assertTrue((throughput[throughput.Model == 'measured'].Emails == 4).all())
        memory = dc.memory_table(specs, results)
        self.assertEqual(len(memory), 3)
        self.assertEqual(dc.overall_status(specs, results), 'complete_without_cuda')
        self.assertEqual(dc.overall_status(specs[:2], results), 'complete')
        self.assertTrue((self.logs / 'measured.log').exists())

    def test_crashing_worker_saves_stderr_and_marks_failed(self):
        results, log = self.run_specs(self.spec('ok'), self.spec('broken', fail=True), self.spec('never'))
        self.assertIsNone(results)
        state = dc.load_json(self.tmp / dc.CONFIG)
        self.assertEqual(state['status'], 'failed')
        self.assertEqual(state['failed_worker'], 'broken')
        self.assertEqual(state['log'], 'logs/broken.log')
        self.assertIn('stub failure requested', (self.logs / 'broken.log').read_text(encoding='utf-8'))
        self.assertFalse((self.work / 'never.json').exists())  # dừng ngay ở tiến trình hỏng

    def test_worker_requires_hash_seed_zero(self):
        spec, job = self.spec('seedless')
        dc.save_json(self.work / 'job.json', job)
        with mock.patch.dict(os.environ, {'PYTHONHASHSEED': '1'}):
            code, _ = quiet(dc.worker_main, 'seedless', self.work / 'job.json')
        self.assertEqual(code, 3)


class TrainingTableTest(TempDirTest):
    def folders(self):
        folders = {key: self.tmp / key for key in dc.RECORD_FOLDERS}
        for folder in folders.values():
            folder.mkdir()
        return folders

    def test_missing_records_are_not_recorded(self):
        table = dc.training_table(self.folders())
        self.assertEqual(len(table), len(dc.TRAINING_RECORDS) + 1 + 4)
        self.assertTrue((table.Status == 'not recorded').all())
        self.assertTrue(table.Seconds.isna().all())
        self.assertTrue(table.Source.str.len().gt(0).all())

    def test_present_records_are_read_with_their_source(self):
        folders = self.folders()
        (folders['block_ablation'] / 'cells' / 'combined' / 'mlp').mkdir(parents=True)
        dc.save_json(folders['block_ablation'] / 'run_config.json', {'status': 'complete',
                                                                    'reproduces_reference': True,
                                                                    'vectorize': {'seconds': 5895.0}})
        (folders['iap_run'] / 'dumped_models' / 'classification').mkdir(parents=True)
        dc.save_json(folders['iap_run'] / 'dumped_models' / 'classification' / 'run_manifest.json',
                     {'status': 'complete'})
        dc.save_json(folders['block_ablation'] / 'cells' / 'combined' / 'mlp' / 'cell.json', {'seconds': 186.6})
        dc.save_json(folders['distilbert_run'] / 'run_config.json',
                     {'status': 'complete', 'config': {'device': {'name': 'GPU X'}},
                      'epochs': [{'train_seconds': 4311.5}],
                      'tokens': {'train': {'seconds': 332.5}}})
        dc.save_json(folders['export'] / 'features_manifest.json', {'seconds': 1.0})  # ghi nhận: export không có khoá
        refit = {'seconds': {'load_fields': 10.0, 'build_features': 600.0, 'transformer_fit_transform': 90.0,
                             'fit': 250.0}}
        doc2vec = {'seconds': 2649.7, 'platform': 'Windows-10', 'epochs': 40, 'workers': 1, 'corpus_count': 243965}
        table = dc.training_table(folders, doc2vec, refit)
        row = table[table.Stage.str.startswith('Doc2Vec training + vectorizing')].iloc[0]
        self.assertEqual((row.Seconds, row.Status), (5895.0, 'recorded'))
        self.assertIn('run_config.json [vectorize/seconds]', row.Source)
        mlp = table[table.Detector == 'IAP MLP'].iloc[0]
        self.assertEqual(mlp.Seconds, 186.6)
        xgb = table[table.Detector == 'IAP XGBoost'].iloc[0]
        self.assertEqual(xgb.Status, 'not recorded')
        epochs = table[table.Stage == 'fine-tune epoch 1'].iloc[0]
        self.assertEqual((epochs.Seconds, epochs.Hardware), (4311.5, 'GPU X'))
        self.assertEqual(table[table.Stage == 'fine-tune epoch 2'].iloc[0].Status, 'not recorded')
        export = table[table.Stage.str.startswith('raw email')].iloc[0]
        self.assertEqual(export.Status, 'not recorded')
        gensim = table[table.Stage.str.startswith('Doc2Vec training of the frozen run')].iloc[0]
        self.assertEqual((gensim.Seconds, gensim.Status), (2649.7, 'recorded'))
        measured = table[table.Status == 'measured in this run']
        self.assertEqual(sorted(measured.Seconds), [10.0, 90.0, 250.0, 600.0])
        notes = table[table.Note.fillna('') != '']  # chỉ ghi chú đọc từ nguồn (thuộc tính model Doc2Vec)
        self.assertEqual(notes.Stage.tolist(), ['Doc2Vec training of the frozen run (gensim train call)'])

    def test_incomplete_sources_are_not_used(self):
        folders = self.folders()
        dc.save_json(folders['block_ablation'] / 'run_config.json',
                     {'status': 'complete', 'reproduces_reference': False, 'vectorize': {'seconds': 5895.0}})
        dc.save_json(folders['e3_reference'] / 'experiment.json',
                     {'status': 'failed', 'seconds': {'vectorize': 1.0, 'total': 2.0}})
        dc.save_json(folders['distilbert_run'] / 'run_config.json',
                     {'status': 'running', 'epochs': [{'train_seconds': 4311.5}]})
        doc2vec = {'seconds': 2649.7, 'platform': 'x', 'epochs': 40, 'workers': 1, 'corpus_count': 3}
        table = dc.training_table(folders, doc2vec)  # iap_run sans run_manifest.json
        for stage in ('Doc2Vec training + vectorizing train/validation/test (block-ablation re-run)',
                      'E3 reference: Doc2Vec training + vectorizing', 'fine-tune epoch 1',
                      'Doc2Vec training of the frozen run (gensim train call)'):
            row = table[table.Stage == stage].iloc[0]
            self.assertEqual(row.Status, dc.NOT_COMPLETE, stage)
            self.assertTrue(pd.isna(row.Seconds), stage)

    def test_lookup_handles_lists_and_missing_keys(self):
        data = {'epochs': [{'x': 1.5}], 'flag': True}
        self.assertEqual(dc.lookup(data, ('epochs', 0, 'x')), 1.5)
        self.assertIsNone(dc.lookup(data, ('epochs', 1, 'x')))
        self.assertIsNone(dc.lookup(data, ('missing',)))


TEST_IDS = ['a', 'b']
TEST_META = pd.DataFrame({'RecordId': TEST_IDS, 'Source': ['enron', 'nazario'],
                          'Location': ['a.eml:message:0', 'b.eml:message:0'], 'Class': [0, 1],
                          '_dedup_key': ['ka', 'kb']})


def stub_iter_split_raw(sample):
    for index, key in enumerate(sample['_dedup_key']):
        yield index, key.encode(), None


def run_args(tmp, output, *extra):
    return dc.build_parser().parse_args(['--output', str(output), '--iap-python', sys.executable,
                                         '--torch-python', sys.executable, '--sample-size', '2',
                                         '--export', str(tmp / 'export'), '--iap-run', str(tmp / 'iap'),
                                         '--tfidf-run', str(tmp / 'tfidf'), '--distilbert-run', str(tmp / 'distil'),
                                         '--weights', str(tmp / 'weights'), '--block-ablation', str(tmp / 'ba'),
                                         '--e3-reference', str(tmp / 'e3'), *extra])


class RunVerificationTest(TempDirTest):
    """run() nối đúng load_references -> build_verification -> finish: mọi tiến trình đo đóng góp dòng kiểm, một lệch
    có chặn cho exit 2, status verification_failed và không có bảng kết quả."""

    INPUTS = {'iap_run': {'thresholds': {'MLP': 0.5, 'XGBoost': 0.5}, 'doc2vec_dim': 100},
              'tfidf_run': {'threshold': 0.5}, 'distilbert_run': {'threshold': 0.5}}

    def references(self):
        rng = np.random.default_rng(3)
        return {'iap_X': rng.normal(size=(2, 234)).astype(np.float32),
                'iap_scores': {'MLP': np.array([0.1, 0.9]), 'XGBoost': np.array([0.2, 0.8])},
                'ephishgen_scores': np.array([0.3, 0.7]),
                'distilbert_tokens': [np.array([101, 5, 102]), np.array([101, 102])],
                'distilbert_margins': np.array([-5.0, 5.0])}

    def results(self, references, ephishgen_shift=0.0):
        timing = {'latency': np.full((3, 2, 4), 0.001), 'batch_seconds': np.ones((3, 4))}
        tokens = references['distilbert_tokens']
        results = {}
        for spec in dc.WORKERS:
            record = {'available': True, 'load_seconds': 1.0, 'memory': {'end': {'peak_working_set': 2 ** 20}}}
            if spec['kind'] == 'ephishgen_refit':
                record.update({'seconds': {'fit': 1.0},
                               'pickled_bytes': {'transformer': 1, 'model': 2, 'transformer_and_model': 3}})
                results[spec['name']] = {'record': record, 'arrays': None}
                continue
            if spec['kind'] == 'iap':
                scores = references['iap_scores'][spec['model']]
                extra = {'X': references['iap_X']}
            elif spec['kind'] == 'ephishgen':
                scores = references['ephishgen_scores'] + ephishgen_shift
                extra = {}
            else:
                scores = references['distilbert_margins']
                extra = {'token_ids': np.concatenate(tokens),
                         'token_offsets': np.concatenate([[0], np.cumsum([len(t) for t in tokens])])}
            results[spec['name']] = {'record': record, 'arrays': {
                **timing, 'scores': np.tile(scores, (3, 1)), 'batch_scores': np.tile(scores, (3, 1)), **extra}}
        return results

    def run_once(self, ephishgen_shift=0.0):
        references = self.references()
        output = self.tmp / 'out'
        import ephishgen_iap as iap
        tables = {'artifacts': pd.DataFrame({'a': [1]}), 'training': pd.DataFrame({'b': [1]})}
        with mock.patch.object(iap, 'load_metadata', return_value={'test': TEST_META}), \
                mock.patch.object(iap, 'iter_split_raw', stub_iter_split_raw), \
                mock.patch.object(iap, 'extract_fields', side_effect=lambda raw: ('', '', raw.decode())), \
                mock.patch.object(dc, 'check_inputs', return_value=self.INPUTS), \
                mock.patch.object(dc, 'machine_info', return_value={}), \
                mock.patch.object(dc, 'worker_job', return_value={}), \
                mock.patch.object(dc, 'run_measurements',
                                  return_value=self.results(references, ephishgen_shift)) as measured, \
                mock.patch.object(dc, 'load_references', return_value=references) as loaded, \
                mock.patch.object(dc, 'doc2vec_breakdown', return_value=([], None)), \
                mock.patch.object(dc, 'artifacts_table', return_value=tables['artifacts']), \
                mock.patch.object(dc, 'training_table', return_value=tables['training']):
            code, log = quiet(dc.run, run_args(self.tmp, output))
        measured.assert_called_once()
        loaded.assert_called_once()
        return code, log, output

    def test_every_measured_worker_contributes_rows_and_tables_are_written(self):
        code, log, output = self.run_once()
        self.assertEqual(code, 0, log)
        state = dc.load_json(output / dc.CONFIG)
        self.assertEqual(state['status'], 'complete')
        verification = pd.read_csv(output / dc.VERIFICATION)
        measured = [(s['detector'], s['model'], s['device']) for s in dc.WORKERS if s['kind'] not in dc.PRODUCER_KINDS]
        for detector, model, device in measured:
            rows = verification[(verification.Detector == detector) & (verification.Model == model) &
                                (verification.Device == device)]
            self.assertGreater(len(rows), 0, (detector, model, device))
            # DistilBERT CPU chỉ có phép kiểm ghi lại theo spec; mọi tiến trình khác có ít nhất một phép kiểm có chặn.
            self.assertEqual(bool(rows.Gated.any()), (detector, device) != ('DistilBERT', 'cpu'))
        self.assertTrue(verification.Passed[verification.Gated].all())
        for name in dc.RESULT_TABLES:
            self.assertTrue((output / name).exists(), name)
        self.assertIn('latency_per_email.csv.gz', state['outputs_sha256'])
        per_email = pd.read_csv(output / 'latency_per_email.csv.gz')
        self.assertEqual(len(per_email), len(measured) * 3 * 2)
        self.assertEqual(sorted(set(per_email.RecordId)), TEST_IDS)
        self.assertFalse((output / dc.WORK).exists())

    def test_gated_mismatch_refuses_without_result_tables(self):
        code, log, output = self.run_once(ephishgen_shift=1e-3)
        self.assertEqual(code, 2)
        self.assertIn('gated verification', log)
        state = dc.load_json(output / dc.CONFIG)
        # chỉ phép kiểm |Δ điểm| E-PhishGen sai; nhãn không đổi (0.3/0.7 + 0.001)
        self.assertEqual((state['status'], state['gated_failures']), ('verification_failed', 1))
        for name in dc.RESULT_TABLES:
            self.assertFalse((output / name).exists(), name)
        self.assertEqual(sorted(p.name for p in output.iterdir()), sorted([dc.CONFIG, dc.LOGS, 'sample.csv',
                                                                           dc.VERIFICATION]))

    def test_unknown_worker_kind_raises(self):
        with self.assertRaises(ValueError):
            dc.build_verification([{'name': 'x', 'kind': 'mystery', 'detector': 'X', 'model': 'X', 'device': 'cpu'}],
                                  {'x': {'record': {'available': True}, 'arrays': {}}}, {}, {}, [])


class InputRefusalTest(TempDirTest):
    """check_inputs/check_distilbert_static: mỗi đầu vào sai -> exit 2, không tạo thư mục output."""

    def setUp(self):
        super().setUp()
        import download_distilbert as dl
        (self.tmp / 'iap').mkdir()
        TEST_META[['RecordId']].to_csv(self.tmp / 'iap' / 'test_metadata.csv', index=False)
        scores = self.tmp / 'tfidf' / 'scores'
        scores.mkdir(parents=True)
        np.savez(scores / 'MLP.npz', test_scores=np.array([0.1, 0.9]))
        digest = dc.file_sha256(scores / 'MLP.npz')
        dc.save_json(scores / 'MLP.json', {'sha256': digest})
        dc.save_json(self.tmp / 'tfidf' / 'manifest.json', {'models': {'MLP': {'sha256': digest}}})
        distil = self.tmp / 'distil'
        for folder in ('selected_model', 'tokens', 'scores'):
            (distil / folder).mkdir(parents=True)
        (distil / 'selected_model' / 'model.safetensors').write_bytes(b'weights')
        (distil / 'selected_model' / 'config.json').write_text('{}')
        np.savez(distil / 'tokens' / 'test.npz', ids=np.array([101, 102, 101, 102]), offsets=np.array([0, 2, 4]))
        np.savez(distil / 'scores' / 'test.npz', margin=np.array([-1.0, 1.0]))
        checkpoint = dc.file_sha256(distil / 'selected_model' / 'model.safetensors')
        self.state = {
            'status': 'complete', 'test_used_for_selection': False, 'selected_epoch': 2,
            'selected_model': {'model.safetensors': checkpoint,
                               'config.json': dc.file_sha256(distil / 'selected_model' / 'config.json')},
            'test_scores': {'checkpoint_sha256': checkpoint, 'epoch': 2,
                            'sha256': dc.file_sha256(distil / 'scores' / 'test.npz')},
            'tokens': {'test': {'sha256': dc.file_sha256(distil / 'tokens' / 'test.npz'),
                                'record_ids_sha256': dc.text_sha256(TEST_IDS)}},
            'threshold': {'threshold': 0.0002},
            'config': {'kind': 'distilbert_baseline', 'weights': {'path': 'w', **dl.pins_record()},
                       'hyperparameters': {'max_length': 512, 'char_window': 16384, 'eval_batch_size': 64,
                                           'fp16_autocast': True}}}
        self.write_state(self.state)

    def write_state(self, state):
        dc.save_json(self.tmp / 'distil' / 'run_config.json', state)

    def patches(self):
        import download_distilbert as dl
        import ephishgen_iap as iap
        import external_test as et
        manifest = {'models': {'MLP': {'threshold': 0.5}, 'XGBoost': {'threshold': 0.5}}, 'artifacts': {},
                    'selected_model': 'MLP', 'settings': {'doc2vec_dim': 100, 'inference_epochs': 30}}
        return [mock.patch.object(iap, 'load_metadata', return_value={'test': TEST_META}),
                mock.patch.object(iap, 'check_export', return_value={'test_metadata.csv': 'h'}),
                mock.patch.object(et, 'check_iap_static', return_value=manifest),
                mock.patch.object(et, 'iap_pins', return_value={}),
                mock.patch.object(et, 'check_tfidf_static', return_value={'fields_sha256': {},
                                                                          'thresholds': {'MLP': 0.5}}),
                mock.patch.object(et, 'tfidf_pins', return_value={}),
                mock.patch.object(dl, 'verify_folder', return_value={})]

    def refused(self):
        output = self.tmp / 'out'
        patches = self.patches()
        for patch in patches:
            patch.start()
        try:
            code, log = quiet(dc.run, run_args(self.tmp, output))
        finally:
            for patch in reversed(patches):
                patch.stop()
        self.assertEqual(code, 2, log)
        self.assertIn('Refused', log)
        self.assertFalse(output.exists())
        return log

    def test_valid_fixture_passes_check_inputs(self):
        patches = self.patches()
        for patch in patches:
            patch.start()
        try:
            inputs = dc.check_inputs(run_args(self.tmp, self.tmp / 'out'), {'test': TEST_META})
        finally:
            for patch in reversed(patches):
                patch.stop()
        self.assertEqual(inputs['distilbert_run']['threshold'], 0.0002)

    def test_run_config_refusals(self):
        cases = {
            'status': lambda s: s.update(status='running'),
            'selection': lambda s: s.update(test_used_for_selection=True),
            'threshold': lambda s: s.update(threshold={'threshold': 1.5}),
            'hyper-parameter': lambda s: s['config']['hyperparameters'].pop('char_window'),
            'weight pins': lambda s: s['config']['weights'].update(revision='other'),
            'test RecordIds': lambda s: s['tokens']['test'].update(record_ids_sha256='x'),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                state = json.loads(json.dumps(self.state))
                mutate(state)
                self.write_state(state)
                self.refused()
        self.write_state(self.state)

    def test_file_hash_refusals(self):
        distil = self.tmp / 'distil'
        for relative in ('selected_model/model.safetensors', 'selected_model/config.json', 'tokens/test.npz',
                         'scores/test.npz'):
            with self.subTest(relative):
                path = distil / relative
                original = path.read_bytes()
                path.write_bytes(original + b'x')
                try:
                    self.assertIn('does not match', self.refused())
                finally:
                    path.write_bytes(original)

    def test_iap_test_order_refusal(self):
        TEST_META[['RecordId']].iloc[::-1].to_csv(self.tmp / 'iap' / 'test_metadata.csv', index=False)
        self.assertIn('test_metadata.csv RecordIds differ', self.refused())


class ArtifactsTest(TempDirTest):
    """doc2vec_breakdown trên một Doc2Vec DBOW gensim tí hon và artifacts_table trên một run tổng hợp."""

    def test_breakdown_and_totals(self):
        import pickle
        from gensim.models.doc2vec import Doc2Vec, TaggedDocument
        words = 'verify account bank meeting report lunch password urgent'.split()
        docs = [TaggedDocument(words[i:i + 4], [i]) for i in range(5)]
        model = Doc2Vec(docs, dm=0, vector_size=8, min_count=1, epochs=2, negative=5, hs=0, workers=1, seed=1)
        model_dir = self.tmp / 'iap' / 'dumped_models' / 'classification'
        model_dir.mkdir(parents=True)
        with open(model_dir / 'model_dbow.pkl', 'wb') as handle:
            pickle.dump(model, handle)
        for name, size in (('feature_scaler.pkl', 11), ('MLP.pkl', 22), ('XGBoost.pkl', 33)):
            (model_dir / name).write_bytes(b'x' * size)
        rows, trained = dc.doc2vec_breakdown(model_dir / 'model_dbow.pkl')
        used = {r['Component'].split(': ', 1)[1]: r['Used_at_inference'] for r in rows}
        self.assertFalse(used['dv.vectors'])
        self.assertFalse(used['wv.vectors'])
        self.assertTrue(used['syn1neg'])
        self.assertTrue(used['cum_table'])
        self.assertTrue(used['wv.expandos[sample_int]'])
        self.assertEqual(used['other (vocabulary dicts, settings, pickle overhead)'], 'unknown')
        total = next(r for r in rows if r['Component'].endswith('(sum)'))
        self.assertEqual(total['Bytes'], sum(r['Bytes'] for r in rows if r['Used_at_inference'] is True
                                             and not r['Component'].endswith('(sum)')))
        self.assertIn('arithmetic share', total['Note'])
        self.assertIsNotNone(trained)
        self.assertGreaterEqual(trained['seconds'], 0)
        distil, weights = self.tmp / 'distil', self.tmp / 'weights'
        (distil / 'selected_model').mkdir(parents=True)
        weights.mkdir()
        (distil / 'selected_model' / 'model.safetensors').write_bytes(b'w' * 100)
        (distil / 'selected_model' / 'config.json').write_bytes(b'c' * 5)
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'):
            (weights / name).write_bytes(b't' * 7)
        refit = {'pickled_bytes': {'transformer': 4, 'model': 6, 'transformer_and_model': 12}}
        table = dc.artifacts_table(self.tmp / 'iap', distil, weights, refit, rows)
        dbow = (model_dir / 'model_dbow.pkl').stat().st_size
        totals = table[table.Component.str.startswith('TOTAL')].set_index('Detector').Bytes
        self.assertEqual(totals['IAP MLP'], dbow + 11 + 22)
        self.assertEqual(totals['IAP XGBoost'], dbow + 11 + 33)
        self.assertEqual(totals['E-PhishGen MLP'], 12)
        self.assertEqual(totals['DistilBERT'], 100 + 5 + 4 * 7)
        self.assertFalse(table[table.Detector == 'E-PhishGen MLP'].Stored.any())
        breakdown = table[table.Detector == 'IAP (Doc2Vec breakdown)']
        self.assertEqual(len(breakdown), len(rows))
        self.assertTrue(breakdown[breakdown.Component.str.endswith('(sum)')].Path.isna().all())


if __name__ == '__main__':
    unittest.main()
