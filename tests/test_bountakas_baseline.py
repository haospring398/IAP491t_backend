"""Test offline cho bountakas_baseline.py và download_bountakas_resources.py: export, run 1b, run IAP tổng hợp (dựng
bằng test_distilbert_baseline.build_world), run DistilBERT tổng hợp, BERT tí hon khởi tạo ngẫu nhiên và dữ liệu NLTK
giả (chỉ để kiểm ghim; bộ gắn từ loại/lemmatizer được thay bằng stub, không tải gì). Kiểm luật tiền xử lý, body rỗng,
siêu tham số, chọn chỉ trên validation và từng dòng từ chối của bảng I/O trong spec."""
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import bountakas_baseline as bb  # noqa: E402
import download_bountakas_resources as dlb  # noqa: E402
import test_distilbert_baseline as tdb  # noqa: E402

quiet, sha256, write_jsonl_gz = tdb.quiet, tdb.sha256, tdb.write_jsonl_gz
SPECIAL = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
TINY_HPARAMS = {'bert': {'max_length': 24, 'batch_size': 8, 'char_window': 60}}
DISTIL_THRESHOLD = 0.3141592653589793
RESAMPLES = 200


class StubTagger:
    """Gắn nhãn cố định theo đuôi từ (để kiểm ánh xạ Penn -> WordNet), ghi lại mọi lời gọi."""

    def __init__(self):
        self.calls = []

    def tag(self, tokens):
        self.calls.append(list(tokens))
        tags = {'ing': 'VBG', 'est': 'JJS', 'ly': 'RB'}
        return [(t, next((tag for end, tag in tags.items() if t.endswith(end)), 'NNS' if t.endswith('s') else 'NN'))
                for t in tokens]


class StubLemmatizer:
    def __init__(self):
        self.calls = []

    def lemmatize(self, word, pos='n'):
        self.calls.append((word, pos))
        return word[:-1] if pos == 'n' and word.endswith('s') and len(word) > 3 else word


def stub_cleaner():
    return bb.Cleaner(StubTagger(), StubLemmatizer())


def build_bert(folder):
    """BERT 1 lớp, 32 chiều, vocab vài chục từ; chỉ 5 file ghim. Trả về pins."""
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    folder = Path(folder)
    folder.mkdir(parents=True)
    words = sorted(set(tdb.PHISH + tdb.LEGIT + tdb.SHARED + [bb.URL_TOKEN]))
    vocab = SPECIAL + words + list('abcdefghijklmnopqrstuvwxyz') + ['##' + c for c in 'abcdefghijklmnopqrstuvwxyz']
    staging = folder.parent / (folder.name + '_staging')
    staging.mkdir()
    (staging / 'vocab.txt').write_text('\n'.join(vocab) + '\n', encoding='utf-8')
    BertTokenizerFast(vocab_file=str(staging / 'vocab.txt'), do_lower_case=False).save_pretrained(str(staging))
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64)
    BertModel(config).save_pretrained(str(staging), safe_serialization=True)
    for name in dlb.BERT['files']:
        shutil.copyfile(staging / name, folder / name)
    shutil.rmtree(staging)
    return {name: {'bytes': (folder / name).stat().st_size, 'sha256': sha256(folder / name)}
            for name in dlb.BERT['files']}


def build_resources(root):
    """resources/bert-base-cased (BERT tí hon) và resources/nltk_data (zip giả, chỉ để kiểm ghim)."""
    resources = Path(root) / 'resources'
    pins = {dlb.BERT_FOLDER: build_bert(resources / dlb.BERT_FOLDER), dlb.NLTK_FOLDER: {}}
    for name in dlb.NLTK['files']:
        path = resources / dlb.NLTK_FOLDER / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f'fake {name}'.encode())
        pins[dlb.NLTK_FOLDER][name] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    return resources, pins


def write_distilbert_run(folder, metas, seed=5):
    """Run 4a tổng hợp: run_config.json hoàn tất, test_scores.csv.gz, evaluation_results.csv khớp outputs_sha256."""
    from evaluate import classification_metrics
    folder = Path(folder)
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    test = metas['test']
    y = test.Class.to_numpy()
    margins = 3.0 * (2 * y - 1) + rng.normal(0, 2.0, size=len(y))
    frame = test[['RecordId', 'Source', 'Class']].copy()
    frame['DistilBERT'] = 1.0 / (1.0 + np.exp(-margins))
    frame['DistilBERT_margin'] = margins
    frame.to_csv(folder / 'test_scores.csv.gz', index=False, compression='gzip')
    metrics = classification_metrics(y, frame.DistilBERT.to_numpy(), DISTIL_THRESHOLD)
    pd.DataFrame([{'Model': 'DistilBERT', **metrics, 'Threshold': DISTIL_THRESHOLD}]).to_csv(
        folder / 'evaluation_results.csv', index=False)
    rehash_distilbert(folder)


def rehash_distilbert(folder):
    folder = Path(folder)
    state = {'config': {'kind': 'distilbert_baseline'}, 'status': 'complete', 'test_used_for_selection': False,
             'threshold': {'threshold': DISTIL_THRESHOLD}, 'selected_epoch': 2,
             'outputs_sha256': {n: sha256(folder / n) for n in ('test_scores.csv.gz', 'evaluation_results.csv')}}
    (folder / 'run_config.json').write_text(json.dumps(state), encoding='utf-8')


def rehash_tfidf(tfidf_run, split):
    """Sau khi sửa fields_<split>.jsonl.gz: cập nhật hash trong sidecar và manifest 1b (run 1b tự nhất quán)."""
    tfidf_run = Path(tfidf_run)
    digest = sha256(tfidf_run / f'fields_{split}.jsonl.gz')
    sidecar = json.loads((tfidf_run / f'fields_{split}.json').read_text(encoding='utf-8'))
    sidecar['sha256'] = digest
    (tfidf_run / f'fields_{split}.json').write_text(json.dumps(sidecar), encoding='utf-8')
    manifest = json.loads((tfidf_run / 'manifest.json').read_text(encoding='utf-8'))
    manifest['reread'][split]['sha256'] = digest
    (tfidf_run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


def build_world(root):
    root = Path(root)
    world, _ = quiet(tdb.build_world, root)
    shutil.rmtree(world['weights'])  # trọng số DistilBERT không dùng ở đây
    world['distilbert_run'] = root / 'distilbert_run'
    write_distilbert_run(world['distilbert_run'], world['metas'])
    world['resources'], world['pins'] = build_resources(root)
    return world


def copy_world(world, target):
    shutil.copytree(world['root'], target)
    moved = {k: Path(target) / Path(world[k]).relative_to(world['root'])
             for k in ('export', 'tfidf_run', 'iap_run', 'distilbert_run', 'resources')}
    return {**world, 'root': Path(target), **moved}


def run_world(world, output, cleaner=None, **overrides):
    kwargs = {'export': world['export'], 'tfidf_run': world['tfidf_run'], 'iap_run': world['iap_run'],
              'distilbert_run': world['distilbert_run'], 'resources': world['resources'], 'workers': 1,
              'allow_cpu': True, 'hparams': TINY_HPARAMS, 'pins': world['pins'],
              'cleaner': cleaner or stub_cleaner(), 'resamples': RESAMPLES}
    kwargs.update(overrides)
    with mock.patch('torch.cuda.is_available', return_value=False):
        return quiet(bb.run, output, **kwargs)


def state_of(output):
    return json.loads((Path(output) / bb.CONFIG).read_text(encoding='utf-8'))


# ---------------------------------------------------------------------------------------------------------------
# Đơn vị
# ---------------------------------------------------------------------------------------------------------------

class PreprocessTest(unittest.TestCase):
    def test_rules(self):
        text = ('<html><head><style>p {color: red}</style><script>var x = "hidden";</script></head>'
                '<body><p>Dear USER, VERIFY your Account&nbsp;now!</p><!-- secret comment -->'
                'Visit https://evil.example.com/login?id=42 or www.bank-site.com today.</body></html>')
        tokens = bb.tokenize(text)
        self.assertEqual(tokens, ['dear', 'user', 'verify', 'account', 'visit', bb.URL_TOKEN, bb.URL_TOKEN,
                                  'today'])  # 'your', 'now', 'or' là stop word
        for gone in ('color', 'red', 'var', 'hidden', 'secret', 'comment', 'html', 'body', 'nbsp', 'evil', 'login',
                     'bank', 'site'):
            self.assertNotIn(gone, tokens)
        self.assertEqual(bb.tokenize("Don't pay 100$ to café-owners_x2!"), ['pay', 'caf', 'owners', 'x'])
        self.assertEqual(bb.tokenize('HTTP://EXAMPLE.COM/A'), [bb.URL_TOKEN])

    def test_stopwords_are_the_complete_nltk_list(self):
        from preprocess import NLTK_ENGLISH_STOPWORDS
        self.assertEqual(bb.stopwords(), frozenset(NLTK_ENGLISH_STOPWORDS))
        self.assertIn('not', bb.stopwords())  # danh sách đầy đủ, không bỏ phủ định như preprocess._english_stopwords
        self.assertEqual(bb.tokenize('this is not the one we were'), ['one'])

    def test_pos_tags_drive_the_lemmatizer(self):
        tagger, lemmatizer = StubTagger(), StubLemmatizer()
        cleaner = bb.Cleaner(tagger, lemmatizer)
        self.assertEqual(cleaner.clean('Running accounts quickly, the biggest banks'),
                         'running account quickly biggest bank')
        self.assertEqual(tagger.calls, [['running', 'accounts', 'quickly', 'biggest', 'banks']])
        self.assertEqual(lemmatizer.calls, [('running', 'v'), ('accounts', 'n'), ('quickly', 'r'), ('biggest', 'a'),
                                            ('banks', 'n')])
        self.assertEqual(bb.wordnet_pos('CD'), 'n')

    def test_urls_survive_html_stripping_and_real_tags_go(self):
        self.assertEqual(bb.tokenize('Go to <http://x.example/a> now'), ['go', bb.URL_TOKEN])
        self.assertEqual(bb.tokenize('Reply\n<https://evil.example/x?a=1>\nthanks'), ['reply', bb.URL_TOKEN, 'thanks'])
        self.assertEqual(bb.tokenize('mail <user@example.com> ok'), ['mail', 'user', 'example', 'com', 'ok'])
        self.assertEqual(bb.tokenize('<b>Bold</b> <a href="http://x.example/a">click</a> <br/>'), ['bold', 'click'])
        self.assertEqual(bb.tokenize('<!DOCTYPE html><P CLASS="x">Hello</P>'), ['hello'])

    def test_empty_body_gives_no_tokens_and_no_tagger_call(self):
        tagger = StubTagger()
        cleaner = bb.Cleaner(tagger, StubLemmatizer())
        for text in ('', '   ', '<p>123 !!!</p>', 'the and of'):
            self.assertEqual(cleaner.clean(text), '')
        self.assertEqual(tagger.calls, [])

    def test_real_nltk_data_when_downloaded(self):
        folder = ROOT / dlb.DEFAULT_RESOURCES / dlb.NLTK_FOLDER
        try:
            dlb.verify_folder(folder, dlb.NLTK['files'])
        except dlb.VerificationError:
            self.skipTest('external/nltk_data is not downloaded (download_bountakas_resources.py)')
        cleaner = bb.Cleaner(*bb.load_nltk(folder))
        self.assertEqual(cleaner.clean('The banks verified the accounts'), 'bank verify account')
        _, lemmatizer = bb.load_nltk(folder)
        self.assertEqual(lemmatizer.lemmatize('better', 'a'), 'good')


class FeatureTest(unittest.TestCase):
    def test_hashing_tfidf(self):
        from sklearn.utils import murmurhash3_32
        tfidf = bb.HashingTfIdf(n_features=500, min_doc_freq=2, seed=42)
        self.assertEqual(tfidf.bucket('account'), murmurhash3_32('account', seed=42) % 500)
        self.assertTrue(0 <= tfidf.bucket('zzz') < 500)
        train = ['verify account account', 'verify meeting', 'lunch', '']
        counts = tfidf.term_counts(train)
        self.assertEqual(counts.shape, (4, 500))
        self.assertEqual(counts[0, tfidf.bucket('account')], 2.0)
        self.assertEqual(counts[3].nnz, 0)
        tfidf.fit(counts)
        m = 4
        self.assertAlmostEqual(tfidf.idf[tfidf.bucket('verify')], np.log((m + 1) / (2 + 1)))
        self.assertEqual(tfidf.idf[tfidf.bucket('lunch')], 0.0)  # df 1 < 2
        X = tfidf.transform(tfidf.term_counts(['verify verify lunch', '']))
        self.assertAlmostEqual(X[0, tfidf.bucket('verify')], 2 * np.log(5 / 3))
        self.assertEqual(X[1].nnz, 0)

    def test_word2vec_settings_and_document_vectors(self):
        docs = [' '.join(['verify', 'account', 'bank', 'urgent', 'login'] * 3) for _ in range(6)] + ['', 'unseen']
        model = bb.train_word2vec(docs, bb.HYPERPARAMETERS['word2vec'])
        self.assertEqual((model.sg, model.hs, model.negative, model.vector_size, model.window, model.min_count,
                          model.epochs, model.workers, model.sample), (1, 1, 0, 100, 5, 5, 1, 1, 0))
        self.assertEqual(model.seed, 42)
        vectors, empty = bb.document_vectors(model, ['verify account unseen', '', 'unseen'])
        self.assertEqual(vectors.shape, (3, 100))
        np.testing.assert_allclose(vectors[0], (model.wv['verify'] + model.wv['account']) / 2, rtol=1e-6)
        self.assertTrue((vectors[1] == 0).all() and (vectors[2] == 0).all())
        self.assertEqual(empty, 2)

    def test_training_sentences_are_cut_at_max_length(self):
        chunks = list(bb.TokenCorpus(['a b c d e', '', 'f'], 2))
        self.assertEqual(chunks, [['a', 'b'], ['c', 'd'], ['e'], ['f']])

    def test_classifier_hyperparameters(self):
        hp = bb.HYPERPARAMETERS
        lr = bb.build_classifier('LR', 'TF-IDF', hp)
        self.assertEqual((lr.C, lr.max_iter, lr.solver, lr.random_state), (np.inf, 10, 'lbfgs', 42))
        dt = bb.build_classifier('DT', 'BERT', hp)
        self.assertEqual((dt.max_depth, dt.criterion, dt.random_state), (5, 'gini', 42))
        rf = bb.build_classifier('RF', 'Word2Vec', hp)
        self.assertEqual((rf.n_estimators, rf.max_depth, rf.max_features, rf.random_state), (20, 5, 'sqrt', 42))
        gbt = bb.build_classifier('GBT', 'TF-IDF', hp)
        self.assertEqual((gbt.n_estimators, gbt.max_depth, gbt.learning_rate, gbt.loss, gbt.random_state),
                         (5, 3, 0.1, 'log_loss', 42))
        nb = bb.build_classifier('NB', 'TF-IDF', hp)
        self.assertEqual((type(nb).__name__, nb.alpha), ('MultinomialNB', 1.0))
        for features in ('Word2Vec', 'BERT'):
            pipe = bb.build_classifier('NB', features, hp)
            scaler, model = pipe.steps[0][1], pipe.steps[1][1]
            self.assertEqual((type(scaler).__name__, scaler.feature_range, scaler.clip), ('MinMaxScaler', (0, 1), True))
            self.assertEqual((type(model).__name__, model.alpha), ('MultinomialNB', 1.0))
        self.assertEqual(len(bb.COMBINATIONS), 15)

    def test_nb_on_embeddings_accepts_values_outside_the_train_range(self):
        rng = np.random.default_rng(0)
        X = {'train': rng.normal(size=(40, 5)), 'validation': rng.normal(size=(20, 5)) * 3,
             'test': rng.normal(size=(20, 5)) * 3}
        y = np.r_[np.zeros(20), np.ones(20)].astype(int)
        scores, info = bb.fit_and_score('BERT', 'NB', X, y, bb.HYPERPARAMETERS)
        self.assertEqual(info['estimator'], 'MinMaxScaler+MultinomialNB')
        self.assertTrue(all(((s >= 0) & (s <= 1)).all() for s in scores.values()))


class SelectionTest(unittest.TestCase):
    def row(self, name, met, recall, f2, ap):
        return {'Model': name, 'precision_target_met': met, 'recall': recall, 'f2': f2, 'average_precision': ap}

    def test_validation_rank_and_ties(self):
        rows = [self.row('a', False, 1.0, 0.99, 0.99), self.row('b', True, 0.8, 0.8, 0.9),
                self.row('c', True, 0.9, 0.8, 0.9), self.row('d', True, 0.9, 0.8, 0.9)]
        self.assertEqual(bb.select_combination(rows), 'c')  # feasible first, then recall; tie -> earlier

    def test_paired_tests_identical_and_better_arms(self):
        rng = np.random.default_rng(1)
        y = np.array([0, 1] * 100)
        groups = np.repeat(np.arange(50), 4)
        good = np.clip(y * 0.8 + rng.normal(0.1, 0.05, size=200), 0, 1)
        noisy = np.clip(y * 0.3 + rng.normal(0.35, 0.2, size=200), 0, 1)
        frame = bb.paired_tests(y, groups, 'X/Y', {'X/Y': (good, 0.5), 'IAP MLP': (good, 0.5)}, resamples=100)
        self.assertTrue((frame.Delta == 0).all() and (frame['McNemar-p'] == 1.0).all())
        frame = bb.paired_tests(y, groups, 'X/Y', {'X/Y': (good, 0.5), 'IAP MLP': (noisy, 0.5),
                                                   'DistilBERT': (noisy, 0.6)}, resamples=200)
        self.assertEqual(sorted(set(frame.Partner)), ['DistilBERT', 'IAP MLP'])
        auc = frame[(frame.Partner == 'IAP MLP') & (frame.Metric == 'ROC-AUC')].iloc[0]
        self.assertGreater(auc['CI-low'], 0)
        self.assertEqual((auc.Comparison, auc.Clusters), ('X/Y - IAP MLP', 50))

    def test_main_reexecs_under_hash_seed_zero(self):
        argv = ['--output', 'somewhere']
        with mock.patch.dict('os.environ'), mock.patch.object(bb.subprocess, 'run') as run:
            os.environ.pop('PYTHONHASHSEED', None)
            run.return_value.returncode = 5
            self.assertEqual(bb.main(argv), 5)
        command, = run.call_args.args
        self.assertEqual(command, [sys.executable, str(Path(bb.__file__).resolve()), *argv])
        self.assertEqual(run.call_args.kwargs['env']['PYTHONHASHSEED'], '0')


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.spec = {'repo': 'x/y', 'revision': 'r' * 40, 'url': 'https://example.invalid/{repo}/{revision}/{name}',
                     'source': 'https://example.invalid', 'license': 'test',
                     'files': {'corpora/a.zip': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_real_pins(self):
        self.assertEqual(set(dlb.BERT['files']), {'config.json', 'vocab.txt', 'tokenizer.json',
                                                  'tokenizer_config.json', 'model.safetensors'})
        self.assertEqual(set(dlb.NLTK['files']), {'corpora/wordnet.zip', 'corpora/omw-1.4.zip',
                                                  'taggers/averaged_perceptron_tagger_eng.zip'})
        for spec in dlb.SOURCES.values():
            self.assertEqual(len(spec['revision']), 40)
            for pin in spec['files'].values():
                self.assertEqual(len(pin['sha256']), 64)

    def test_fetch_verifies_and_present_files_send_no_request(self):
        folder = self.tmp / 'nltk_data'
        methods, _ = quiet(dlb.fetch_folder, folder, self.spec, opener=lambda request, timeout: BytesIO(b'abc'))
        self.assertEqual(methods, {'corpora/a.zip': 'download'})
        opener = mock.Mock(side_effect=AssertionError('no request may be sent'))
        self.assertEqual(quiet(dlb.fetch_folder, folder, self.spec, opener=opener)[0], {'corpora/a.zip': 'present'})
        opener.assert_not_called()
        dlb.write_manifest(folder, self.spec, {'corpora/a.zip': 'present'})
        self.assertEqual(set(dlb.verify_folder(folder, self.spec['files'])), {'corpora/a.zip'})

    def test_tampered_missing_and_extra_files_are_named(self):
        folder = self.tmp / 'nltk_data'
        (folder / 'corpora').mkdir(parents=True)
        (folder / 'corpora' / 'a.zip').write_bytes(b'abd')
        with self.assertRaisesRegex(dlb.VerificationError, 'a.zip'):
            dlb.verify_folder(folder, self.spec['files'])
        with self.assertRaisesRegex(dlb.VerificationError, 'a.zip'):
            dlb.fetch_folder(folder, self.spec, opener=mock.Mock(side_effect=AssertionError('no request')))
        (folder / 'corpora' / 'a.zip').write_bytes(b'abc')
        (folder / 'corpora' / 'stopwords.zip').write_bytes(b'x')
        with self.assertRaisesRegex(dlb.VerificationError, 'stopwords.zip'):
            dlb.verify_folder(folder, self.spec['files'])
        (folder / 'corpora' / 'stopwords.zip').unlink()
        (folder / 'corpora' / 'a.zip').unlink()
        with self.assertRaisesRegex(dlb.VerificationError, 'a.zip'):
            dlb.verify_folder(folder, self.spec['files'])


# ---------------------------------------------------------------------------------------------------------------
# Toàn bộ
# ---------------------------------------------------------------------------------------------------------------

class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import evaluate
        cls.tmp = Path(tempfile.mkdtemp())
        cls.world = build_world(cls.tmp / 'world')
        cls.output = cls.tmp / 'runs' / 'bountakas'
        cls.threshold_calls, cls.rank_calls = [], []
        real_threshold, real_rank = evaluate.select_threshold, evaluate.validation_rank

        def spy_threshold(y, scores, min_precision=0.9):
            cls.threshold_calls.append(np.asarray(y).copy())
            return real_threshold(y, scores, min_precision)

        def spy_rank(result):
            cls.rank_calls.append(result['Model'])
            return real_rank(result)

        with mock.patch('evaluate.select_threshold', side_effect=spy_threshold), \
                mock.patch('evaluate.validation_rank', side_effect=spy_rank):
            cls.code, cls.log = run_world(cls.world, cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        world = copy_world(self.world, self.tmp / f'{name}_world')
        return world, self.tmp / f'{name}_runs' / 'bountakas'

    def assert_refused(self, world, output, pattern, **overrides):
        code, log = run_world(world, output, **overrides)
        self.assertEqual(code, 2, log)
        self.assertRegex(log, pattern)
        self.assertFalse(output.exists(), 'nothing may be written')

    def test_full_run_outputs(self):
        self.assertEqual(self.code, 0, self.log)
        state = state_of(self.output)
        self.assertEqual(state['status'], 'complete')
        self.assertIs(state['test_used_for_selection'], False)
        written = {'validation_results.csv', 'evaluation_results.csv', 'evaluation_by_source.csv',
                   'paired_tests.csv', 'validation_scores.csv.gz', 'test_scores.csv.gz'}
        self.assertEqual(set(state['outputs_sha256']), written)
        self.assertEqual({p.name for p in self.output.iterdir()}, written | {bb.CONFIG})
        config = state['config']
        for key in ('code_sha256', 'libraries', 'python_hash_seed', 'hyperparameters', 'device', 'resources',
                    'export', 'tfidf_run', 'iap_run', 'distilbert_run', 'bootstrap'):
            self.assertIn(key, config)
        self.assertIn('bountakas_baseline.py', config['code_sha256'])
        self.assertEqual(config['resources']['bert-base-cased']['files'], self.world['pins']['bert-base-cased'])
        self.assertEqual(config['iap_run']['partner_threshold'], tdb.IAP_THRESHOLD)
        self.assertEqual(config['distilbert_run']['threshold'], DISTIL_THRESHOLD)
        self.assertGreaterEqual(len(state['deviations']), 10)
        validation = pd.read_csv(self.output / 'validation_results.csv')
        self.assertEqual(validation.Model.tolist(), [bb.model_name(f, c) for f, c in bb.COMBINATIONS])
        self.assertEqual(int(validation['Selected-on-validation'].sum()), 1)
        evaluation = pd.read_csv(self.output / 'evaluation_results.csv')
        self.assertEqual(len(evaluation), 30)
        self.assertEqual(sorted(set(evaluation['Threshold-rule'].astype(str))), ['0.5', 'validation'])
        self.assertTrue((evaluation[evaluation['Threshold-rule'].astype(str) == '0.5'].Threshold == 0.5).all())
        self.assertTrue((evaluation[['TN', 'FP', 'FN', 'TP']].sum(axis=1) == tdb.SIZES['test']).all())
        by_source = pd.read_csv(self.output / 'evaluation_by_source.csv')
        self.assertEqual(int(by_source.Count.sum()), 30 * tdb.SIZES['test'])
        scores = pd.read_csv(self.output / 'test_scores.csv.gz', dtype={'RecordId': str})
        self.assertEqual(scores.RecordId.tolist(), self.world['metas']['test'].RecordId.tolist())
        self.assertEqual(list(scores.columns[3:]), validation.Model.tolist())
        from evaluate import select_threshold
        val_scores = pd.read_csv(self.output / 'validation_scores.csv.gz', dtype={'RecordId': str},
                                 float_precision='round_trip')
        val_meta = self.world['metas']['validation']
        self.assertEqual(val_scores.RecordId.tolist(), val_meta.RecordId.tolist())
        self.assertEqual(val_scores.Class.tolist(), val_meta.Class.tolist())
        self.assertEqual(list(val_scores.columns), ['RecordId', 'Source', 'Class'] + validation.Model.tolist())
        exact = pd.read_csv(self.output / 'validation_results.csv', float_precision='round_trip')
        for row in exact.itertuples():
            decision = select_threshold(val_meta.Class.to_numpy(), val_scores[row.Model].to_numpy(), 0.9)
            self.assertEqual(decision['threshold'], row.threshold, row.Model)
        self.assertTrue(all('other_warnings' in info for info in state['fits'].values()))
        tests = pd.read_csv(self.output / 'paired_tests.csv')
        selected = state['selected_model']
        self.assertEqual(len(tests), 2 * len(bb.ba.PAIRED_METRICS))
        self.assertEqual(set(tests.Model), {selected})
        self.assertEqual(dict(zip(tests.Partner, tests['Partner-threshold'])),
                         {'IAP MLP': tdb.IAP_THRESHOLD, 'DistilBERT': DISTIL_THRESHOLD})
        self.assertTrue((tests['Bootstrap-resamples'] == RESAMPLES).all() and (tests['Bootstrap-seed'] == 0).all())
        self.assertTrue((tests.Clusters == self.world['metas']['test']._group.nunique()).all())
        threshold = validation[validation.Model == selected].threshold.iat[0]
        self.assertTrue((tests['Model-threshold'] == threshold).all())
        from evaluate import classification_metrics
        y = self.world['metas']['test'].Class.to_numpy()
        ours = classification_metrics(y, scores[selected].to_numpy(), threshold)
        recall = tests[(tests.Partner == 'DistilBERT') & (tests.Metric == 'Recall')].iloc[0]
        self.assertAlmostEqual(recall['Model-value'], ours['Recall'], places=12)
        distil = pd.read_csv(self.world['distilbert_run'] / 'test_scores.csv.gz').DistilBERT.to_numpy()
        self.assertAlmostEqual(recall['Partner-value'],
                               classification_metrics(y, distil, DISTIL_THRESHOLD)['Recall'], places=12)

    def test_selection_uses_validation_only(self):
        self.assertEqual(self.code, 0, self.log)
        y_val = self.world['metas']['validation'].Class.to_numpy()
        self.assertEqual(len(self.threshold_calls), 15)
        for y in self.threshold_calls:
            np.testing.assert_array_equal(y, y_val)
        self.assertEqual(sorted(self.rank_calls), sorted(bb.model_name(f, c) for f, c in bb.COMBINATIONS))
        validation = pd.read_csv(self.output / 'validation_results.csv')
        records = validation.to_dict('records')
        self.assertEqual(state_of(self.output)['selected_model'], bb.select_combination(records))
        evaluation = pd.read_csv(self.output / 'evaluation_results.csv')
        primary = evaluation[evaluation['Threshold-rule'].astype(str) == 'validation']
        self.assertEqual(primary.Threshold.tolist(), validation.threshold.tolist())

    def test_empty_body_rows_are_kept_with_zero_vectors(self):
        self.assertEqual(self.code, 0, self.log)
        stats = state_of(self.output)['stats']
        for split in bb.SPLITS:
            self.assertEqual(stats['text'][split]['rows'], tdb.SIZES[split])
            self.assertGreaterEqual(stats['text'][split]['empty'], 1)
            self.assertGreaterEqual(stats['tfidf']['empty_rows'][split], 1)
            self.assertGreaterEqual(stats['word2vec']['zero_vector_rows'][split], 1)
            self.assertEqual(stats['bert'][split]['rows'], tdb.SIZES[split])
        scores = pd.read_csv(self.output / 'test_scores.csv.gz')
        self.assertEqual(len(scores), tdb.SIZES['test'])
        self.assertTrue(np.isfinite(scores.iloc[2, 3:].to_numpy(dtype=float)).all())

    def test_output_not_empty_is_refused(self):
        world, output = self.fresh('not_empty')
        output.mkdir(parents=True)
        (output / 'keep.txt').write_text('mine', encoding='utf-8')
        code, log = run_world(world, output)
        self.assertEqual(code, 2, log)
        self.assertIn('not empty', log)
        self.assertEqual([p.name for p in output.iterdir()], ['keep.txt'])

    def test_tampered_resource_is_refused(self):
        world, output = self.fresh('tampered_nltk')
        path = world['resources'] / dlb.NLTK_FOLDER / 'corpora' / 'wordnet.zip'
        path.write_bytes(path.read_bytes() + b'!')
        self.assert_refused(world, output, 'wordnet.zip')
        world, output = self.fresh('tampered_bert')
        path = world['resources'] / dlb.BERT_FOLDER / 'model.safetensors'
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        self.assert_refused(world, output, 'model.safetensors')
        world, output = self.fresh('extra_bert')
        (world['resources'] / dlb.BERT_FOLDER / 'pytorch_model.bin').write_bytes(b'pickle')
        self.assert_refused(world, output, 'pytorch_model.bin')

    def test_misaligned_fields_are_refused(self):
        world, output = self.fresh('misaligned_fields')
        path = world['tfidf_run'] / 'fields_validation.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
        rows[0], rows[1] = rows[1], rows[0]
        write_jsonl_gz(path, rows)
        rehash_tfidf(world['tfidf_run'], 'validation')  # run 1b tự nhất quán, chỉ thứ tự khác export
        self.assert_refused(world, output, 'not aligned')

    def test_distilbert_misaligned_or_confusion_mismatch_is_refused(self):
        world, output = self.fresh('distil_ids')
        path = world['distilbert_run'] / 'test_scores.csv.gz'
        frame = pd.read_csv(path, dtype={'RecordId': str})
        frame.loc[0, 'RecordId'] = 'f' * 64
        frame.to_csv(path, index=False, compression='gzip')
        rehash_distilbert(world['distilbert_run'])
        self.assert_refused(world, output, 'RecordIds differ')
        world, output = self.fresh('distil_labels')
        frame = pd.read_csv(world['distilbert_run'] / 'test_scores.csv.gz', dtype={'RecordId': str})
        frame.loc[0, 'Class'] = 1 - frame.loc[0, 'Class']
        frame.to_csv(world['distilbert_run'] / 'test_scores.csv.gz', index=False, compression='gzip')
        rehash_distilbert(world['distilbert_run'])
        self.assert_refused(world, output, 'labels differ')
        world, output = self.fresh('distil_confusion')
        path = world['distilbert_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[0, 'FP'] += 1
        frame.to_csv(path, index=False)
        rehash_distilbert(world['distilbert_run'])
        self.assert_refused(world, output, 'TN/FP/FN/TP')
        world, output = self.fresh('distil_hash')
        path = world['distilbert_run'] / 'evaluation_results.csv'
        path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
        self.assert_refused(world, output, 'does not match the hash')

    def test_iap_misaligned_or_confusion_mismatch_is_refused(self):
        world, output = self.fresh('iap_confusion')
        path = world['iap_run'] / 'evaluation_results.csv'
        frame = pd.read_csv(path)
        frame.loc[frame.Model == 'MLP', 'FP'] += 1
        frame.to_csv(path, index=False)
        self.assert_refused(world, output, 'TN/FP/FN/TP')
        world, output = self.fresh('iap_ids')
        meta_path = world['iap_run'] / 'test_metadata.csv'
        meta = pd.read_csv(meta_path, dtype={'RecordId': str})
        meta.loc[0, 'RecordId'] = 'f' * 64
        meta.to_csv(meta_path, index=False)
        tdb.write_iap_manifest(world['iap_run'])  # manifest IAP tự nhất quán, chỉ RecordId khác export
        self.assert_refused(world, output, 'RecordIds differ')

    def test_no_cuda_without_allow_cpu_is_refused(self):
        world, output = self.fresh('no_cuda')
        self.assert_refused(world, output, 'CUDA', allow_cpu=False)


class CleanAllWorkersTest(unittest.TestCase):
    def test_two_workers_match_single_process_in_order(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            world = build_world(tmp / 'world')
            nltk_dir = world['resources'] / dlb.NLTK_FOLDER
            single = bb.clean_all(world['tfidf_run'], world['metas'], nltk_dir, 1, cleaner=stub_cleaner())
            pooled, _ = quiet(bb.clean_all, world['tfidf_run'], world['metas'], nltk_dir, 2, chunk=5,
                              cleaner_factory=stub_cleaner)
            for split in bb.SPLITS:
                self.assertEqual(len(pooled[split]), tdb.SIZES[split])
                self.assertEqual(pooled[split], single[split], split)
            self.assertGreater(tdb.SIZES['train'], 5 * 2 * 4)  # more chunks than the pending bound (workers * 4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class BertEmbedTest(unittest.TestCase):
    def test_masked_mean_and_row_order_match_unbatched_forward(self):
        import torch
        import distilbert_baseline as db
        tmp = Path(tempfile.mkdtemp())
        try:
            build_bert(tmp / 'bert')
            tokenizer = db.load_tokenizer(tmp / 'bert')
            model = bb.load_bert(tmp / 'bert', torch.device('cpu'))
            texts = ['verify account', '', ' '.join(tdb.PHISH + tdb.LEGIT), 'meeting', 'bank login urgent click']
            encoded, _ = db.encode_texts(tokenizer, texts, 24, 60)
            self.assertGreater(len({len(e) for e in encoded}), 2)
            tokens = bb.pack_tokens(encoded)
            out = bb.bert_embed(model, tokens, {'batch_size': 2, 'fp16_autocast': True}, torch.device('cpu'),
                                tokenizer.pad_token_id)
            self.assertEqual(out.shape, (len(texts), model.config.hidden_size))
            with torch.inference_mode():
                for row, ids in enumerate(encoded):
                    hidden = model(input_ids=torch.as_tensor(ids, dtype=torch.long)[None]).last_hidden_state[0]
                    np.testing.assert_allclose(out[row], hidden.mean(dim=0).numpy(), atol=1e-5, rtol=1e-5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
