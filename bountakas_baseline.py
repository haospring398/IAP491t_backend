"""Baseline văn bản của Bountakas, Koutroumpouchos và Xenakis (ARES 2021) cài lại trên đúng split v6 của IAP.

Spec: _bmad-output/implementation-artifacts/spec-bountakas-baseline.md. Bài báo: P. Bountakas, K. Koutroumpouchos,
C. Xenakis, "A Comparison of Natural Language Processing and Machine Learning Methods for Phishing Email Detection",
ARES 2021, doi 10.1145/3465481.3469205. Mã ở đây được viết lại từ mô tả trong bài báo (mục 3.2–3.6); không sao chép
hay dịch mã nguồn GPL-3.0 của tác giả (github.com/KostasKoutrou/Text_Phishing_Email_ML_Classification).

Quy trình:
  1. Văn bản = trường `text` (chỉ body, như bài báo) của fields_<split>.jsonl.gz mà run 1b đã đọc lại từ email thô
     (ghim hash, thẳng hàng với RecordId của export v6; nhãn lấy từ metadata của export).
  2. Tiền xử lý: bỏ phần tử HTML, chữ thường, thay URL bằng một token cố định, token = chuỗi a–z, bỏ stop word
     (danh sách tiếng Anh của NLTK 3.10.3, preprocess.NLTK_ENGLISH_STOPWORDS), gắn nhãn từ loại bằng
     averaged_perceptron_tagger_eng rồi lemmatize bằng WordNet theo từ loại (dữ liệu NLTK ghim trong external/nltk_data).
  3. Ba bộ đặc trưng: TF-IDF (băm vào 500 cột + IDF, tần suất văn bản tối thiểu 2), Word2Vec (gensim skip-gram,
     hierarchical softmax, 100 chiều, cửa sổ 5, min count 5, 1 epoch, seed 42, một worker; vector văn bản = trung bình
     vector từ, không có từ nào thì vector 0) và BERT (bert-base-cased đóng băng, ghim; trung bình các embedding token
     của lớp cuối theo attention mask trên 512 token đầu).
  4. Năm classifier với siêu tham số của bài báo (mục 3.6): LR, DT, RF, GBT, NB (NB trên embedding: MinMax về [0, 1]
     fit trên train). Đủ 15 tổ hợp, mỗi tổ hợp fit một lần trên train.
  5. Ngưỡng chọn trên validation bằng evaluate.select_threshold, tổ hợp được chọn bằng evaluate.validation_rank;
     test chấm đúng một lần ở ngưỡng validation (chính) và ở 0,5 (ngưỡng của bài báo, chỉ để chẩn đoán).
  6. Tổ hợp được chọn so với MLP của IAP (runs/2026-11-08_baseline_v6_local, chấm lại trên data_X_test ở ngưỡng
     run_manifest, ma trận nhầm lẫn phải bằng evaluation_results.csv) và DistilBERT (runs/2026-12-01_distilbert) trên
     cùng các dòng test: bootstrap cặp theo cụm _group (1.000 lần, seed 0) và McNemar chính xác (helper của
     block_ablation.py).

    .venv/Scripts/python.exe bountakas_baseline.py --output runs/<YYYY-MM-DD>_bountakas \\
        [--tfidf-run runs/2026-11-24_ephishgen_tfidf] [--iap-run runs/2026-11-08_baseline_v6_local] \\
        [--distilbert-run runs/2026-12-01_distilbert] [--resources external] [--export runs/2026-11-08_features_v6] \\
        [--workers N]

Tài nguyên phải được tải trước bằng download_bountakas_resources.py; mỗi lần chạy kiểm lại offline. Mọi phép kiểm
đầu vào chạy trước khi ghi bất kỳ file nào (exit 2). Chỉ ghi vào thư mục --output mới hoặc rỗng, không chạy tiếp.
Cần CUDA cho BERT (--allow-cpu chỉ cho test). Không dùng test cho bất kỳ lựa chọn nào.
"""
import argparse
import functools
import gzip
import html
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import distilbert_baseline as db
import download_bountakas_resources as dlb
import ephishgen_iap as iap
import external_test as et

BASE_DIR = Path(__file__).resolve().parent
KIND = 'bountakas_baseline'
VERSION = 1
CONFIG = 'run_config.json'
SPLITS = iap.SPLITS
DEFAULT_EXPORT = Path('runs/2026-11-08_features_v6')
DEFAULT_TFIDF_RUN = Path('runs/2026-11-24_ephishgen_tfidf')
DEFAULT_IAP_RUN = Path('runs/2026-11-08_baseline_v6_local')
DEFAULT_DISTILBERT_RUN = Path('runs/2026-12-01_distilbert')
DEFAULT_RESOURCES = dlb.DEFAULT_RESOURCES
IAP_MODEL = 'MLP'
DISTILBERT_MODEL = 'DistilBERT'
PARTNERS = ('IAP MLP', 'DistilBERT')
FEATURE_SETS = ('TF-IDF', 'Word2Vec', 'BERT')
CLASSIFIERS = ('LR', 'DT', 'RF', 'GBT', 'NB')
COMBINATIONS = tuple((features, classifier) for features in FEATURE_SETS for classifier in CLASSIFIERS)
PAPER_THRESHOLD = 0.5
CONFUSION = ('TN', 'FP', 'FN', 'TP')
# Script này và mọi module của dự án mà nó import (trực tiếp hoặc gián tiếp).
CODE_FILES = tuple(dict.fromkeys(('bountakas_baseline.py', 'download_bountakas_resources.py') + tuple(db.CODE_FILES)
                                 + ('ephishgen_baseline.py', 'load_data.py', 'download_ephishllm.py')))

URL_TOKEN = 'urltoken'
STOPWORDS = None  # nạp lười từ preprocess (tránh import nặng khi chỉ dùng hằng số)
HTML_BLOCK = re.compile(r'<(script|style)\b[^>]*>.*?</\1\s*>', re.I | re.S)
HTML_COMMENT = re.compile(r'<!--.*?-->', re.S)
# Thẻ HTML thật: tên thẻ rồi khoảng trắng, '/' hoặc '>' ngay sau (không bắt <http://...> hay <user@host> trong văn bản
# thuần) và không vượt qua xuống dòng.
HTML_TAG = re.compile(r'</?[a-zA-Z][a-zA-Z0-9-]*(?:[ \t/][^<>\n]*)?>|<![a-zA-Z][^<>\n]*>')
URL = re.compile(r'(?:https?://|ftp://|www\.)\S+', re.I)
WORD = re.compile(r'[a-z]+')
POS_MAP = {'J': 'a', 'V': 'v', 'N': 'n', 'R': 'r'}  # Penn Treebank -> WordNet; còn lại: danh từ (mặc định WordNet)

HYPERPARAMETERS = {
    'text': '1b fields text (email body only: text/plain plus stripped text/html, attachments ignored)',
    'preprocessing': {
        'order': ['remove HTML script/style blocks, comments and tags; unescape entities', 'lowercase',
                  f'replace URLs (http://, https://, ftp://, www.) by the token "{URL_TOKEN}"',
                  'tokens = maximal runs of a-z', 'remove NLTK 3.10.3 English stop words',
                  'POS tag (nltk PerceptronTagger, averaged_perceptron_tagger_eng)',
                  'WordNet lemmatisation with the POS (J->a, V->v, N->n, R->r, other->n)'],
        'url_token': URL_TOKEN, 'token_pattern': '[a-z]+',
        'stopwords': 'preprocess.NLTK_ENGLISH_STOPWORDS (nltk 3.10.3 english, complete list)',
    },
    'tfidf': {'hashing': 'MurmurHash3 x86 32-bit, seed 42, non-negative modulo (as Spark ML HashingTF)',
              'n_features': 500, 'tf': 'raw term counts', 'min_doc_freq': 2,
              'idf': 'log((m + 1) / (df + 1)) on train, 0 when df < min_doc_freq (as Spark ML IDF)'},
    'word2vec': {'library': 'gensim', 'sg': 1, 'hs': 1, 'negative': 0, 'vector_size': 100, 'window': 5,
                 'min_count': 5, 'epochs': 1, 'seed': 42, 'workers': 1, 'alpha': 0.025, 'min_alpha': 0.0001,
                 'sample': 0, 'max_sentence_length': 1000, 'trained_on': 'train split only',
                 'document_vector': 'mean of the in-vocabulary word vectors; zero vector when none'},
    'bert': {'pretrained': 'bert-base-cased', 'frozen': True, 'input': 'cleaned text (lemmas joined by spaces)',
             'max_length': 512, 'truncation': 'head', 'pooling': 'attention-masked mean of the last hidden layer '
             '(every position with mask 1, [CLS] and [SEP] included)', 'batch_size': 64,
             'fp16_autocast': True, 'char_window': 16384},
    'classifiers': {
        'LR': {'estimator': 'LogisticRegression', 'C': 'inf (no penalty)', 'max_iter': 10, 'solver': 'lbfgs',
               'random_state': 42},
        'DT': {'estimator': 'DecisionTreeClassifier', 'max_depth': 5, 'criterion': 'gini', 'random_state': 42},
        'RF': {'estimator': 'RandomForestClassifier', 'n_estimators': 20, 'max_depth': 5, 'max_features': 'sqrt',
               'bootstrap': True, 'random_state': 42},
        'GBT': {'estimator': 'GradientBoostingClassifier', 'n_estimators': 5, 'max_depth': 3, 'learning_rate': 0.1,
                'loss': 'log_loss', 'random_state': 42},
        'NB': {'estimator': 'MultinomialNB', 'alpha': 1.0,
               'embeddings': 'MinMaxScaler(clip=True) fitted on train before NB (Word2Vec, BERT); TF-IDF as is'},
    },
    'seed': 42,
    'threshold': 'evaluate.select_threshold on validation (primary); 0.5 reported as a diagnostic',
    'selection': 'evaluate.validation_rank over the 15 combinations (validation only)',
}
BOOTSTRAP = {'resamples': ba.BOOTSTRAP_RESAMPLES, 'seed': ba.BOOTSTRAP_SEED, 'unit': 'test _group cluster',
             'metrics': list(ba.PAIRED_METRICS), 'mcnemar': 'exact two-sided binomial'}
PAPER = {'citation': 'P. Bountakas, K. Koutroumpouchos, C. Xenakis. A Comparison of Natural Language Processing and '
                     'Machine Learning Methods for Phishing Email Detection. ARES 2021. doi:10.1145/3465481.3469205',
         'code': 'https://github.com/KostasKoutrou/Text_Phishing_Email_ML_Classification (GPL-3.0; not copied: '
                 'reimplemented from the paper)'}
DEVIATIONS = [
    'Data: the IAP v6 split (train 243,965 / validation 78,662 / test 78,398 after deduplication, 9 sources, '
    '16.6% phishing on test) instead of the paper\'s Nazario 2015-2020 + Enron 80:20 splits; there is a validation '
    'split that the paper does not have.',
    'Body text: the 1b re-read (text/plain plus BeautifulSoup-stripped text/html, attachments ignored) instead of the '
    'authors\' own parser; HTML elements left in that text are removed again by regular expressions.',
    'Implementation: scikit-learn, gensim and transformers on one machine instead of Apache Spark (Spark ML and Spark '
    'NLP). Equivalent settings were chosen where the paper names them; behaviour of Spark internals is not '
    'reproduced bit for bit.',
    'Chi-square feature selection is not applied: the paper names it without a size, and the authors\' default run '
    'does not use it.',
    'Stop words: the complete NLTK 3.10.3 English list (preprocess.NLTK_ENGLISH_STOPWORDS); the paper does not name '
    'its list.',
    f'URLs are replaced by the fixed token "{URL_TOKEN}" (the paper says "a fixed string" without naming it).',
    'TF-IDF follows the Spark ML HashingTF/IDF formulas (raw counts hashed into 500 columns, '
    'idf = log((m + 1) / (df + 1)), 0 below document frequency 2), not the normalised TF and log(n / df) of the '
    'paper\'s equations 2-3.',
    'Word2Vec: gensim with sample=0 (no frequent-word downsampling, as Spark), training sentences cut into chunks of '
    '1,000 tokens (Spark maxSentenceLength); the document vector averages the in-vocabulary words only (Spark divides '
    'by all tokens of the document).',
    'BERT: frozen bert-base-cased (pinned revision) applied to the cleaned, lowercased, lemmatised text, attention-'
    'masked mean of the last layer over the first 512 WordPiece tokens ([CLS]/[SEP] included), fp16 autocast on CUDA; '
    'the paper does not state the pooling, length or model variant. GPU kernels are not bit-deterministic.',
    'LR: scikit-learn lbfgs with C=inf and max_iter=10 (no internal standardisation as in Spark; ConvergenceWarnings '
    'are expected and counted).',
    'DT, RF and GBT split on exact feature values (scikit-learn) instead of Spark maxBins 32/16 binning; RF uses '
    'max_features="sqrt" (Spark "auto" for classification).',
    'NB on Word2Vec/BERT: MinMaxScaler fitted on train, with validation/test values clipped to [0, 1] (multinomial NB '
    'rejects negative values).',
    'Threshold: the validation-selected threshold (evaluate.select_threshold, precision >= 0.9 on validation) is '
    'primary, as for every other detector in this benchmark; the paper\'s 0.5 is reported as a diagnostic only. The '
    'combination is chosen on validation (evaluate.validation_rank), never on test.',
    'One seed (42) for every random component; no seed spread is measured.',
    'omw-1.4 is pinned and on the NLTK path as decided, but nltk 3.10.3 English lemmatisation does not read it.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): tài nguyên bị sửa, đầu vào lệch RecordId/nhãn, ma trận nhầm lẫn của đối tác khác bản
    đã lưu, thư mục output không rỗng. Không file nào được ghi."""


REFUSALS = (Refused, db.Refused, iap.ConfigMismatch, dlb.VerificationError)
file_sha256 = db.file_sha256
load_json = db.load_json
save_json = db.save_json
save_csv = db.save_csv
save_csv_gz = db.save_csv_gz


def model_name(features, classifier):
    return f'{features}/{classifier}'


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def library_versions():
    import gensim
    import nltk
    import scipy
    import sklearn
    return {**db.library_versions(), 'gensim': gensim.__version__, 'nltk': nltk.__version__,
            'scipy': scipy.__version__, 'sklearn': sklearn.__version__}


def git_commit():
    """Chỉ commit đang checkout (git status trên repo này mất vài giây; hash code đã ghi đủ)."""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:  # không có git: chỉ mất thông tin
        return None


# ---------------------------------------------------------------------------------------------------------------
# Tiền xử lý (bài báo mục 3.3)
# ---------------------------------------------------------------------------------------------------------------

def stopwords():
    global STOPWORDS
    if STOPWORDS is None:
        from preprocess import NLTK_ENGLISH_STOPWORDS
        STOPWORDS = frozenset(NLTK_ENGLISH_STOPWORDS)
    return STOPWORDS


def strip_html(text):
    """Bỏ khối script/style, chú thích và thẻ HTML, rồi giải mã thực thể (&amp; -> &, &nbsp; -> khoảng trắng)."""
    text = HTML_BLOCK.sub(' ', text)
    text = HTML_COMMENT.sub(' ', text)
    text = HTML_TAG.sub(' ', text)
    return html.unescape(text)


def tokenize(text):
    """Token a–z sau khi bỏ HTML, chuyển chữ thường, thay URL bằng URL_TOKEN và bỏ stop word."""
    text = strip_html(text).lower()
    text = URL.sub(f' {URL_TOKEN} ', text)
    words = stopwords()
    return [token for token in WORD.findall(text) if token not in words]


def wordnet_pos(tag):
    return POS_MAP.get(tag[:1], 'n')


class Cleaner:
    """Token -> nhãn từ loại -> lemma WordNet. tagger cần .tag(tokens), lemmatizer cần .lemmatize(word, pos)."""

    def __init__(self, tagger, lemmatizer):
        self._tag = tagger.tag
        self._lemma = functools.lru_cache(maxsize=1 << 20)(lemmatizer.lemmatize)

    def clean_tokens(self, text):
        tokens = tokenize(text)
        if not tokens:
            return []
        return [self._lemma(word, wordnet_pos(tag)) for word, tag in self._tag(tokens)]

    def clean(self, text):
        return ' '.join(self.clean_tokens(text))


def load_nltk(nltk_dir):
    """PerceptronTagger và WordNetLemmatizer chỉ từ thư mục dữ liệu NLTK đã kiểm (không tìm ở nơi khác)."""
    import nltk
    nltk.data.path[:] = [str(Path(nltk_dir).resolve())]
    from nltk.stem import WordNetLemmatizer
    from nltk.tag import PerceptronTagger
    tagger = PerceptronTagger()
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize('better', 'a')  # nạp WordNet ngay: lỗi tài nguyên lộ ra trước khi xử lý dữ liệu
    return tagger, lemmatizer


_WORKER_CLEANER = None


def _init_worker(nltk_dir, factory=None):
    """factory: hàm cấp module trả về Cleaner (chỉ để test chạy được nhánh nhiều tiến trình mà không cần NLTK thật)."""
    global _WORKER_CLEANER
    _WORKER_CLEANER = factory() if factory is not None else Cleaner(*load_nltk(nltk_dir))


def _clean_chunk(texts):
    return [_WORKER_CLEANER.clean(text) for text in texts]


def fields_path(tfidf_run, split):
    return Path(tfidf_run) / f'fields_{split}.jsonl.gz'


def iter_texts(tfidf_run, split, meta):
    """Trường text của fields_<split>.jsonl.gz theo đúng thứ tự RecordId của metadata export; lệch thì từ chối."""
    path = fields_path(tfidf_run, split)
    count = 0
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            record = json.loads(line)
            if index >= len(meta) or record.get('RecordId') != meta.RecordId.iat[index]:
                raise Refused(f'{path} is not aligned with {split}_metadata.csv of the export (row {index})')
            text = record.get('text')
            if not isinstance(text, str):
                raise Refused(f'{path} row {index} has no text field')
            count += 1
            yield text
    if count != len(meta):
        raise Refused(f'{path} has {count} rows, expected {len(meta)}')


def check_fields_alignment(tfidf_run, metas):
    """Đọc lướt cả 3 file fields trước khi ghi gì: RecordId (cả thứ tự) và số dòng phải đúng như export."""
    counts = {}
    for split in SPLITS:
        counts[split] = sum(1 for _ in iter_texts(tfidf_run, split, metas[split]))
    return counts


def _chunks(iterable, size):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def clean_all(tfidf_run, metas, nltk_dir, workers, cleaner=None, chunk=256, cleaner_factory=None):
    """Văn bản sạch (lemma nối bằng khoảng trắng) của 3 split. workers > 1: tiến trình con, số việc đang chờ có giới
    hạn để không giữ cả split trong hàng đợi. cleaner (chạy trong tiến trình) và cleaner_factory (truyền cho tiến
    trình con): chỉ để test."""
    cleaned = {}
    if cleaner is None and workers <= 1:
        cleaner = Cleaner(*load_nltk(nltk_dir))
    pool = None if cleaner is not None else ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                                                initargs=(str(Path(nltk_dir).resolve()),
                                                                          cleaner_factory))
    try:
        for split in SPLITS:
            started, out = time.time(), []
            texts = iter_texts(tfidf_run, split, metas[split])
            if pool is None:
                out = [cleaner.clean(text) for text in texts]
            else:
                pending = deque()
                for block in _chunks(texts, chunk):
                    pending.append(pool.submit(_clean_chunk, block))
                    if len(pending) >= workers * 4:
                        out.extend(pending.popleft().result())
                        if len(out) % (chunk * 200) == 0:
                            print(f'  {split}: {len(out):,} / {len(metas[split]):,} cleaned', flush=True)
                while pending:
                    out.extend(pending.popleft().result())
            cleaned[split] = out
            print(f'  {split}: {len(out):,} emails cleaned in {time.time() - started:.0f} s', flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return cleaned


def text_stats(docs):
    lengths = np.asarray([0 if not d else d.count(' ') + 1 for d in docs], dtype=np.int64)
    return {'rows': int(len(docs)), 'empty': int((lengths == 0).sum()),
            'mean_tokens': float(lengths.mean()) if len(docs) else 0.0,
            'median_tokens': float(np.median(lengths)) if len(docs) else 0.0,
            'rows_with_url_token': int(sum(f' {URL_TOKEN} ' in f' {d} ' for d in docs))}


# ---------------------------------------------------------------------------------------------------------------
# Đặc trưng (bài báo mục 3.4)
# ---------------------------------------------------------------------------------------------------------------

class HashingTfIdf:
    """Đếm token băm vào n_features cột (MurmurHash3 32-bit seed 42, modulo không âm, như Spark ML HashingTF) nhân
    IDF học trên train (log((m + 1) / (df + 1)), 0 khi df < min_doc_freq, như Spark ML IDF)."""

    def __init__(self, n_features=500, min_doc_freq=2, seed=42):
        self.n_features, self.min_doc_freq, self.seed = int(n_features), int(min_doc_freq), int(seed)
        self._buckets = {}
        self.idf = None

    def bucket(self, token):
        index = self._buckets.get(token)
        if index is None:
            from sklearn.utils import murmurhash3_32
            index = self._buckets[token] = int(murmurhash3_32(token, seed=self.seed)) % self.n_features
        return index

    def term_counts(self, docs):
        from scipy.sparse import csr_matrix
        indptr, indices, data = [0], [], []
        for doc in docs:
            if doc:
                columns, counts = np.unique([self.bucket(t) for t in doc.split(' ')], return_counts=True)
                indices.extend(columns.tolist())
                data.extend(counts.tolist())
            indptr.append(len(indices))
        return csr_matrix((np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int64),
                           np.asarray(indptr, dtype=np.int64)), shape=(len(docs), self.n_features))

    def fit(self, counts):
        m = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf = np.where(df >= self.min_doc_freq, np.log((m + 1.0) / (df + 1.0)), 0.0)
        self.document_frequency = df
        return self

    def transform(self, counts):
        from scipy.sparse import csr_matrix, diags
        return csr_matrix(counts @ diags(self.idf))


class TokenCorpus:
    """Iterable chạy lại được cho gensim: token của mỗi văn bản, cắt thành đoạn max_length token."""

    def __init__(self, docs, max_length):
        self.docs, self.max_length = docs, int(max_length)

    def __iter__(self):
        for doc in self.docs:
            if not doc:
                continue
            tokens = doc.split(' ')
            for start in range(0, len(tokens), self.max_length):
                yield tokens[start:start + self.max_length]


def train_word2vec(docs, hp):
    from gensim.models import Word2Vec
    corpus = TokenCorpus(docs, hp['max_sentence_length'])
    model = Word2Vec(vector_size=hp['vector_size'], window=hp['window'], min_count=hp['min_count'], sg=hp['sg'],
                     hs=hp['hs'], negative=hp['negative'], sample=hp['sample'], alpha=hp['alpha'],
                     min_alpha=hp['min_alpha'], seed=hp['seed'], workers=hp['workers'], epochs=hp['epochs'])
    model.build_vocab(corpus)
    model.train(corpus, total_examples=model.corpus_count, epochs=model.epochs)
    return model


def document_vectors(model, docs):
    """Trung bình vector của các token có trong vocab; văn bản không có token nào trong vocab: vector 0."""
    index, vectors = model.wv.key_to_index, model.wv.vectors
    out = np.zeros((len(docs), vectors.shape[1]), dtype=np.float32)
    empty = 0
    for row, doc in enumerate(docs):
        ids = [index[t] for t in doc.split(' ') if t in index] if doc else []
        if ids:
            out[row] = vectors[ids].mean(axis=0)
        else:
            empty += 1
    return out, empty


def load_bert(weights, device):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(str(weights), use_safetensors=True, local_files_only=True)
    return model.to(device).eval()


def pack_tokens(encoded):
    lengths = np.asarray([len(e) for e in encoded], dtype=np.int64)
    ids = np.concatenate(encoded) if encoded else np.zeros(0, dtype=np.int64)
    return {'ids': ids.astype(np.int64), 'offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}


def bert_embed(model, tokens, hp, device, pad_id, label=''):
    """Trung bình embedding lớp cuối theo attention mask (float32), lô sắp theo độ dài; trả về đúng thứ tự dòng."""
    import torch
    lengths = np.diff(tokens['offsets'])
    order = np.argsort(-lengths, kind='stable')
    out = np.empty((len(lengths), model.config.hidden_size), dtype=np.float32)
    use_amp = bool(hp['fp16_autocast']) and device.type == 'cuda'
    started, batches = time.time(), math.ceil(len(order) / hp['batch_size'])
    with torch.inference_mode():
        for batch, start in enumerate(range(0, len(order), hp['batch_size'])):
            indices = order[start:start + hp['batch_size']]
            input_ids, mask = db.make_batch(tokens, indices, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                hidden = model(input_ids=input_ids, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1).to(torch.float32)
            pooled = (hidden.float() * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            out[indices] = pooled.cpu().numpy()
            if (batch + 1) % 500 == 0:
                elapsed = time.time() - started
                print(f'  BERT {label}: batch {batch + 1}/{batches}, about '
                      f'{elapsed / (batch + 1) * (batches - batch - 1) / 60:.0f} min left', flush=True)
    if not np.isfinite(out).all():
        raise RuntimeError(f'non-finite BERT embeddings ({label})')
    return out


def bert_features(weights, cleaned, hp, device):
    """Embedding BERT của 3 split và thống kê token (số dòng bị cắt ở max_length)."""
    import torch
    tokenizer = db.load_tokenizer(weights)
    model = load_bert(weights, device)
    features, stats = {}, {}
    for split in SPLITS:
        started = time.time()
        encoded, truncated = db.encode_texts(tokenizer, cleaned[split], hp['max_length'], hp['char_window'])
        tokens = pack_tokens(encoded)
        del encoded
        lengths = np.diff(tokens['offsets'])
        features[split] = bert_embed(model, tokens, hp, device, tokenizer.pad_token_id, split)
        stats[split] = {'rows': int(len(lengths)), 'truncated': int(truncated.sum()),
                        'truncated_share': float(truncated.mean()) if len(truncated) else 0.0,
                        'mean_tokens': float(lengths.mean()) if len(lengths) else 0.0,
                        'seconds': round(time.time() - started, 1)}
        print(f'  BERT {split}: {stats[split]["rows"]:,} rows, {stats[split]["truncated"]:,} truncated, '
              f'{stats[split]["seconds"]} s', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return features, stats


# ---------------------------------------------------------------------------------------------------------------
# Classifier, chọn trên validation, chấm test (bài báo mục 3.6)
# ---------------------------------------------------------------------------------------------------------------

def build_classifier(name, features, hp):
    """Classifier với siêu tham số của bài báo; NB trên embedding có MinMaxScaler (fit trên train) phía trước."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.tree import DecisionTreeClassifier
    p = hp['classifiers'][name]
    seed = hp['seed']
    if name == 'LR':
        return LogisticRegression(C=np.inf, max_iter=p['max_iter'], solver=p['solver'], random_state=seed)
    if name == 'DT':
        return DecisionTreeClassifier(max_depth=p['max_depth'], criterion=p['criterion'], random_state=seed)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'],
                                      max_features=p['max_features'], bootstrap=p['bootstrap'], random_state=seed,
                                      n_jobs=-1)
    if name == 'GBT':
        return GradientBoostingClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'],
                                          learning_rate=p['learning_rate'], loss=p['loss'], random_state=seed)
    if name == 'NB':
        nb = MultinomialNB(alpha=p['alpha'])
        return nb if features == 'TF-IDF' else make_pipeline(MinMaxScaler(clip=True), nb)
    raise ValueError(f'unknown classifier {name}')


def fit_and_score(features, classifier, X, y_train, hp):
    """Fit trên train, xác suất lớp dương trên validation và test. Trả về (điểm, thông tin fit)."""
    from sklearn.exceptions import ConvergenceWarning
    from evaluate import positive_scores
    model = build_classifier(classifier, features, hp)
    started = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X['train'], y_train)
    fit_seconds = time.time() - started
    scores = {split: positive_scores(model, X[split]) for split in ('validation', 'test')}
    info = {'estimator': type(model).__name__ if classifier != 'NB' or features == 'TF-IDF'
            else 'MinMaxScaler+MultinomialNB',
            'convergence_warnings': sum(issubclass(w.category, ConvergenceWarning) for w in caught),
            'other_warnings': sorted({f'{w.category.__name__}: {w.message}' for w in caught
                                      if not issubclass(w.category, ConvergenceWarning)}),
            'fit_seconds': round(fit_seconds, 1)}
    return scores, info


def validation_row(features, classifier, y, scores, info, min_precision):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from evaluate import classification_metrics, select_threshold
    decision = select_threshold(y, scores, min_precision)
    at_paper = classification_metrics(y, scores, PAPER_THRESHOLD)
    return {'Model': model_name(features, classifier), 'Features': features, 'Classifier': classifier,
            'Estimator': info['estimator'], 'Score': 'positive_class_probability', **decision,
            'average_precision': float(average_precision_score(y, scores)),
            'roc_auc': float(roc_auc_score(y, scores)),
            **{f'{k}@0.5': at_paper[k] for k in ('Precision', 'Recall', 'F1-score', 'FPR', 'FP', 'FN')},
            'convergence_warnings': info['convergence_warnings'], 'fit_seconds': info['fit_seconds']}


def select_combination(validation_rows):
    """evaluate.validation_rank trên 15 dòng validation; hoà thì tổ hợp đứng trước (thứ tự COMBINATIONS)."""
    from evaluate import validation_rank
    best = max(range(len(validation_rows)), key=lambda i: validation_rank(validation_rows[i]))
    return validation_rows[best]['Model']


def test_tables(metas, validation_rows, test_scores, selected):
    """evaluation_results.csv (ngưỡng validation và 0,5) và evaluation_by_source.csv (cả hai ngưỡng)."""
    from evaluate import classification_metrics
    test_meta = metas['test'].reset_index(drop=True)
    y = test_meta.Class.to_numpy(dtype=int)
    groups = [(source, np.asarray(list(idx), dtype=int))
              for source, idx in test_meta.groupby('Source', dropna=False).groups.items()]
    evaluation, by_source = [], []
    for row in validation_rows:
        name = row['Model']
        scores = test_scores[name]
        for rule, threshold in (('validation', row['threshold']), ('0.5', PAPER_THRESHOLD)):
            evaluation.append({'Model': name, 'Features': row['Features'], 'Classifier': row['Classifier'],
                               'Estimator': row['Estimator'], 'Threshold-rule': rule, 'Threshold': float(threshold),
                               **classification_metrics(y, scores, threshold),
                               'Precision-target-met-on-validation': row['precision_target_met'],
                               'Selected-on-validation': name == selected})
            for source, idx in groups:
                by_source.append({'Model': name, 'Threshold-rule': rule, 'Threshold': float(threshold),
                                  'Source': source, 'Count': int(len(idx)),
                                  **classification_metrics(y[idx], scores[idx], threshold)})
    return pd.DataFrame(evaluation), pd.DataFrame(by_source)


def score_frame(meta, scores):
    """RecordId, Source, Class và xác suất lớp dương của từng tổ hợp (thứ tự COMBINATIONS)."""
    frame = meta[['RecordId', 'Source', 'Class']].copy().reset_index(drop=True)
    for name, values in scores.items():
        frame[name] = values
    return frame


def paired_tests(y, groups, primary, arms, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """primary − đối tác cho ROC-AUC, AP, recall, FPR (mỗi arm ở ngưỡng của nó), khoảng 95% từ bootstrap cặp theo cụm
    _group (cùng các lần bốc cho mọi arm, block_ablation.cluster_weights/WeightedArm) và McNemar chính xác
    (block_ablation.mcnemar_exact). arms: {tên: (điểm, ngưỡng)}, có cả primary."""
    from evaluate import classification_metrics
    y = np.asarray(y)
    codes, uniques = pd.factorize(pd.Series(groups))
    clusters = len(uniques)
    weighted = {name: ba.WeightedArm(y, scores, threshold) for name, (scores, threshold) in arms.items()}
    rng = np.random.default_rng(seed)
    draws = {name: {m: np.empty(resamples) for m in ba.PAIRED_METRICS} for name in arms}
    for index in range(resamples):
        weights = ba.cluster_weights(codes, clusters, rng)
        for name in arms:
            values = weighted[name].metrics(weights)
            for metric in ba.PAIRED_METRICS:
                draws[name][metric][index] = values[metric]
    scores, threshold = arms[primary]
    full = classification_metrics(y, scores, threshold)
    correct = (np.asarray(scores) >= threshold) == (y == 1)
    rows = []
    for partner in (name for name in arms if name != primary):
        partner_scores, partner_threshold = arms[partner]
        full_p = classification_metrics(y, partner_scores, partner_threshold)
        correct_p = (np.asarray(partner_scores) >= partner_threshold) == (y == 1)
        model_only = int(np.sum(correct & ~correct_p))
        partner_only = int(np.sum(~correct & correct_p))
        p_value = ba.mcnemar_exact(model_only, partner_only)
        for metric in ba.PAIRED_METRICS:
            deltas = draws[primary][metric] - draws[partner][metric]
            low, high = np.nanpercentile(deltas, [2.5, 97.5])
            rows.append({'Comparison': f'{primary} - {partner}', 'Model': primary, 'Partner': partner,
                         'Metric': metric, 'Model-value': full[metric], 'Partner-value': full_p[metric],
                         'Delta': full[metric] - full_p[metric], 'CI-low': float(low), 'CI-high': float(high),
                         'Model-threshold': float(threshold), 'Partner-threshold': float(partner_threshold),
                         'Bootstrap-resamples': resamples, 'Bootstrap-seed': seed, 'Clusters': clusters,
                         'Disagreements': model_only + partner_only, 'Model-only-correct': model_only,
                         'Partner-only-correct': partner_only, 'McNemar-p': p_value})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào và đối tác
# ---------------------------------------------------------------------------------------------------------------

def check_output(output, inputs):
    """Chỉ thư mục mới hoặc rỗng, không chồng lên đầu vào. Không tạo gì ở đây."""
    output = Path(output)
    try:
        et.refuse_overlapping_output(output, *inputs)
    except iap.ConfigMismatch as exc:
        raise Refused(str(exc)) from None
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise Refused(f'{output} exists and is not empty; use a new --output folder')


def check_metadata(metas):
    for split in SPLITS:
        if metas[split].Class.nunique() != 2:
            raise Refused(f'{split}_metadata.csv does not hold both labels 0 and 1')


def distilbert_partner(run, test_meta):
    """Run 4a hoàn tất, chọn không dùng test; test_scores.csv.gz và evaluation_results.csv khớp outputs_sha256;
    điểm thẳng hàng RecordId/nhãn test của export; TN/FP/FN/TP ở ngưỡng run_config bằng evaluation_results.csv."""
    from evaluate import classification_metrics
    run = Path(run)
    path = run / CONFIG
    if not path.exists():
        raise Refused(f'{path} is missing: not a DistilBERT baseline run')
    state = load_json(path)
    config = state.get('config') or {}
    if state.get('status') != 'complete' or config.get('kind') != 'distilbert_baseline' or \
            state.get('test_used_for_selection') is not False:
        raise Refused(f'{path} is not a complete DistilBERT baseline run selected without test data')
    outputs = state.get('outputs_sha256') or {}
    for name in ('test_scores.csv.gz', 'evaluation_results.csv'):
        file = run / name
        if outputs.get(name) is None or not file.exists() or file_sha256(file) != outputs[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    try:
        threshold = float(state['threshold']['threshold'])
    except (KeyError, TypeError, ValueError):
        raise Refused(f'{path} has no validation threshold') from None
    if not 0.0 <= threshold <= 1.0:
        raise Refused(f'{path} has a validation threshold outside [0, 1]')
    frame = pd.read_csv(run / 'test_scores.csv.gz', dtype={'RecordId': str}, float_precision='round_trip')
    expected = test_meta.reset_index(drop=True)
    if DISTILBERT_MODEL not in frame.columns:
        raise Refused(f'{run}/test_scores.csv.gz has no {DISTILBERT_MODEL} column')
    if len(frame) != len(expected) or not frame.RecordId.equals(expected.RecordId):
        raise Refused(f'{run}/test_scores.csv.gz RecordIds differ from the export test split (order included)')
    if not np.array_equal(frame.Class.to_numpy(dtype=int), expected.Class.to_numpy(dtype=int)):
        raise Refused(f'{run}/test_scores.csv.gz labels differ from the export test labels')
    scores = frame[DISTILBERT_MODEL].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise Refused(f'{run}/test_scores.csv.gz has {DISTILBERT_MODEL} scores outside [0, 1]')
    metrics = classification_metrics(expected.Class.to_numpy(dtype=int), scores, threshold)
    confusion = {k: int(metrics[k]) for k in CONFUSION}
    stored = pd.read_csv(run / 'evaluation_results.csv')
    stored = stored[stored.Model == DISTILBERT_MODEL]
    if len(stored) != 1 or {k: int(stored[k].iat[0]) for k in CONFUSION} != confusion:
        raise Refused(f'DistilBERT test scores at threshold {threshold} give TN/FP/FN/TP {confusion}, which differs '
                      f'from {run}/evaluation_results.csv')
    record = {'path': run.as_posix(), 'run_config_sha256': file_sha256(path), 'threshold': threshold,
              'confusion': confusion, 'selected_epoch': state.get('selected_epoch'),
              'outputs_sha256': {n: outputs[n] for n in ('test_scores.csv.gz', 'evaluation_results.csv')}}
    return {'scores': scores, 'threshold': threshold, 'confusion': confusion}, record


def check_inputs(export, tfidf_run, iap_run, distilbert_run, resources, pins):
    """Mọi phép kiểm đầu vào trước khi ghi bất kỳ file nào (exit 2 nếu sai)."""
    print('Checking pinned resources', flush=True)
    resource_hashes = dlb.verify_resources(resources, pins)
    print(f'Checking export {export}', flush=True)
    export_hashes = iap.check_export(export)
    metas = iap.load_metadata(export)
    check_metadata(metas)
    groups = db.load_test_groups(export, metas['test'])
    print(f'Checking 1b fields {tfidf_run}', flush=True)
    tfidf = et.check_tfidf_static(tfidf_run, export_hashes)
    field_rows = check_fields_alignment(tfidf_run, metas)
    print(f'Checking IAP run {iap_run}', flush=True)
    iap_manifest = et.check_iap_static(iap_run)
    if IAP_MODEL not in iap_manifest['models']:
        raise Refused(f'{iap_run} has no {IAP_MODEL} model in its run manifest')
    iap_arm, reason = db.iap_partner(iap_run, iap_manifest, metas['test'])
    if iap_arm is None:
        raise Refused(reason)
    print(f'  IAP {IAP_MODEL}: TN/FP/FN/TP {list(iap_arm["confusion"].values())} match evaluation_results.csv',
          flush=True)
    print(f'Checking DistilBERT run {distilbert_run}', flush=True)
    distil_arm, distil_record = distilbert_partner(distilbert_run, metas['test'])
    print(f'  DistilBERT: TN/FP/FN/TP {list(distil_arm["confusion"].values())} match evaluation_results.csv',
          flush=True)
    iap_record = {'path': Path(iap_run).as_posix(), 'pins': et.iap_pins(iap_run),
                  'artifacts_sha256': iap_manifest['artifacts'], 'partner_model': IAP_MODEL,
                  'partner_threshold': iap_arm['threshold'], 'confusion': iap_arm['confusion']}
    tfidf_record = {'path': Path(tfidf_run).as_posix(), 'pins': et.tfidf_pins(tfidf_run),
                    'fields_sha256': tfidf['fields_sha256'], 'field_rows': field_rows}
    return {'export_hashes': export_hashes, 'metas': metas, 'groups': groups, 'resource_hashes': resource_hashes,
            'iap': iap_arm, 'iap_record': iap_record, 'distilbert': distil_arm, 'distilbert_record': distil_record,
            'tfidf_record': tfidf_record}


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def run(output, export=DEFAULT_EXPORT, tfidf_run=DEFAULT_TFIDF_RUN, iap_run=DEFAULT_IAP_RUN,
        distilbert_run=DEFAULT_DISTILBERT_RUN, resources=DEFAULT_RESOURCES, workers=1, allow_cpu=False,
        hparams=None, pins=None, cleaner=None, resamples=ba.BOOTSTRAP_RESAMPLES):
    """Chạy toàn bộ. Trả về mã thoát: 0 xong, 2 từ chối (không ghi gì). hparams/pins/cleaner/resamples chỉ để test."""
    import torch
    import train as train_module
    started = time.time()
    output, resources = Path(output), Path(resources)
    hp = json.loads(json.dumps(HYPERPARAMETERS))
    for key, value in (hparams or {}).items():  # ghi đè từng nhánh (test dùng mô hình tí hon)
        hp[key] = {**hp[key], **value} if isinstance(value, dict) and isinstance(hp.get(key), dict) else value
    pins = dlb.default_pins() if pins is None else pins
    claimed = False
    try:
        check_output(output, (export, tfidf_run, iap_run, distilbert_run, resources))
        device = db.pick_device(allow_cpu)
        inputs = check_inputs(export, tfidf_run, iap_run, distilbert_run, resources, pins)
        metas = inputs['metas']
        precision = train_module.MIN_VALIDATION_PRECISION
        config = {
            'kind': KIND, 'version': VERSION, 'paper': PAPER,
            'export': {'path': Path(export).as_posix(), 'sha256': inputs['export_hashes'],
                       'rows': {s: int(len(metas[s])) for s in SPLITS},
                       'test_clusters': int(pd.Series(inputs['groups']).nunique())},
            'tfidf_run': inputs['tfidf_record'], 'iap_run': inputs['iap_record'],
            'distilbert_run': inputs['distilbert_record'],
            'resources': {'path': resources.as_posix(), **dlb.pins_record(pins), 'verified_sha256':
                          inputs['resource_hashes']},
            'hyperparameters': hp, 'precision_target': float(precision), 'bootstrap': {**BOOTSTRAP,
                                                                                       'resamples': int(resamples)},
            'combinations': [model_name(f, c) for f, c in COMBINATIONS],
            'device': device, 'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'code_sha256': code_hashes(), 'libraries': library_versions()}
        config = json.loads(json.dumps(config))
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': git_commit(), 'workers': int(workers), 'deviations': DEVIATIONS,
                                    'test_used_for_selection': False})
        timings = {}
        labels = {split: metas[split].Class.to_numpy(dtype=np.int64) for split in SPLITS}

        print(f'Stage 1: clean the body text ({workers} worker(s))', flush=True)
        t0 = time.time()
        cleaned = clean_all(tfidf_run, metas, resources / dlb.NLTK_FOLDER, workers, cleaner=cleaner)
        stats = {'text': {split: text_stats(cleaned[split]) for split in SPLITS}}
        timings['clean'] = round(time.time() - t0, 1)

        print('Stage 2: features (TF-IDF, Word2Vec, BERT)', flush=True)
        features = {}
        t0 = time.time()
        tfidf = HashingTfIdf(hp['tfidf']['n_features'], hp['tfidf']['min_doc_freq'], hp['seed'])
        counts = {split: tfidf.term_counts(cleaned[split]) for split in SPLITS}
        tfidf.fit(counts['train'])
        features['TF-IDF'] = {split: tfidf.transform(counts[split]) for split in SPLITS}
        del counts
        stats['tfidf'] = {'columns_with_idf_zero': int((tfidf.idf == 0).sum()),
                          'empty_rows': {s: int((features['TF-IDF'][s].getnnz(axis=1) == 0).sum()) for s in SPLITS}}
        timings['tfidf'] = round(time.time() - t0, 1)
        print(f'  TF-IDF: {hp["tfidf"]["n_features"]} columns, {timings["tfidf"]} s', flush=True)

        t0 = time.time()
        w2v = train_word2vec(cleaned['train'], hp['word2vec'])
        features['Word2Vec'], empty = {}, {}
        for split in SPLITS:
            features['Word2Vec'][split], empty[split] = document_vectors(w2v, cleaned[split])
        stats['word2vec'] = {'vocabulary': int(len(w2v.wv.key_to_index)), 'corpus_sentences': int(w2v.corpus_count),
                             'corpus_words': int(w2v.corpus_total_words), 'zero_vector_rows': empty}
        del w2v
        timings['word2vec'] = round(time.time() - t0, 1)
        print(f'  Word2Vec: vocabulary {stats["word2vec"]["vocabulary"]:,}, {timings["word2vec"]} s', flush=True)

        t0 = time.time()
        features['BERT'], stats['bert'] = bert_features(resources / dlb.BERT_FOLDER, cleaned, hp['bert'],
                                                        torch.device(device['type']))
        timings['bert'] = round(time.time() - t0, 1)
        del cleaned
        save_state(output, stats=stats, timings=timings)

        print('Stage 3: 15 combinations, threshold on validation, test scored once', flush=True)
        validation_rows, validation_scores, test_scores, fit_info = [], {}, {}, {}
        t0 = time.time()
        for features_name, classifier in COMBINATIONS:
            name = model_name(features_name, classifier)
            scores, info = fit_and_score(features_name, classifier, features[features_name], labels['train'], hp)
            row = validation_row(features_name, classifier, labels['validation'], scores['validation'], info,
                                 precision)
            validation_rows.append(row)
            validation_scores[name] = scores['validation']
            test_scores[name] = scores['test']
            fit_info[name] = info
            print(f'  {name}: validation AP {row["average_precision"]:.4f}, recall {row["recall"]:.4f} at '
                  f'threshold {row["threshold"]:.4g} (target met {row["precision_target_met"]}), '
                  f'fit {info["fit_seconds"]} s', flush=True)
        timings['classifiers'] = round(time.time() - t0, 1)
        del features
        selected = select_combination(validation_rows)
        for row in validation_rows:
            row['Selected-on-validation'] = row['Model'] == selected
        selected_row = next(r for r in validation_rows if r['Model'] == selected)
        print(f'Selected on validation: {selected} (threshold {selected_row["threshold"]:.6g})', flush=True)
        evaluation, by_source = test_tables(metas, validation_rows, test_scores, selected)
        scores_frame = score_frame(metas['test'], test_scores)

        print('Stage 4: paired tests against IAP MLP and DistilBERT on the same test rows', flush=True)
        arms = {selected: (test_scores[selected], selected_row['threshold']),
                'IAP MLP': (inputs['iap']['scores'], inputs['iap']['threshold']),
                'DistilBERT': (inputs['distilbert']['scores'], inputs['distilbert']['threshold'])}
        tests = paired_tests(labels['test'], inputs['groups'], selected, arms, resamples=int(resamples))

        save_csv(output / 'validation_results.csv', pd.DataFrame(validation_rows))
        save_csv(output / 'evaluation_results.csv', evaluation)
        save_csv(output / 'evaluation_by_source.csv', by_source)
        save_csv(output / 'paired_tests.csv', tests)
        save_csv_gz(output / 'validation_scores.csv.gz', score_frame(metas['validation'], validation_scores))
        save_csv_gz(output / 'test_scores.csv.gz', scores_frame)
        written = ('validation_results.csv', 'evaluation_results.csv', 'evaluation_by_source.csv', 'paired_tests.csv',
                   'validation_scores.csv.gz', 'test_scores.csv.gz')
        code_now = code_hashes()
        save_state(output, status='complete', selected_model=selected,
                   selected_threshold={k: selected_row[k] for k in ('threshold', 'precision', 'recall', 'f2',
                                                                    'precision_target', 'precision_target_met')},
                   fits=fit_info, timings=timings, finished=time.ctime(), seconds=round(time.time() - started, 1),
                   outputs_sha256={name: file_sha256(output / name) for name in written},
                   code_changed_during_run=sorted(f for f, h in code_now.items() if h != config['code_sha256'][f]))
        shown = evaluation[evaluation.Model == selected][['Model', 'Threshold-rule', 'Precision', 'Recall', 'FPR',
                                                          'ROC-AUC', 'Threshold']]
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(shown.to_string(index=False), flush=True)
            print(tests[['Partner', 'Metric', 'Model-value', 'Partner-value', 'Delta', 'CI-low', 'CI-high',
                         'McNemar-p']].to_string(index=False), flush=True)
        print(f'Done: {output}', flush=True)
        return 0
    except REFUSALS as exc:
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        if claimed:
            save_state(output, status='refused', refusal=str(exc))
        return 2
    except BaseException as exc:
        if claimed:
            try:
                save_state(output, status='failed', error=repr(exc), traceback=traceback.format_exc())
            except Exception:
                pass
        raise


def save_state(output, **values):
    path = Path(output) / CONFIG
    state = load_json(path)
    state.update(values)
    save_json(path, state)
    return state


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Baseline Bountakas et al. (ARES 2021): TF-IDF/Word2Vec/BERT × '
                                                 'LR/DT/RF/GBT/NB trên split v6, so với MLP IAP và DistilBERT '
                                                 '(xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_bountakas')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run E-PhishGen 1b (fields)')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP (MLP để so sánh)')
    parser.add_argument('--distilbert-run', type=Path, default=DEFAULT_DISTILBERT_RUN, help='Run 4a (chỉ đọc)')
    parser.add_argument('--resources', type=Path, default=DEFAULT_RESOURCES,
                        help='Thư mục của download_bountakas_resources.py (bert-base-cased/, nltk_data/)')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Export v6 (metadata, _group)')
    parser.add_argument('--workers', type=iap.positive_int, default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                        help='Số tiến trình tiền xử lý (không đổi kết quả)')
    parser.add_argument('--allow-cpu', action='store_true', help='Cho phép chạy CPU khi không có CUDA (chỉ cho test)')
    args = parser.parse_args(argv)
    # Word2Vec của gensim khởi tạo vector bằng hash() của Python: chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()  # cảnh báo trọng số MLM/NSP không dùng là dự kiến
    return run(args.output, args.export, args.tfidf_run, args.iap_run, args.distilbert_run, args.resources,
               workers=args.workers, allow_cpu=args.allow_cpu)


if __name__ == '__main__':
    sys.exit(main())
