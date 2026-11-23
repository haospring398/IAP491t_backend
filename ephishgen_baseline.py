"""Bộ phát hiện TF-IDF × {LR, NB, RF, SVM, MLP} của E-PhishGen, viết lại theo notebook công bố.

Nguồn: Pajola et al., "E-PhishGen: Unlocking Novel Research in Phishing Email Detection",
ACM AISec '25 (arXiv 2509.01791v2), notebook Models/ML_5seed.ipynb của github.com/pajola/e-phishGen
tại commit 3ff53fb2ddeb09594b383406315d2ca47464c4e6. Repo upstream không có LICENSE nên đây là bản
viết lại theo mô tả hành vi (không chép mã nguồn): cùng bước làm sạch text, 6 feature số, bộ lọc
dòng/dataset, hai biến thể ColumnTransformer và siêu tham số của load_models(seed).

Module này dùng chung cho replicate_ephishgen.py (tái lập trên dataset của tác giả) và cho bản port
sang split của IAP (hoãn lại, xem deferred-work.md). Không đọc dữ liệu IAP.

nltk (PorterStemmer) là phụ thuộc tạm thời, cố ý không khai báo trong requirements.txt (file đó phải
giữ nguyên byte như upstream); thiếu nltk thì require_nltk() báo lỗi rõ ràng.
"""
import re
from functools import lru_cache

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

UPSTREAM_REPO = 'https://github.com/pajola/e-phishGen'
UPSTREAM_COMMIT = '3ff53fb2ddeb09594b383406315d2ca47464c4e6'
PAPER = 'Pajola et al., E-PhishGen, ACM AISec 2025, arXiv:2509.01791v2'

SEEDS = (7, 28, 42, 95, 450)
TEST_SIZE = 0.3
NUMERIC_COLUMNS = ('subject_length', 'text_length', 'num_exclamations', 'num_uppercase_words',
                   'num_urls', 'num_special_chars')
TEXT_COLUMNS = ('subject_clean', 'text_clean')
FEATURE_COLUMNS = TEXT_COLUMNS + NUMERIC_COLUMNS
# Khoá ngắn dùng trong file kết quả -> tên trong notebook / tên trong bảng 2 của bài báo.
MODELS = ('LR', 'NB', 'RF', 'SVM', 'MLP')
NOTEBOOK_MODEL_NAMES = {'LR': 'Logistic Regression', 'NB': 'Naive Bayes', 'RF': 'Random Forest',
                        'SVM': 'Support Vector Machine', 'MLP': 'Neural Network'}
PAPER_MODEL_NAMES = {'LR': 'Logistic Regression', 'NB': 'Naive Bayes', 'RF': 'Random Forest',
                     'SVM': 'Support Vector Machine', 'MLP': 'Multi-Layer Perceptron'}
# Ngưỡng nhận dataset của notebook.
MIN_ROWS = 100
MIN_PER_CLASS = 20

URL_PATTERN = re.compile(r'http\S+|www\S+')
NON_LETTER = re.compile(r'[^a-z\s]')
URL_COUNT_PATTERN = re.compile(r'http[s]?://')
SPECIAL_PATTERN = re.compile(r'[#$%^&*]')

NLTK_MESSAGE = ('nltk is required for the E-PhishGen replication (PorterStemmer). It is a temporary dependency '
                'deliberately left out of requirements.txt; install it into .venv with '
                '".venv/Scripts/python.exe -m pip install nltk".')


def require_nltk():
    """Trả về PorterStemmer; thiếu nltk thì RuntimeError nêu rõ đây là phụ thuộc tạm thời."""
    try:
        from nltk.stem import PorterStemmer
    except ImportError as exc:
        raise RuntimeError(NLTK_MESSAGE) from exc
    return PorterStemmer


@lru_cache(maxsize=1)
def _stemmer():
    return require_nltk()()


@lru_cache(maxsize=None)
def _stem(word):
    # Porter stem chỉ phụ thuộc vào từ, nên nhớ kết quả không làm đổi đầu ra (chỉ nhanh hơn rất nhiều).
    return _stemmer().stem(word)


def clean_text(text, use_stemming=True):
    """Chữ thường, bỏ URL (http..., www...), chỉ giữ a-z và khoảng trắng, bỏ stop word của sklearn,
    rồi Porter stem từng từ; nối lại bằng một dấu cách."""
    text = NON_LETTER.sub('', URL_PATTERN.sub('', str(text).lower()))
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    if use_stemming:
        words = [_stem(w) for w in words]
    return ' '.join(words)


def numeric_features(subject, text):
    """6 feature số của notebook, tính từ subject/text thô (chưa làm sạch)."""
    return {
        'subject_length': len(subject),
        'text_length': len(text),
        'num_exclamations': text.count('!'),
        'num_uppercase_words': sum(1 for w in text.split() if w.isupper() and len(w) > 1),
        'num_urls': len(URL_COUNT_PATTERN.findall(text)),
        'num_special_chars': len(SPECIAL_PATTERN.findall(text)),
    }


def _non_empty_str(value):
    return isinstance(value, str) and value.strip() != ''


def prepare_dataset(frame):
    """Áp dụng đúng chuỗi lọc của notebook rồi tính lại feature từ subject/text thô.

    Trả về (frame, info): frame có cột label (int), subject, text và FEATURE_COLUMNS, đánh index lại
    từ 0 như notebook; info ghi số dòng sau từng bước và lý do bị loại (accepted=False)."""
    missing = [c for c in ('subject', 'text', 'label') if c not in frame.columns]
    if missing:
        raise ValueError(f'dataset lacks required columns {missing}')
    info = {'rows_read': int(len(frame))}
    frame = frame.copy()
    frame['label'] = pd.to_numeric(frame['label'], errors='coerce')
    frame = frame.dropna(subset=['label']).copy()
    frame['label'] = frame['label'].astype(int)
    info['rows_numeric_label'] = int(len(frame))
    keep = frame['subject'].apply(_non_empty_str) & frame['text'].apply(_non_empty_str)
    frame = frame[keep]
    info['rows_non_empty'] = int(len(frame))
    frame = frame.drop_duplicates(subset=['subject', 'text']).reset_index(drop=True)
    info['duplicates_removed'] = info['rows_non_empty'] - int(len(frame))
    info['rows'] = int(len(frame))
    numeric = pd.DataFrame([numeric_features(s, t) for s, t in zip(frame['subject'], frame['text'])],
                           columns=list(NUMERIC_COLUMNS), index=frame.index)
    for column in NUMERIC_COLUMNS:
        frame[column] = numeric[column].astype(int)
    frame['subject_clean'] = [clean_text(s) for s in frame['subject']]
    frame['text_clean'] = [clean_text(t) for t in frame['text']]
    counts = frame['label'].value_counts()
    info['label_counts'] = {str(k): int(v) for k, v in sorted(counts.items())}
    reasons = []
    if not (0 in counts.index and 1 in counts.index):
        reasons.append('missing class 0 or 1')
    if len(frame) < MIN_ROWS:
        reasons.append('not enough rows')
    if counts.get(0, 0) < MIN_PER_CLASS or counts.get(1, 0) < MIN_PER_CLASS:
        reasons.append('imbalanced classes')
    info['accepted'] = not reasons
    info['skip_reasons'] = reasons
    return frame, info


def load_models(seed, rf_n_jobs=-2):
    """5 classifier với siêu tham số của notebook. rf_n_jobs chỉ đổi số luồng của Random Forest
    (notebook dùng -2); kết quả RF không phụ thuộc số luồng khi random_state cố định."""
    return {
        'LR': LogisticRegression(C=0.05, penalty='l2', class_weight='balanced', solver='liblinear',
                                 max_iter=1000, random_state=seed),
        'NB': MultinomialNB(alpha=0.1),
        'RF': RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, max_features='sqrt',
                                     class_weight='balanced', n_jobs=rf_n_jobs, random_state=seed),
        'SVM': SVC(kernel='linear', C=0.05, class_weight='balanced', random_state=seed),
        'MLP': MLPClassifier(hidden_layer_sizes=(80,), activation='relu', alpha=0.0005, early_stopping=True,
                             learning_rate_init=0.001, learning_rate='adaptive', max_iter=1000, random_state=seed),
    }


def _tfidf(max_features, norm):
    return TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=0.01, max_df=0.9,
                           sublinear_tf=True, stop_words=None, norm=norm, lowercase=True, strip_accents='unicode')


def build_transformer(model):
    """NB: chỉ TF-IDF của subject (2000) và text (5000), norm=None, không feature số (MultinomialNB cần giá
    trị không âm). Model khác: TF-IDF norm l2 + StandardScaler trên 6 feature số."""
    if isinstance(model, MultinomialNB):
        return ColumnTransformer([('subject_tfidf', _tfidf(2000, None), 'subject_clean'),
                                  ('text_tfidf', _tfidf(5000, None), 'text_clean')])
    return ColumnTransformer([('subject_tfidf', _tfidf(2000, 'l2'), 'subject_clean'),
                              ('text_tfidf', _tfidf(5000, 'l2'), 'text_clean'),
                              ('numerical', StandardScaler(), list(NUMERIC_COLUMNS))])


def build_pipeline(model):
    return Pipeline([('features', build_transformer(model)), ('clf', model)])
