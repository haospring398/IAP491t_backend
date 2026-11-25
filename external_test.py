"""Chấm bộ phát hiện IAP và E-PhishGen đã đóng băng trên E-PhishLLM (email do LLM viết, dữ liệu ngoài).

Pha 3a của kế hoạch benchmark (spec _bmad-output/implementation-artifacts/spec-ephishllm-external-test.md). Dữ liệu
ngoài không bao giờ vào train, chọn ngưỡng hay chọn model:

- IAP: run runs/2026-11-08_baseline_v6_local (Doc2Vec + 134 feature), cả 9 classifier ở ngưỡng trong run_manifest;
  MLP (model chọn trên validation) là chính.
- E-PhishGen: 5 bộ phát hiện TF-IDF của bước 1b (ephishgen_iap.py), fit lại đúng như 1b trên fields_train của run
  1b; điểm test phải khớp runs/2026-11-24_ephishgen_tfidf/test_scores.csv.gz trong 1e-6. Ngưỡng đọc từ
  validation_results.csv của 1b; MLP là chính.

    .venv311/Scripts/python.exe external_test.py --data external/ephishllm/ephishLLM.json \
        --export runs/2026-11-08_features_v6 --iap-run runs/2026-11-08_baseline_v6_local \
        --tfidf-run runs/2026-11-24_ephishgen_tfidf --output runs/<YYYY-MM-DD>_external_test/ephishllm [--workers 4]

Mỗi email thành một .eml tối thiểu (gói email của stdlib), hai bộ phát hiện đọc cùng byte. Biến thể placeholder:
strip (chính: xoá token <<...>> 1–40 ký tự, chỉ có ở phishing) và link_url (chẩn đoán: token kiểu link ở cả hai lớp
thành https://example.com/); biến thể header: bare (chính: Subject, MIME-Version, Content-Type) và envelope (chẩn
đoán: thêm From/To/Date cố định). Email trùng với dữ liệu IAP (khoá dedup, shingle 8 token chứa ≥ 0,8) hoặc trùng
nhau bị loại trước khi chấm (excluded.csv).

Năm bước, chạy tiếp ở mức bước khi run_config.json khớp hoàn toàn: prepare, checks (tái lập IAP), ephishgen (fit lại,
kiểm tái lập, rồi mới chấm dữ liệu ngoài), iap, metrics. Kiểm tái lập sai thì thoát mã 2 trước khi ghi bất kỳ điểm
nào của dữ liệu ngoài. Chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình) với .venv311.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import unicodedata
import warnings
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import download_ephishllm as dl
import ephishgen_baseline as eb
import ephishgen_iap as iap

BASE_DIR = Path(__file__).resolve().parent
CODE_FILES = ('external_test.py', 'ephishgen_iap.py', 'ephishgen_baseline.py', 'evaluate.py', 'preprocess.py',
              'pipeline_cache.py', 'train.py', 'load_data.py', 'replicate_ephishgen.py', 'download_ephishllm.py')
DEFINITION_VERSION = 2  # Tăng khi đổi cách dựng email/loại trùng/chấm: thư mục cũ không còn cùng cấu hình.
DATASET = 'ephishllm'
DEFAULT_DATA = Path('external/ephishllm/ephishLLM.json')
DEFAULT_EXPORT = Path('runs/2026-11-08_features_v6')
DEFAULT_IAP_RUN = Path('runs/2026-11-08_baseline_v6_local')
DEFAULT_TFIDF_RUN = Path('runs/2026-11-24_ephishgen_tfidf')
SPLITS = iap.SPLITS
DETECTORS = ('IAP', 'EPhishGen')
EPHISHGEN_PRIMARY = 'MLP'

# Biến thể email. strip/bare là chính; link_url/envelope chỉ để chẩn đoán.
PLACEHOLDERS = ('strip', 'link_url')
HEADERS = ('bare', 'envelope')
VARIANTS = tuple((p, h) for p in PLACEHOLDERS for h in HEADERS)
PRIMARY_VARIANT = ('strip', 'bare')
ANGLE_TOKEN = re.compile(r'<<([^<>\r\n]{1,40})>>')
ANGLE_LINK = re.compile(r'link|url|https?|www', re.I)
SQUARE_TOKEN = re.compile(r'\[([^\[\]\r\n]{1,40})\]')
SQUARE_LINK = re.compile(r"(?:[a-z'’ -]+ )?(?:url|link|hyperlink)s?", re.I)
LINK_URL = 'https://example.com/'
ENVELOPE_HEADERS = (('From', 'Sender <sender@example.com>'), ('To', 'Recipient <recipient@example.org>'),
                    ('Date', 'Mon, 02 Jun 2025 09:00:00 +0000'))

# Loại trùng với IAP: shingle 8 token; cách chuẩn hoá định nghĩa ở near_tokens (chuyển từ một phép kiểm scratch
# trước đó), hash bằng hashlib để tất định.
SHINGLE = 8
NEAR_THRESHOLD = 0.8
URL_IN_TEXT = re.compile(r'(https?://\S+|www\.\S+)', re.I)

# Kiểm tái lập trước khi chấm dữ liệu ngoài.
REPRO_SAMPLE = 200
REPRO_SEED = 42
REPRO_ATOL = 1e-5
EPHISHGEN_ATOL = 1e-6

SLICES = ('all', 'en', 'non_en', 'it', 'de', 'other')
WILSON_Z = 1.959963984540054  # phân vị 97,5% của phân phối chuẩn

STAGES = ('prepare', 'checks', 'ephishgen', 'iap', 'metrics')
STAGE_FILES = {'prepare': ('emails.zip', 'rows.csv', 'excluded.csv'),
               'checks': ('reproduction_iap_features.csv', 'reproduction_iap_confusion.csv'),
               'ephishgen': ('reproduction_ephishgen.csv', 'scores_ephishgen.npz'),
               'iap': ('scores_iap.npz',),
               'metrics': ('scores.csv.gz', 'results.csv', 'results_primary.csv')}
MISMATCH_FILE = 'reproduction_mismatch.csv'
DEVIATIONS = [
    'External data only: E-PhishLLM (pajola/e-phishGen 3ff53fb, ephishLLM.json) never enters training, threshold '
    'selection or model selection. IAP thresholds are the run_manifest values; E-PhishGen thresholds are the 1b '
    'validation_results.csv values.',
    'Each JSON email becomes one minimal .eml built with the stdlib email package (compat32): Subject (RFC 2047 '
    'encoded when non-ASCII, line breaks collapsed to one space), MIME-Version, Content-Type text/plain utf-8 and the '
    'UTF-8 body as 8-bit bytes. Both detectors read the same bytes; E-PhishGen gets subject/body through '
    'ephishgen_iap.extract_fields.',
    'Header variant bare (primary) has no From/To/Date, which pushes IAP header features out of the training '
    'distribution; envelope (diagnostic) adds a constant From/To/Date on example.com/example.org to measure that cost. '
    'E-PhishGen fields are verified identical across header variants.',
    'Placeholder variant strip (primary) deletes every <<...>> token of 1-40 characters (they occur only in phishing); '
    '[...] placeholders are kept because they occur in both classes. link_url (diagnostic) replaces link-like <<...>> '
    'and [URL]-style tokens in both classes with https://example.com/ and then strips the remaining <<...>> tokens; '
    'it reintroduces a class-correlated signal.',
    'Rows overlapping the IAP export (exact preprocess.compute_dedup_key of any variant, or 8-token shingle containment '
    '>= 0.8 of the strip variant in one exported text) and internal duplicates (all four variant keys equal; the first '
    'is kept) are removed before scoring and listed in excluded.csv. Emails with fewer than 8 tokens are kept and '
    'counted as near_check_skipped.',
    'The E-PhishGen authors report F1 0-0.73 for their trained detectors on this set while zero-shot LLMs mostly '
    'exceed 0.8: the dataset favours LLM-style detectors and is not a general robustness score.',
    'IAP scores depend on the Python hash seed: gensim seeds each inferred Doc2Vec vector with Python hash(), and the '
    'IAP run was trained without a recorded PYTHONHASHSEED, so its Doc2Vec columns cannot be reproduced exactly. '
    'External IAP scores come from PYTHONHASHSEED=0 only; no seed spread is measured on E-PhishLLM. The IAP '
    'reproduction check therefore gates the 134 scaled engineered columns (atol 1e-5) and identical primary-model '
    '(MLP) labels on the 200 re-extracted test emails, and only records the Doc2Vec difference, every classifier '
    'score difference and the other classifiers label flips (decision of 2026-11-25).',
]


class ConfigMismatch(iap.ConfigMismatch):
    """Đầu vào không khớp hash/cấu trúc mong đợi, hoặc thư mục output thuộc cấu hình khác."""


class ReproductionFailed(RuntimeError):
    """Một phép kiểm tái lập IAP hoặc E-PhishGen lệch quá dung sai; không được chấm dữ liệu ngoài."""


file_sha256 = iap.file_sha256
save_json = iap.save_json
save_csv = iap.save_csv


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def loaded_code():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def library_versions():
    import gensim
    import magika
    import tldextract
    import xgboost
    return {**iap.library_versions(), 'gensim': gensim.__version__, 'xgboost': xgboost.__version__,
            'magika': magika.__version__, 'tldextract': tldextract.__version__}


def git_state():
    def git(*args):
        result = subprocess.run(['git', *args], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit, changed = git('rev-parse', 'HEAD'), git('status', '--porcelain', '--', *CODE_FILES)
    except Exception:  # không có git: chỉ mất thông tin
        commit = changed = None
    return {'git_commit': commit, 'git_code_dirty': None if changed is None else bool(changed)}


# ---------------------------------------------------------------------------------------------------------------
# Dữ liệu ngoài
# ---------------------------------------------------------------------------------------------------------------

def load_records(path):
    """Kiểm kích thước + SHA-256 đã ghim (download_ephishllm) rồi đọc file chỉ như JSON. Trả về list dict đã kiểm."""
    data = Path(path).read_bytes()  # đọc một lần: byte được parse chính là byte đã kiểm hash
    if len(data) != dl.SIZE:
        raise ConfigMismatch(f'data file {path} has {len(data)} bytes, expected {dl.SIZE}')
    digest = hashlib.sha256(data).hexdigest()
    if digest != dl.SHA256:
        raise ConfigMismatch(f'data file {path}: SHA-256 {digest} != pinned {dl.SHA256}')
    records = json.loads(data.decode('utf-8'))
    if not isinstance(records, list) or not records:
        raise ConfigMismatch(f'{path} is not a non-empty JSON list')
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) for k in ('Subject', 'Body',
                                                                                              'Language')):
            raise ConfigMismatch(f'{path}: record {index} lacks string Subject/Body/Language')
        if type(record.get('type')) is not int or record['type'] not in (0, 1):
            raise ConfigMismatch(f'{path}: record {index} has type {record.get("type")!r}, expected 0 or 1')
    return records


def language_slice(language):
    """en, it, de hoặc other (mọi ngôn ngữ khác)."""
    language = str(language).strip().lower()
    return language if language in ('en', 'it', 'de') else 'other'


def slice_mask(slices, name):
    slices = np.asarray(slices)
    if name == 'all':
        return np.ones(len(slices), dtype=bool)
    if name == 'non_en':
        return slices != 'en'
    return slices == name


# ---------------------------------------------------------------------------------------------------------------
# Biến thể và .eml
# ---------------------------------------------------------------------------------------------------------------

def strip_placeholders(text):
    """Xoá mọi token <<...>> dài 1–40 ký tự; [...] giữ nguyên."""
    return ANGLE_TOKEN.sub('', text)


def is_link_angle(content):
    return bool(ANGLE_LINK.search(content))


def is_link_square(content):
    return bool(SQUARE_LINK.fullmatch(content.strip()))


def link_url_placeholders(text):
    """Token kiểu link (<<link>>, [URL], [Insert URL]...) ở cả hai lớp thành một URL cố định, rồi xoá các <<...>>
    còn lại."""
    text = SQUARE_TOKEN.sub(lambda m: LINK_URL if is_link_square(m.group(1)) else m.group(0), text)
    return ANGLE_TOKEN.sub(lambda m: LINK_URL if is_link_angle(m.group(1)) else '', text)


PLACEHOLDER_FUNCTIONS = {'strip': strip_placeholders, 'link_url': link_url_placeholders}


def apply_placeholder(variant, subject, body):
    function = PLACEHOLDER_FUNCTIONS[variant]
    return function(subject), function(body)


def build_eml(subject, body, header):
    """Một .eml tối thiểu: bare = Subject, MIME-Version, Content-Type; envelope thêm From/To/Date cố định.
    Subject mã hoá RFC 2047 khi không phải ASCII và không bao giờ bị gập dòng; body UTF-8 8-bit."""
    import email.generator
    import email.message
    import email.policy
    from email.header import Header
    if header not in HEADERS:
        raise ValueError(f'unknown header variant {header!r}')
    subject = re.sub(r'\s*[\r\n]+\s*', ' ', subject).strip()  # xuống dòng trong Subject sẽ phá khối header
    msg = email.message.Message()
    if header == 'envelope':
        for name, value in ENVELOPE_HEADERS:
            msg[name] = value
    msg['Subject'] = subject if subject.isascii() else Header(subject, 'utf-8')
    msg['MIME-Version'] = '1.0'
    msg['Content-Type'] = 'text/plain; charset="utf-8"'
    # Payload 8-bit như parser bytes của stdlib lưu (surrogateescape): generator ghi lại đúng byte UTF-8.
    msg.set_payload(body.encode('utf-8', 'surrogatepass').decode('ascii', 'surrogateescape'))
    buffer = io.BytesIO()
    email.generator.BytesGenerator(buffer, mangle_from_=False, maxheaderlen=0,
                                   policy=email.policy.compat32.clone(linesep='\n')).flatten(msg)
    return buffer.getvalue()


def member_name(row, placeholder, header):
    return f'{int(row):05d}_{placeholder}_{header}.eml'


def write_emails_zip(path, emails):
    """emails: {(row, placeholder, header): bytes}; zip tất định (ngày cố định, thứ tự theo tên)."""
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    with zipfile.ZipFile(tmp, 'w') as archive:
        for (row, placeholder, header), data in sorted(emails.items()):
            info = zipfile.ZipInfo(member_name(row, placeholder, header), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    os.replace(tmp, path)


def read_emails(path, rows):
    """{(row, placeholder, header): bytes} của các dòng cần, đọc từ emails.zip của chính run này."""
    with zipfile.ZipFile(path) as archive:
        return {(row, p, h): archive.read(member_name(row, p, h)) for row in rows for p, h in VARIANTS}


# ---------------------------------------------------------------------------------------------------------------
# Loại trùng với IAP và trùng nội bộ
# ---------------------------------------------------------------------------------------------------------------

def _stopwords():
    from preprocess import _english_stopwords
    return set(_english_stopwords())


def near_tokens(text, stopwords=None):
    """Định nghĩa chuẩn hoá cho kiểm near: URL -> urltoken, NFKC, chữ thường, bỏ dấu câu, token ≥ 2 ký tự, bỏ stopword."""
    stopwords = _stopwords() if stopwords is None else stopwords
    text = URL_IN_TEXT.sub(' urltoken ', text or '')
    text = unicodedata.normalize('NFKC', text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return [w for w in re.findall(r'\b\w+\b', text) if len(w) >= 2 and w not in stopwords]


def shingle_digest(tokens):
    return hashlib.blake2b(' '.join(tokens).encode('utf-8', 'surrogatepass'), digest_size=8).digest()


def shingle_set(tokens):
    return {shingle_digest(tokens[i:i + SHINGLE]) for i in range(len(tokens) - SHINGLE + 1)}


def export_keys(export):
    """{_dedup_key: (RecordId, Source, split)} của cả ba split (lần xuất hiện đầu)."""
    keys = {}
    for split in SPLITS:
        meta = pd.read_csv(Path(export) / f'{split}_metadata.csv', usecols=['RecordId', 'Source', '_dedup_key'],
                           dtype=str, keep_default_na=False)
        for record_id, source, key in zip(meta.RecordId, meta.Source, meta._dedup_key):
            keys.setdefault(key, (record_id, source, split))
    return keys


def near_overlap(export, texts):
    """texts: {row: text}. Mỗi dòng: tỉ lệ shingle (8 token) của nó có trong MỘT text đã export của IAP, lấy text
    khớp nhiều nhất. Trả về ({row: (tỉ lệ, RecordId, Source, split)}, {row: số shingle})."""
    stopwords = _stopwords()
    shingles, pairs, index = {}, set(), defaultdict(list)
    for row, text in texts.items():
        tokens = near_tokens(text, stopwords)
        shingles[row] = shingle_set(tokens)
        for i in range(len(tokens) - SHINGLE + 1):
            pairs.add((tokens[i], tokens[i + 1]))  # lọc nhanh, chính xác: shingle khớp thì cặp đầu cũng khớp
        for digest in shingles[row]:
            index[digest].append(row)
    best = {}
    for split in SPLITS:
        meta = pd.read_csv(Path(export) / f'{split}_metadata.csv', usecols=['RecordId', 'Source'], dtype=str,
                           keep_default_na=False)
        started, lines = time.time(), 0
        with gzip.open(Path(export) / f'text_{split}.jsonl.gz', 'rt', encoding='utf-8') as handle:
            for line_number, line in enumerate(handle):
                lines += 1
                tokens = json.loads(line).split()
                hits = {}
                for j in range(len(tokens) - SHINGLE + 1):
                    if (tokens[j], tokens[j + 1]) not in pairs:
                        continue
                    digest = shingle_digest(tokens[j:j + SHINGLE])
                    for row in index.get(digest, ()):
                        hits.setdefault(row, set()).add(digest)
                for row, found in hits.items():
                    fraction = len(found) / len(shingles[row])
                    if fraction > best.get(row, (0.0,))[0]:
                        best[row] = (fraction, meta.RecordId.iat[line_number], meta.Source.iat[line_number], split)
        if lines != len(meta):
            raise ConfigMismatch(f'text_{split}.jsonl.gz has {lines} rows, {split}_metadata.csv {len(meta)}')
        print(f'  near check {split}: {lines} exported texts, {time.time() - started:.0f} s', flush=True)
    return best, {row: len(s) for row, s in shingles.items()}


def find_overlaps(records, variant_keys, primary_texts, export):
    """Áp ba phép loại theo thứ tự: exact (khoá dedup của biến thể bất kỳ trùng _dedup_key export), near (chứa ≥ 0,8),
    trùng nội bộ (cả bốn khoá bằng nhau; giữ dòng đầu). Trả về (rows frame, excluded frame)."""
    keys = export_keys(export)
    best, sizes = near_overlap(export, primary_texts)
    rows, excluded, seen = [], [], {}
    for row, record in enumerate(records):
        info = {'row': row, 'type': record['type'], 'Language': record['Language'],
                'Slice': language_slice(record['Language']), 'near_shingles': sizes[row],
                'near_check_skipped': sizes[row] == 0,
                'near_best_containment': best.get(row, (0.0,))[0],
                'near_best_split': best.get(row, (0, None, None, None))[3]}
        reason = None
        for placeholder, header in VARIANTS:
            match = keys.get(variant_keys[(row, placeholder, header)])
            if match is not None:
                reason = {'reason': 'exact_iap', 'matched_variant': f'{placeholder}_{header}', 'containment': None,
                          'matched_RecordId': match[0], 'matched_Source': match[1], 'matched_split': match[2]}
                break
        if reason is None and row in best and best[row][0] >= NEAR_THRESHOLD:
            fraction, record_id, source, split = best[row]
            reason = {'reason': 'near_iap', 'matched_variant': '_'.join(PRIMARY_VARIANT), 'containment': fraction,
                      'matched_RecordId': record_id, 'matched_Source': source, 'matched_split': split}
        if reason is None:
            identity = tuple(variant_keys[(row, p, h)] for p, h in VARIANTS)
            if identity in seen:
                first = seen[identity]
                reason = {'reason': 'internal_duplicate', 'duplicate_of_row': first,
                          'duplicate_of_type': records[first]['type']}
            else:
                seen[identity] = row
        info.update({'kept': reason is None, 'reason': None if reason is None else reason['reason']})
        rows.append(info)
        if reason is not None:
            excluded.append({'row': row, 'type': record['type'], 'Language': record['Language'], **reason})
    columns = ['row', 'type', 'Language', 'reason', 'matched_variant', 'containment', 'matched_RecordId',
               'matched_Source', 'matched_split', 'duplicate_of_row', 'duplicate_of_type']
    excluded = pd.DataFrame(excluded, columns=columns)
    excluded['duplicate_of_row'] = excluded['duplicate_of_row'].astype('Int64')
    excluded['duplicate_of_type'] = excluded['duplicate_of_type'].astype('Int64')
    return pd.DataFrame(rows), excluded


def _dedup_keys(raws):
    import preprocess
    return [preprocess.compute_dedup_key(raw) for raw in raws]


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def parallel_map(function, items, workers, chunk=64):
    """function(list) -> list, theo lô, giữ thứ tự; workers = 1 chạy tại chỗ."""
    batches = _chunks(list(items), chunk)
    if workers <= 1 or len(batches) <= 1:
        return [result for batch in batches for result in function(batch)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [result for results in pool.map(function, batches) for result in results]


def run_prepare(output, records, export, workers):
    """Bước 1: biến thể, .eml (emails.zip), loại trùng (rows.csv, excluded.csv)."""
    output = Path(output)
    emails, primary_texts = {}, {}
    for row, record in enumerate(records):
        for placeholder in PLACEHOLDERS:
            subject, body = apply_placeholder(placeholder, record['Subject'], record['Body'])
            if placeholder == PRIMARY_VARIANT[0]:
                primary_texts[row] = f'{subject} {body}'
            for header in HEADERS:
                emails[(row, placeholder, header)] = build_eml(subject, body, header)
    write_emails_zip(output / 'emails.zip', emails)
    print(f'  {len(records)} emails x {len(VARIANTS)} variants written to emails.zip', flush=True)
    order = sorted(emails)
    keys = dict(zip(order, parallel_map(_dedup_keys, [emails[k] for k in order], workers)))
    rows, excluded = find_overlaps(records, keys, primary_texts, export)
    save_csv(output / 'rows.csv', rows)
    save_csv(output / 'excluded.csv', excluded)
    return overlap_summary(rows, excluded)


def overlap_summary(rows, excluded):
    kept = rows[rows.kept]
    return {'rows': int(len(rows)), 'kept': int(len(kept)),
            'excluded': int(len(excluded)),
            'excluded_by_reason': {str(k): int(v) for k, v in excluded.reason.value_counts().sort_index().items()},
            'near_check_skipped': int(rows.near_check_skipped.sum()),
            'near_check_skipped_kept': int(kept.near_check_skipped.sum()),
            'kept_by_type': {str(k): int(v) for k, v in kept.type.value_counts().sort_index().items()},
            'kept_by_slice': {str(k): int(v) for k, v in kept.Slice.value_counts().sort_index().items()}}


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào (hash, chữ ký, ngưỡng)
# ---------------------------------------------------------------------------------------------------------------

def check_export_text(export):
    """text_<split>.jsonl.gz (cho phép kiểm near) phải khớp hash trong features_manifest.json."""
    recorded = _load_json(Path(export) / 'features_manifest.json').get('files', {})
    hashes = {}
    for split in SPLITS:
        name = f'text_{split}.jsonl.gz'
        path = Path(export) / name
        if not path.exists() or recorded.get(name) != file_sha256(path):
            raise ConfigMismatch(f'{path} is missing or differs from the hash in features_manifest.json')
        hashes[name] = recorded[name]
    return hashes


def iap_manifest_path(iap_run):
    return Path(iap_run) / 'dumped_models' / 'classification' / 'run_manifest.json'


def iap_pins(iap_run):
    names = {'run_manifest.json': iap_manifest_path(iap_run), 'evaluation_results.csv':
             Path(iap_run) / 'evaluation_results.csv'}
    missing = [str(p) for p in names.values() if not p.exists()]
    if missing:
        raise ConfigMismatch(f'IAP run lacks {missing}')
    return {name: file_sha256(path) for name, path in names.items()}


def tfidf_pins(tfidf_run):
    manifest_path = Path(tfidf_run) / 'manifest.json'
    if not manifest_path.exists():
        raise ConfigMismatch(f'{tfidf_run} is not an E-PhishGen IAP-split run (no manifest.json)')
    pins = {'manifest.json': file_sha256(manifest_path)}
    for name in ('validation_results.csv', 'test_scores.csv.gz', 'linearsvc_check.csv'):
        path = Path(tfidf_run) / name
        if not path.exists():
            raise ConfigMismatch(f'{path} is missing')
        pins[name] = file_sha256(path)
    return pins


def read_iap_thresholds(manifest):
    """{model: ngưỡng} đúng như float trong run_manifest (JSON đọc float chính xác)."""
    return {name: float(config['threshold']) for name, config in manifest['models'].items()}


def read_ephishgen_thresholds(path):
    """{model: ngưỡng} từ cột threshold của validation_results.csv 1b, đọc bằng float() (khứ hồi chính xác)."""
    with open(path, newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    thresholds = {row['Model']: float(row['threshold']) for row in rows}
    missing = [m for m in eb.MODELS if m not in thresholds]
    if missing:
        raise ConfigMismatch(f'{path} lacks thresholds for {missing}')
    return {m: thresholds[m] for m in eb.MODELS}


def check_iap_static(iap_run):
    """Hash mọi artifact của run_manifest, chữ ký tiền xử lý, danh sách feature, độ rộng X. Trả về manifest."""
    import pipeline_cache
    from evaluate import _artifact_problem
    from preprocess import BASELINE_FEATURE_NAMES
    iap_run = Path(iap_run)
    manifest = _load_json(iap_manifest_path(iap_run))
    if manifest.get('status') != 'complete' or manifest.get('test_used_for_selection') is not False:
        raise ConfigMismatch(f'{iap_manifest_path(iap_run)} is not a complete run selected without test data')
    problems = {rel: why for rel in manifest['artifacts'] if (why := _artifact_problem(iap_run / rel))}
    if problems:
        raise ConfigMismatch(f'IAP artifacts unavailable: {problems}')
    for relative, expected in manifest['artifacts'].items():
        if file_sha256(iap_run / relative) != expected:
            raise ConfigMismatch(f'IAP artifact changed since training: {relative}')
    settings = manifest['settings']
    signature = pipeline_cache.preprocessing_signature()[0]
    if settings['preprocessing']['signature'] != signature:
        raise ConfigMismatch(f'preprocessing signature {signature} differs from the IAP run '
                             f'({settings["preprocessing"]["signature"]})')
    if settings['feature_names'] != list(BASELINE_FEATURE_NAMES):
        raise ConfigMismatch('IAP run feature_names differ from preprocess.BASELINE_FEATURE_NAMES')
    if settings.get('lemmatization'):
        raise ConfigMismatch('IAP run lemmatizes; this code cannot reproduce it')
    for name, config in manifest['models'].items():
        if config.get('kind', 'sklearn') != 'sklearn' or Path(config['file']).name != config['file']:
            raise ConfigMismatch(f'IAP model {name} is not a plain sklearn artifact')
    if manifest['selected_model'] not in manifest['models']:
        raise ConfigMismatch('IAP selected_model is not among its models')
    X = np.load(iap_run / 'data_X_test.npy', mmap_mode='r', allow_pickle=False)
    width = int(settings['doc2vec_dim']) + len(settings['feature_names'])
    if X.ndim != 2 or X.shape[1] != width:
        raise ConfigMismatch(f'data_X_test.npy has shape {X.shape}, expected width {width}')
    return manifest


def check_tfidf_static(tfidf_run, export_hashes):
    """Run 1b phải hoàn tất với LinearSVC đạt, các file khớp outputs_sha256, fields khớp hash đã đọc lại, cùng export.
    Trả về {thresholds, fields_sha256}."""
    tfidf_run = Path(tfidf_run)
    manifest = _load_json(tfidf_run / 'manifest.json')
    if manifest.get('status') != 'complete':
        raise ConfigMismatch(f'{tfidf_run / "manifest.json"} does not say status complete')
    if not (manifest.get('linearsvc_check') or {}).get('passed'):
        raise ConfigMismatch(f'{tfidf_run}: the LinearSVC check did not pass')
    outputs = manifest.get('outputs_sha256') or {}
    for name in ('linearsvc_check.csv', 'validation_results.csv', 'test_scores.csv.gz'):
        if outputs.get(name) is None or file_sha256(tfidf_run / name) != outputs[name]:
            raise ConfigMismatch(f'{tfidf_run / name} does not match the hash recorded in its manifest')
    if (manifest.get('config') or {}).get('export_sha256') != export_hashes:
        raise ConfigMismatch(f'{tfidf_run} was run on a different export')
    fields = {}
    for split in SPLITS:
        path = tfidf_run / f'fields_{split}.jsonl.gz'
        expected = ((manifest.get('reread') or {}).get(split) or {}).get('sha256')
        sidecar = tfidf_run / f'fields_{split}.json'
        if expected is None or not sidecar.exists() or _load_json(sidecar).get('sha256') != expected or \
                not path.exists() or file_sha256(path) != expected:
            raise ConfigMismatch(f'{path} does not match the hash recorded by the 1b run')
        fields[split] = expected
    return {'thresholds': read_ephishgen_thresholds(tfidf_run / 'validation_results.csv'), 'fields_sha256': fields}


# ---------------------------------------------------------------------------------------------------------------
# Vector IAP
# ---------------------------------------------------------------------------------------------------------------

def _iap_features(raws):
    """[(clean text, 134 feature float32 dạng list, lỗi)] như train.prepare_features (compact)."""
    import pipeline_cache
    import preprocess
    results = []
    for raw in raws:
        if isinstance(raw, str):  # pipeline_cache.EmailStore lưu chuỗi dưới dạng utf-8 (surrogatepass)
            raw = raw.encode('utf-8', 'surrogatepass')
        result = pipeline_cache._process((raw, 'features', False))
        if '_error' in result:
            results.append((None, None, result['_error']))
        else:
            vector = np.asarray(preprocess.baseline_feature_vector(result), dtype=np.float32)
            results.append((result['_clean_text'], vector, None))
    return results


class IapVectorizer:
    """Doc2Vec ⊕ scaler.transform(feature) đúng thứ tự train.vectorize, artifact của cùng run."""

    def __init__(self, iap_run, manifest):
        import pickle
        model_dir = Path(iap_run) / 'dumped_models' / 'classification'
        with open(model_dir / 'model_dbow.pkl', 'rb') as handle:
            self.doc2vec = pickle.load(handle)
        with open(model_dir / 'feature_scaler.pkl', 'rb') as handle:
            self.scaler = pickle.load(handle)
        self.epochs = int(manifest['settings']['inference_epochs'])
        self.dim = int(manifest['settings']['doc2vec_dim'])

    def transform(self, features):
        """features: [(clean text, vector, lỗi)] -> X float32; lỗi bất kỳ thì RuntimeError."""
        from preprocess import infer_document_vector
        errors = [error for _, _, error in features if error is not None]
        if errors:
            raise RuntimeError(f'{len(errors)} email(s) failed IAP preprocessing; first: {errors[0]}')
        doc = np.asarray([infer_document_vector(self.doc2vec, text, self.epochs) for text, _, _ in features],
                         dtype=np.float32).reshape(len(features), self.dim)
        engineered = self.scaler.transform(np.stack([vector for _, vector, _ in features])).astype(np.float32)
        return np.hstack([doc, engineered])


def load_iap_model(iap_run, config):
    import pickle
    with open(Path(iap_run) / 'dumped_models' / 'classification' / config['file'], 'rb') as handle:
        return pickle.load(handle)  # hash đã khớp run_manifest (check_iap_static)


def check_iap_reproduction(iap_run, manifest, vectorizer, workers):
    """Đọc lại REPRO_SAMPLE email test (seed REPRO_SEED) từ file thô, trích lại và so với data_X_test.

    Quyết định 2026-11-25 (spec): 134 cột feature kỹ thuật đã scale phải khớp trong REPRO_ATOL; 100 cột Doc2Vec không
    bị chặn bằng dung sai (gensim khởi tạo vector suy luận bằng hash() của Python, PYTHONHASHSEED lúc train run IAP
    không được ghi lại), nhưng nhãn của model chính (selected_model, MLP) ở ngưỡng manifest phải giống hệt giữa vector
    của chúng tôi và vector đã lưu cho mọi email. Mỗi email ghi thêm sai lệch Doc2Vec lớn nhất, |Δ điểm| của từng
    classifier và nhãn đổi của 8 classifier còn lại: chỉ ghi lại, không chặn."""
    import preprocess
    from evaluate import positive_scores
    iap_run = Path(iap_run)
    meta = pd.read_csv(iap_run / 'test_metadata.csv', dtype={'RecordId': str, 'Source': str, 'Location': str,
                                                              '_dedup_key': str})
    X = np.load(iap_run / 'data_X_test.npy', mmap_mode='r', allow_pickle=False)
    if len(meta) != len(X):
        raise ConfigMismatch('IAP test_metadata.csv is not aligned with data_X_test.npy')
    rng = np.random.default_rng(REPRO_SEED)
    chosen = np.sort(rng.choice(len(meta), size=min(REPRO_SAMPLE, len(meta)), replace=False))
    sample = meta.iloc[chosen].reset_index(drop=True)
    raws, read_errors = [None] * len(sample), [None] * len(sample)
    for index, raw, error in iap.iter_split_raw(sample):
        raws[index], read_errors[index] = raw, error
    readable = [i for i in range(len(sample)) if raws[i] is not None]
    features = dict(zip(readable, parallel_map(_iap_features, [raws[i] for i in readable], workers, chunk=8)))
    dim = vectorizer.dim
    primary = manifest['selected_model']
    thresholds = read_iap_thresholds(manifest)
    rows, ours, stored = [], {}, {}
    for i in range(len(sample)):
        row = {'test_index': int(chosen[i]), 'RecordId': sample.RecordId.iat[i], 'Source': sample.Source.iat[i],
               'read_error': read_errors[i], 'preprocess_error': None, 'dedup_key_match': None,
               'engineered_max_abs_diff': None, 'doc2vec_max_abs_diff': None, 'max_abs_diff': None}
        if i in features:
            raw = raws[i].encode('utf-8', 'surrogatepass') if isinstance(raws[i], str) else raws[i]
            row['dedup_key_match'] = preprocess.compute_dedup_key(raw) == sample._dedup_key.iat[i]
            if features[i][2] is not None:
                row['preprocess_error'] = features[i][2]
            else:
                ours[i] = vectorizer.transform([features[i]])[0]
                stored[i] = np.asarray(X[chosen[i]], dtype=np.float32)
                diff = np.abs(ours[i].astype(np.float64) - stored[i].astype(np.float64))
                row.update({'engineered_max_abs_diff': float(diff[dim:].max()),
                            'doc2vec_max_abs_diff': float(diff[:dim].max()), 'max_abs_diff': float(diff.max())})
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.insert(0, 'primary_model', primary)
    vectorized = sorted(ours)
    labels_match = np.zeros(len(frame), dtype=bool)
    frame['primary_label_stored'] = pd.Series(pd.NA, index=frame.index, dtype='Int64')
    frame['primary_label_ours'] = pd.Series(pd.NA, index=frame.index, dtype='Int64')
    if vectorized:
        X_ours, X_stored = np.stack([ours[i] for i in vectorized]), np.stack([stored[i] for i in vectorized])
        for name, config in manifest['models'].items():
            model = load_iap_model(iap_run, config)
            mine, theirs = positive_scores(model, X_ours), positive_scores(model, X_stored)
            del model
            flips = (mine >= thresholds[name]) != (theirs >= thresholds[name])
            column = np.full(len(frame), np.nan)
            column[vectorized] = np.abs(mine - theirs)
            frame[f'score_abs_diff:{name}'] = column
            if name == primary:
                frame.loc[vectorized, 'primary_label_stored'] = (theirs >= thresholds[name]).astype(int)
                frame.loc[vectorized, 'primary_label_ours'] = (mine >= thresholds[name]).astype(int)
                labels_match[vectorized] = ~flips
            else:
                flip_column = pd.Series(pd.NA, index=frame.index, dtype='boolean')
                flip_column.iloc[vectorized] = flips
                frame[f'label_flip:{name}'] = flip_column
    frame['primary_label_match'] = labels_match
    engineered = pd.to_numeric(frame.engineered_max_abs_diff, errors='coerce')
    frame['passed'] = (frame.read_error.isna() & frame.preprocess_error.isna() &
                       frame.dedup_key_match.fillna(False).astype(bool) & (engineered <= REPRO_ATOL).fillna(False) &
                       frame.primary_label_match)
    return frame


def check_iap_confusion(iap_run, manifest):
    """Mỗi classifier trên data_X_test ở ngưỡng manifest phải cho đúng TN/FP/FN/TP của evaluation_results.csv."""
    from evaluate import classification_metrics, positive_scores
    iap_run = Path(iap_run)
    X = np.load(iap_run / 'data_X_test.npy', allow_pickle=False)
    y = np.load(iap_run / 'data_y_test.npy', allow_pickle=False)
    stored = pd.read_csv(iap_run / 'evaluation_results.csv')
    thresholds = read_iap_thresholds(manifest)
    rows = []
    for name, config in manifest['models'].items():
        model = load_iap_model(iap_run, config)
        metrics = classification_metrics(y, positive_scores(model, X), thresholds[name])
        del model
        expected = stored[stored.Model == name]
        row = {'Model': name, 'Threshold': thresholds[name], **{k: metrics[k] for k in ('TN', 'FP', 'FN', 'TP')}}
        if len(expected) != 1:
            row.update({f'expected_{k}': None for k in ('TN', 'FP', 'FN', 'TP')})
            row['passed'] = False
        else:
            row.update({f'expected_{k}': int(expected[k].iat[0]) for k in ('TN', 'FP', 'FN', 'TP')})
            row['passed'] = all(row[k] == row[f'expected_{k}'] for k in ('TN', 'FP', 'FN', 'TP'))
        print(f'  {name}: TN/FP/FN/TP {[row[k] for k in ("TN", "FP", "FN", "TP")]} '
              f'{"match" if row["passed"] else "MISMATCH"}', flush=True)
        rows.append(row)
    return pd.DataFrame(rows)


def write_mismatch(output, frames):
    """frames: {tên phép kiểm: frame có cột passed}; ghi các dòng sai vào reproduction_mismatch.csv."""
    failing = [frame[~frame.passed.astype(bool)].assign(check=name) for name, frame in frames.items()]
    failing = [frame for frame in failing if len(frame)]
    if not failing:
        (Path(output) / MISMATCH_FILE).unlink(missing_ok=True)
        return 0
    frame = pd.concat(failing, ignore_index=True)
    save_csv(Path(output) / MISMATCH_FILE, frame[['check'] + [c for c in frame.columns if c != 'check']])
    return len(frame)


def run_checks(output, iap_run, manifest, workers):
    """Bước 2: tái lập IAP (200 email từ file thô, ma trận nhầm lẫn của 9 classifier). Sai thì ReproductionFailed."""
    output = Path(output)
    vectorizer = IapVectorizer(iap_run, manifest)
    print(f'  re-extracting {REPRO_SAMPLE} seeded IAP test emails from raw', flush=True)
    features = check_iap_reproduction(iap_run, manifest, vectorizer, workers)
    save_csv(output / 'reproduction_iap_features.csv', features)
    flips = {c.split(':', 1)[1]: int(features[c].fillna(False).astype(bool).sum())
             for c in features.columns if c.startswith('label_flip:')}
    score_diffs = {c.split(':', 1)[1]: _float(features[c].max())
                   for c in features.columns if c.startswith('score_abs_diff:')}
    summary = {'features_passed': int(features.passed.sum()), 'features_checked': int(len(features)),
               'engineered_max_abs_diff': _float(features.engineered_max_abs_diff.max()),
               'doc2vec_max_abs_diff': _float(features.doc2vec_max_abs_diff.max()),
               'primary_model': manifest['selected_model'],
               'primary_label_flips': int((features.primary_label_ours.notna() &
                                           ~features.primary_label_match.astype(bool)).sum()),
               'other_label_flips': flips, 'max_score_abs_diff': score_diffs}
    print(f'  features: {summary["features_passed"]}/{len(features)} passed (engineered max diff '
          f'{summary["engineered_max_abs_diff"]}; doc2vec max diff {summary["doc2vec_max_abs_diff"]}, not gated; '
          f'{summary["primary_model"]} label mismatches {summary["primary_label_flips"]}; other flips {flips})',
          flush=True)
    print('  scoring every IAP classifier on data_X_test', flush=True)
    confusion = check_iap_confusion(iap_run, manifest)
    save_csv(output / 'reproduction_iap_confusion.csv', confusion)
    summary.update({'confusion_passed': int(confusion.passed.sum()), 'confusion_checked': int(len(confusion))})
    failed = write_mismatch(output, {'iap_features': features, 'iap_confusion': confusion})
    if failed:
        raise ReproductionFailed(f'IAP reproduction failed for {failed} row(s) (listed in {output / MISMATCH_FILE}): '
                                 f'{summary}')
    return summary


def _float(value):
    return None if value is None or pd.isna(value) else float(value)


# ---------------------------------------------------------------------------------------------------------------
# E-PhishGen: fit lại như 1b, kiểm tái lập, rồi chấm dữ liệu ngoài
# ---------------------------------------------------------------------------------------------------------------

def _fields_batch(raws):
    return [iap.extract_fields(raw)[:2] for raw in raws]


def external_fields(emails, rows, workers):
    """{placeholder: (subjects, texts)} theo thứ tự rows; field phải giống hệt giữa các biến thể header."""
    order = [(row, p, h) for row in rows for p, h in VARIANTS]
    fields = dict(zip(order, parallel_map(_fields_batch, [emails[k] for k in order], workers)))
    different = [(row, p) for row in rows for p in PLACEHOLDERS
                 if len({fields[(row, p, h)] for h in HEADERS}) != 1]
    if different:
        raise ConfigMismatch(f'E-PhishGen fields differ across header variants for {len(different)} '
                             f'(row, placeholder) pair(s); first: {different[:5]}')
    return {p: ([fields[(row, p, HEADERS[0])][0] for row in rows], [fields[(row, p, HEADERS[0])][1] for row in rows])
            for p in PLACEHOLDERS}


def refit_and_score(frames, labels, external, seed):
    """Như ephishgen_iap.train_and_score (cùng model, biến thể transformer, thứ tự và cách bắt cảnh báo) nhưng chỉ
    chấm test và dữ liệu ngoài, không giữ model. external: {placeholder: frame}."""
    from sklearn.exceptions import ConvergenceWarning
    models = iap.build_models(seed, svm_linear=True)
    variants = {name: iap._variant(model) for name, model in models.items()}
    results = {}
    for variant in ('tfidf_only', 'tfidf_numeric'):
        names = [n for n in iap.TRAIN_ORDER if variants[n] == variant]
        started = time.time()
        transformer = eb.build_transformer(models[names[0]])
        X_train = transformer.fit_transform(frames['train'])
        X_test = transformer.transform(frames['test'])
        X_external = {p: transformer.transform(frame) for p, frame in external.items()}
        vocabulary = {step: len(transformer.named_transformers_[step].vocabulary_)
                      for step in ('subject_tfidf', 'text_tfidf')}
        print(f'  {variant}: {X_train.shape[1]} features {vocabulary}, {time.time() - started:.0f} s', flush=True)
        for name in names:
            model = models[name]
            started = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)  # 'penalty' của LR (giữ như notebook)
                model.fit(X_train, labels['train'])
            test_scores, kind = iap.model_scores(model, X_test)
            results[name] = {'test_scores': test_scores, 'score': kind, 'estimator': repr(model),
                             'variant': variant, 'n_features': int(X_train.shape[1]), 'vocabulary': vocabulary,
                             'external': {p: iap.model_scores(model, X)[0] for p, X in X_external.items()},
                             'convergence_warnings': [str(w.message) for w in caught
                                                      if issubclass(w.category, ConvergenceWarning)],
                             'seconds': round(time.time() - started, 1)}
            print(f'  {name}: fit + score {results[name]["seconds"]} s', flush=True)
            models[name] = model = None
        del X_train, X_test, X_external, transformer
    return {name: results[name] for name in eb.MODELS}


def read_reference_scores(path, test_meta):
    """test_scores.csv.gz của 1b, đọc float khứ hồi chính xác, cùng thứ tự RecordId với metadata test của export."""
    frame = pd.read_csv(path, dtype={'RecordId': str, 'Source': str}, float_precision='round_trip')
    if len(frame) != len(test_meta) or not (frame.RecordId.to_numpy() == test_meta.RecordId.to_numpy()).all():
        raise ConfigMismatch(f'{path} is not aligned with the export test split')
    return frame


def compare_reference(ours, reference, thresholds):
    """Mỗi model: |điểm fit lại − điểm 1b| ≤ EPHISHGEN_ATOL và nhãn ở ngưỡng 1b giống hệt. Trả về (tóm tắt, dòng lệch)."""
    summary, mismatches = [], []
    for name in eb.MODELS:
        theirs = reference[name].to_numpy(dtype=float)
        mine = np.asarray(ours[name], dtype=float)
        diff = np.abs(mine - theirs)
        label_diff = (mine >= thresholds[name]) != (theirs >= thresholds[name])
        bad = (diff > EPHISHGEN_ATOL) | label_diff
        summary.append({'Model': name, 'Threshold': thresholds[name], 'rows': int(len(mine)),
                        'max_abs_diff': float(diff.max()), 'rows_over_atol': int((diff > EPHISHGEN_ATOL).sum()),
                        'label_differences': int(label_diff.sum()), 'passed': not bool(bad.any())})
        for i in np.flatnonzero(bad):
            mismatches.append({'Model': name, 'RecordId': reference.RecordId.iat[i], 'refit_score': float(mine[i]),
                               'reference_score': float(theirs[i]), 'abs_diff': float(diff[i]),
                               'label_differs': bool(label_diff[i]), 'passed': False})
    return pd.DataFrame(summary), pd.DataFrame(mismatches)


def run_ephishgen(output, tfidf_run, tfidf, export, emails, rows, workers, seed):
    """Bước 3: field ngoài (giống hệt giữa header), fit lại 5 model trên fields_train 1b, kiểm điểm test, rồi mới lưu
    điểm dữ liệu ngoài (scores_ephishgen.npz, khoá <model>__<placeholder>)."""
    output = Path(output)
    print('  extracting E-PhishGen fields of the external emails', flush=True)
    fields = external_fields(emails, rows, workers)
    external = {p: iap.build_features(*fields[p]) for p in PLACEHOLDERS}
    metas = iap.load_metadata(export)
    frames = {}
    for split in ('train', 'test'):
        subjects, texts = iap.load_fields(tfidf_run, split, metas[split])
        frames[split] = iap.build_features(subjects, texts)
        del subjects, texts
        print(f'  1b {split}: features built ({len(frames[split])} rows)', flush=True)
    labels = {split: metas[split].Class.to_numpy(dtype=int) for split in ('train', 'test')}
    results = refit_and_score(frames, labels, external, seed)
    del frames
    reference = read_reference_scores(Path(tfidf_run) / 'test_scores.csv.gz', metas['test'])
    summary, mismatches = compare_reference({n: r['test_scores'] for n, r in results.items()}, reference,
                                            tfidf['thresholds'])
    save_csv(output / 'reproduction_ephishgen.csv', summary)
    print(summary.to_string(index=False), flush=True)
    if not summary.passed.all():
        save_csv(output / MISMATCH_FILE, mismatches.assign(check='ephishgen_test_scores'))
        raise ReproductionFailed(f'E-PhishGen refit does not reproduce the 1b test scores for '
                                 f'{list(summary.Model[~summary.passed])} (rows listed in {output / MISMATCH_FILE})')
    (output / MISMATCH_FILE).unlink(missing_ok=True)
    arrays = {f'{name}__{p}': np.asarray(result['external'][p], dtype=np.float64)
              for name, result in results.items() for p in PLACEHOLDERS}
    arrays['rows'] = np.asarray(rows, dtype=np.int64)
    _save_npz(output / 'scores_ephishgen.npz', arrays)
    return {'models': {name: {k: v for k, v in result.items() if k not in ('test_scores', 'external')}
                       for name, result in results.items()},
            'thresholds': tfidf['thresholds'],
            'reproduction': summary.to_dict('records'),
            'external_empty_subject': {p: int(sum(not s.strip() for s in fields[p][0])) for p in PLACEHOLDERS},
            'external_empty_text': {p: int(sum(not t.strip() for t in fields[p][1])) for p in PLACEHOLDERS}}


def _save_npz(path, arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + '.part.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# IAP: chấm dữ liệu ngoài
# ---------------------------------------------------------------------------------------------------------------

def run_iap(output, iap_run, manifest, emails, rows, workers):
    """Bước 4: vector IAP của từng biến thể, 9 classifier ở ngưỡng manifest (scores_iap.npz, khoá
    <model>__<placeholder>__<header>)."""
    from evaluate import positive_scores
    output = Path(output)
    vectorizer = IapVectorizer(iap_run, manifest)
    blocks = []
    for placeholder, header in VARIANTS:
        started = time.time()
        features = parallel_map(_iap_features, [emails[(row, placeholder, header)] for row in rows], workers, chunk=16)
        blocks.append(vectorizer.transform(features))
        print(f'  {placeholder}/{header}: {len(rows)} vectors, {time.time() - started:.0f} s', flush=True)
    X = np.vstack(blocks)
    arrays = {'rows': np.asarray(rows, dtype=np.int64)}
    for name, config in manifest['models'].items():
        started = time.time()
        model = load_iap_model(iap_run, config)
        scores = positive_scores(model, X)
        del model
        for k, (placeholder, header) in enumerate(VARIANTS):
            arrays[f'{name}__{placeholder}__{header}'] = scores[k * len(rows):(k + 1) * len(rows)]
        print(f'  {name}: scored in {time.time() - started:.0f} s', flush=True)
    _save_npz(output / 'scores_iap.npz', arrays)
    return {'thresholds': read_iap_thresholds(manifest), 'selected_model': manifest['selected_model'],
            'inference_epochs': vectorizer.epochs}


# ---------------------------------------------------------------------------------------------------------------
# Số liệu
# ---------------------------------------------------------------------------------------------------------------

def wilson(successes, trials, z=WILSON_Z):
    """Khoảng Wilson 95% cho tỉ lệ successes/trials; (None, None) khi trials = 0."""
    if trials == 0:
        return None, None
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    # Ở hai đầu (0 hoặc trials) cận tương ứng đúng bằng 0 hoặc 1; tránh sai số làm tròn 0.9999999999999999.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return low, high


def rate_metrics(y, scores, threshold):
    """FP/FPR (email hợp lệ), TP/recall (phishing), tỉ lệ bị gắn cờ, mỗi tỉ lệ kèm khoảng Wilson; precision, F1;
    ROC-AUC/AP chỉ khi có cả hai lớp. Ngưỡng được truyền vào, không bao giờ chọn ở đây."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = scores >= threshold
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    tn = int((~predicted & (y == 0)).sum())
    legitimate, phishing, n = tn + fp, tp + fn, len(y)
    fpr_ci, recall_ci, flag_ci = wilson(fp, legitimate), wilson(tp, phishing), wilson(tp + fp, n)
    both = legitimate > 0 and phishing > 0
    return {'n': n, 'n_legitimate': legitimate, 'n_phishing': phishing, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
            'FPR': fp / legitimate if legitimate else None, 'FPR_ci_low': fpr_ci[0], 'FPR_ci_high': fpr_ci[1],
            'recall': tp / phishing if phishing else None, 'recall_ci_low': recall_ci[0],
            'recall_ci_high': recall_ci[1],
            'flagged': tp + fp, 'flag_rate': (tp + fp) / n if n else None, 'flag_rate_ci_low': flag_ci[0],
            'flag_rate_ci_high': flag_ci[1],
            'precision': tp / (tp + fp) if tp + fp else None,
            'F1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'ROC-AUC': float(roc_auc_score(y, scores)) if both else None,
            'AP': float(average_precision_score(y, scores)) if both else None,
            'threshold': threshold}


def score_table(rows_frame, iap_scores, ephishgen_scores, iap_models):
    """scores.csv.gz: mỗi email giữ lại × biến thể một dòng, một cột điểm cho mỗi Detector × Model."""
    kept = rows_frame[rows_frame.kept].reset_index(drop=True)
    rows = kept.row.to_numpy(dtype=np.int64)
    for scores in (iap_scores, ephishgen_scores):
        if not np.array_equal(scores['rows'], rows):
            raise ConfigMismatch('stored scores are not aligned with rows.csv')
    parts = []
    for placeholder, header in VARIANTS:
        part = pd.DataFrame({'row': rows, 'type': kept.type.to_numpy(dtype=int), 'Language': kept.Language,
                             'Slice': kept.Slice, 'placeholder': placeholder, 'header': header})
        for name in iap_models:
            part[f'IAP:{name}'] = iap_scores[f'{name}__{placeholder}__{header}']
        for name in eb.MODELS:
            part[f'EPhishGen:{name}'] = ephishgen_scores[f'{name}__{placeholder}']
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def results_table(scores, thresholds, primary_models):
    """results.csv: Detector × Model × placeholder × header × Slice. thresholds: {detector: {model: ngưỡng}}."""
    out = []
    for detector in DETECTORS:
        for model, threshold in thresholds[detector].items():
            column = f'{detector}:{model}'
            for placeholder, header in VARIANTS:
                part = scores[(scores.placeholder == placeholder) & (scores.header == header)]
                for name in SLICES:
                    subset = part[slice_mask(part.Slice.to_numpy(), name)]
                    out.append({'Detector': detector, 'Model': model, 'placeholder': placeholder, 'header': header,
                                'Slice': name, **rate_metrics(subset.type.to_numpy(), subset[column].to_numpy(),
                                                              threshold),
                                'primary': bool(model == primary_models[detector] and
                                                (placeholder, header) == PRIMARY_VARIANT)})
    return pd.DataFrame(out)


PRIMARY_COLUMNS = ['Detector', 'Model', 'placeholder', 'header', 'Slice', 'n', 'n_legitimate', 'FP', 'FPR',
                   'FPR_ci_low', 'FPR_ci_high', 'n_phishing', 'TP', 'recall', 'recall_ci_low', 'recall_ci_high',
                   'flag_rate', 'flag_rate_ci_low', 'flag_rate_ci_high', 'precision', 'F1', 'ROC-AUC', 'AP',
                   'threshold']


def run_metrics(output, thresholds, primary_models, iap_models):
    output = Path(output)
    rows_frame = pd.read_csv(output / 'rows.csv', dtype={'Language': str, 'Slice': str}, keep_default_na=False)
    rows_frame['kept'] = rows_frame.kept.astype(str) == 'True'
    with np.load(output / 'scores_iap.npz') as stored:
        iap_scores = {k: stored[k] for k in stored.files}
    with np.load(output / 'scores_ephishgen.npz') as stored:
        ephishgen_scores = {k: stored[k] for k in stored.files}
    scores = score_table(rows_frame, iap_scores, ephishgen_scores, iap_models)
    tmp = output / 'scores.csv.gz.part'
    scores.to_csv(tmp, index=False, compression='gzip')
    os.replace(tmp, output / 'scores.csv.gz')
    results = results_table(scores, thresholds, primary_models)
    save_csv(output / 'results.csv', results)
    primary = results[results.primary & results.Slice.isin(SLICES)][PRIMARY_COLUMNS]
    save_csv(output / 'results_primary.csv', primary)
    return primary


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def config_record(data, export_hashes, iap_hashes, tfidf_hashes, seed):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    return {'kind': 'external_test', 'dataset': DATASET, 'definition_version': DEFINITION_VERSION,
            'data': {'file': Path(data).name, 'bytes': dl.SIZE, 'sha256': dl.SHA256, 'url': dl.URL,
                     'commit': dl.COMMIT},
            'export_sha256': export_hashes, 'iap_run_sha256': iap_hashes, 'tfidf_run_sha256': tfidf_hashes,
            'variants': {'placeholders': list(PLACEHOLDERS), 'headers': list(HEADERS),
                         'primary': list(PRIMARY_VARIANT), 'angle_token': ANGLE_TOKEN.pattern,
                         'angle_link': ANGLE_LINK.pattern, 'square_token': SQUARE_TOKEN.pattern,
                         'square_link': SQUARE_LINK.pattern, 'link_url': LINK_URL,
                         'envelope_headers': [list(h) for h in ENVELOPE_HEADERS]},
            'overlap': {'shingle': SHINGLE, 'near_threshold': NEAR_THRESHOLD, 'hash': 'blake2b-64'},
            'reproduction': {'iap_sample': REPRO_SAMPLE, 'iap_seed': REPRO_SEED, 'iap_engineered_atol': REPRO_ATOL,
                             'iap_doc2vec_gated': False, 'iap_gate_primary_labels': True,
                             'ephishgen_atol': EPHISHGEN_ATOL},
            'seed': int(seed), 'ephishgen_primary': EPHISHGEN_PRIMARY,
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'code_sha256': loaded_code(), 'versions': library_versions(),
            'upstream': {'repo': eb.UPSTREAM_REPO, 'commit': eb.UPSTREAM_COMMIT, 'paper': eb.PAPER}}


def refuse_overlapping_output(output, *inputs):
    resolved = Path(output).resolve()
    for folder in inputs:
        folder = Path(folder).resolve()
        if resolved == folder or folder in resolved.parents or resolved in folder.parents:
            raise ConfigMismatch(f'--output must not overlap the input {folder}')


def stage_path(output, stage):
    return Path(output) / f'stage_{stage}.json'


def load_stage(output, stage):
    """Bản ghi của bước đã xong (file của nó khớp hash), hoặc None."""
    path = stage_path(output, stage)
    if not path.exists():
        return None
    record = _load_json(path)
    for name, expected in record.get('outputs_sha256', {}).items():
        if not (Path(output) / name).exists() or file_sha256(Path(output) / name) != expected:
            raise ConfigMismatch(f'{Path(output) / name} changed after stage {stage} finished; use a new --output')
    return record


def finish_stage(output, stage, info, started):
    record = {**info, 'outputs_sha256': {name: file_sha256(Path(output) / name) for name in STAGE_FILES[stage]},
              'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
    save_json(stage_path(output, stage), record)  # dấu hiệu bước đã xong
    return record


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Chấm bộ phát hiện IAP và E-PhishGen đã đóng băng trên E-PhishLLM')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA, help='ephishLLM.json đã kiểm (download_ephishllm.py)')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Thư mục train.py --features-only (v6)')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đã đóng băng (chỉ đọc)')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run 1b ephishgen_iap.py (chỉ đọc)')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_external_test/ephishllm')
    parser.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                        help='Số tiến trình parse email (không đổi kết quả)')
    args = parser.parse_args(argv)
    # Vector Doc2Vec phụ thuộc hash seed của Python: luôn chạy với PYTHONHASHSEED=0.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    try:
        eb.require_nltk()
    except RuntimeError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 3
    import train
    output = Path(args.output)
    try:
        records = load_records(args.data)
        refuse_overlapping_output(output, args.export, args.iap_run, args.tfidf_run, Path(args.data).parent)
        export_hashes = iap.check_export(args.export)
        export_pins = {**export_hashes, **check_export_text(args.export),
                       'features_manifest.json': file_sha256(Path(args.export) / 'features_manifest.json')}
        config = config_record(args.data, export_pins, iap_pins(args.iap_run), tfidf_pins(args.tfidf_run),
                               train.SEED)
        state = iap.claim_output(output, config)
        lock = iap.rep.acquire_lock(output)
    except (iap.ConfigMismatch, OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    started = time.time()
    manifest_path = output / 'manifest.json'
    manifest = {'status': 'incomplete', 'config': config,
                'inputs': {'data': str(args.data), 'export': str(args.export), 'iap_run': str(args.iap_run),
                           'tfidf_run': str(args.tfidf_run)},
                'environment': {**library_versions(), **git_state(), 'cpu_count': os.cpu_count(),
                                'workers': args.workers},
                'deviations': DEVIATIONS, 'stages': {}}
    try:
        print(f'{state} run in {output}', flush=True)
        stages = manifest['stages']
        stages['prepare'] = load_stage(output, 'prepare')
        if stages['prepare'] is None:
            print('Stage prepare: variants, .eml, overlap removal', flush=True)
            began = time.time()
            stages['prepare'] = finish_stage(output, 'prepare', run_prepare(output, records, args.export,
                                                                            args.workers), began)
        overlap = {k: v for k, v in stages['prepare'].items() if k not in ('outputs_sha256', 'seconds', 'finished')}
        manifest['overlap'] = overlap
        print(f'  kept {overlap["kept"]} of {overlap["rows"]}; excluded {overlap["excluded_by_reason"]}; '
              f'near_check_skipped {overlap["near_check_skipped"]}', flush=True)
        # Kiểm tĩnh (hash, chữ ký, ngưỡng) chạy mỗi lần: rẻ, và bảo vệ cả khi chạy tiếp.
        iap_manifest = check_iap_static(args.iap_run)
        tfidf = check_tfidf_static(args.tfidf_run, export_hashes)
        thresholds = {'IAP': read_iap_thresholds(iap_manifest), 'EPhishGen': tfidf['thresholds']}
        primary_models = {'IAP': iap_manifest['selected_model'], 'EPhishGen': EPHISHGEN_PRIMARY}
        manifest.update({'thresholds': thresholds, 'primary_models': primary_models})
        stages['checks'] = load_stage(output, 'checks')
        if stages['checks'] is None:
            print('Stage checks: IAP reproduction', flush=True)
            began = time.time()
            stages['checks'] = finish_stage(output, 'checks', run_checks(output, args.iap_run, iap_manifest,
                                                                         args.workers), began)
        rows_frame = pd.read_csv(output / 'rows.csv', usecols=['row', 'kept'])
        rows = [int(r) for r, k in zip(rows_frame.row, rows_frame.kept) if str(k) == 'True']
        emails = None
        stages['ephishgen'] = load_stage(output, 'ephishgen')
        if stages['ephishgen'] is None:
            print('Stage ephishgen: refit as 1b, reproduce test scores, then score external emails', flush=True)
            began = time.time()
            emails = read_emails(output / 'emails.zip', rows)
            stages['ephishgen'] = finish_stage(output, 'ephishgen', run_ephishgen(
                output, args.tfidf_run, tfidf, args.export, emails, rows, args.workers, train.SEED), began)
        stages['iap'] = load_stage(output, 'iap')
        if stages['iap'] is None:
            print('Stage iap: score external emails with the 9 IAP classifiers', flush=True)
            began = time.time()
            emails = emails if emails is not None else read_emails(output / 'emails.zip', rows)
            stages['iap'] = finish_stage(output, 'iap', run_iap(output, args.iap_run, iap_manifest, emails, rows,
                                                                args.workers), began)
        del emails
        print('Stage metrics', flush=True)
        began = time.time()
        primary = run_metrics(output, thresholds, primary_models, list(iap_manifest['models']))
        stages['metrics'] = finish_stage(output, 'metrics', {}, began)
        outputs = [name for stage in STAGES for name in STAGE_FILES[stage]]
        manifest.update({'status': 'complete',
                         'outputs_sha256': {name: file_sha256(output / name) for name in outputs}})
        print(primary[['Detector', 'Model', 'Slice', 'n_legitimate', 'FPR', 'FPR_ci_low', 'FPR_ci_high',
                       'n_phishing', 'recall', 'recall_ci_low', 'recall_ci_high']].to_string(index=False), flush=True)
        return 0
    except (ReproductionFailed, iap.ConfigMismatch, iap.RereadFailed) as exc:
        manifest.update({'status': 'refused', 'refusal': str(exc)})
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:  # lỗi ngoài dự kiến: ghi lại thay vì để manifest cũ
        manifest.update({'status': 'error', 'error': repr(exc), 'traceback': traceback.format_exc()})
        print(f'Error: {exc!r}', file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    finally:
        manifest['last_invocation'] = {'mode': state, 'started': time.ctime(started), 'finished': time.ctime(),
                                       'seconds': round(time.time() - started, 1)}
        save_json(manifest_path, manifest)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    sys.exit(main())
