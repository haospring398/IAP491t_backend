"""Chấm bộ phát hiện IAP và E-PhishGen đã đóng băng trên PhishFuzzer (dữ liệu ngoài, pha 3b).

Spec _bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md. Cùng hai detector như pha 3a
(external_test.py, được import và dùng lại, không sửa):

- IAP: runs/2026-11-08_baseline_v6_local, cả 9 classifier ở ngưỡng trong run_manifest; MLP là chính.
- E-PhishGen: 5 detector TF-IDF của 1b fit lại như 1b trên fields_train của run 1b (điểm test phải khớp 1b trong
  1e-6), ngưỡng validation của 1b; MLP là chính.

    .venv311/Scripts/python.exe phishfuzzer_test.py --output runs/2026-12-01_external_test/phishfuzzer [--workers 4]
    .venv311/Scripts/python.exe phishfuzzer_test.py --list-scope      # chỉ in phạm vi theo nguồn/loại, không cần model

PhishFuzzer (DataPhish/PhishFuzzer 2dd52fd, CC BY-NC 4.0) có 3.300 seed và 19.800 biến thể LLM viết lại (Original_ID).
Phạm vi theo Source của seed: seed Manual (103 phishing, 102 hợp lệ, 95 spam) và 6 biến thể của mỗi seed Manual còn
giữ được chấm; seed Warranted*/Spam Archive* vào lát spam; seed Nazario, CEAS_08, SpamAssassin.csv, spam_assassin.csv,
Kaggle và biến thể của chúng bị loại (source_out_of_scope) vì trùng nguồn với dữ liệu IAP hoặc không rõ nguồn gốc.

Mỗi email thành một .eml tối thiểu theo hai trục: URL (urls: thêm các URL trong trường URL chưa có trong Body, mỗi URL
một dòng sau một dòng trống; body_only: Body nguyên trạng) × header (sender: From = Sender cùng To/Date cố định của
3a; bare: chỉ Subject, MIME-Version, Content-Type). urls+sender là chính, body_only+bare so được với strip+bare của 3a.

Năm bước như 3a (prepare, checks, ephishgen, iap, metrics), chạy tiếp khi run_config.json khớp hoàn toàn; kiểm tái
lập sai thì thoát mã 2 trước khi ghi bất kỳ điểm nào của dữ liệu ngoài. Chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến
trình) với .venv311. PhishFuzzer không bao giờ vào train, chọn ngưỡng hay chọn model.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import download_phishfuzzer as dlf
import ephishgen_baseline as eb
import ephishgen_iap as iap
import external_test as et

BASE_DIR = Path(__file__).resolve().parent
CODE_FILES = ('phishfuzzer_test.py', 'download_phishfuzzer.py', 'external_test.py', 'download_ephishllm.py',
              'ephishgen_iap.py', 'ephishgen_baseline.py', 'evaluate.py', 'preprocess.py', 'pipeline_cache.py',
              'train.py', 'load_data.py', 'replicate_ephishgen.py')
DEFINITION_VERSION = 1  # Tăng khi đổi phạm vi/cách dựng email/loại trùng/chấm: thư mục cũ không còn cùng cấu hình.
DATASET = 'phishfuzzer'
DEFAULT_DATA = Path('external/phishfuzzer')
DEFAULT_EXPORT = et.DEFAULT_EXPORT
DEFAULT_IAP_RUN = et.DEFAULT_IAP_RUN
DEFAULT_TFIDF_RUN = et.DEFAULT_TFIDF_RUN
SPLITS = iap.SPLITS
DETECTORS = et.DETECTORS
EPHISHGEN_PRIMARY = et.EPHISHGEN_PRIMARY

# Biến thể email: trục URL × trục header. urls/sender là chính; body_only/bare so được với strip/bare của 3a.
URL_AXIS = ('urls', 'body_only')
HEADER_AXIS = ('sender', 'bare')
VARIANTS = tuple((u, h) for u in URL_AXIS for h in HEADER_AXIS)
PRIMARY_VARIANT = ('urls', 'sender')
DIAGNOSTIC_VARIANT = ('body_only', 'bare')
FALLBACK_SENDER = dict(et.ENVELOPE_HEADERS)['From']
CONSTANT_HEADERS = tuple(h for h in et.ENVELOPE_HEADERS if h[0] != 'From')  # To, Date cố định của 3a

# Phạm vi theo Source của seed.
TYPES = ('Phishing', 'Valid', 'Spam')
ENTITY_TYPES = ('well_known', 'fabricated')
LENGTH_TYPES = ('short', 'medium', 'long')
OUT_OF_SCOPE_PREFIXES = ('Nazario', 'CEAS_08', 'SpamAssassin.csv', 'spam_assassin.csv', 'Kaggle')
SPAM_FAMILIES = ('manual', 'warranted', 'spam_archive')

# Loại trùng: như 3a nhưng token hoá bằng chính bộ làm sạch của export (pipeline_cache._process -> _clean_text).
SHINGLE = et.SHINGLE
NEAR_THRESHOLD = et.NEAR_THRESHOLD

LANGUAGES = ('all', 'en')
SLICES = (('manual_seed', 'all'), ('spam', 'all'), *(('spam', f) for f in SPAM_FAMILIES), ('rephrased', 'all'),
          *(('rephrased', f'entity:{e}') for e in ENTITY_TYPES), *(('rephrased', f'length:{n}') for n in LENGTH_TYPES))

STAGES = ('prepare', 'checks', 'ephishgen', 'iap', 'metrics')
STAGE_FILES = {'prepare': ('emails.zip', 'rows.csv', 'excluded.csv'),
               'checks': ('reproduction_iap_features.csv', 'reproduction_iap_confusion.csv'),
               'ephishgen': ('reproduction_ephishgen.csv', 'scores_ephishgen.npz'),
               'iap': ('scores_iap.npz',),
               'metrics': ('scores.csv.gz', 'results.csv', 'results_primary.csv')}
MISMATCH_FILE = et.MISMATCH_FILE
DEVIATIONS = [
    'External data only: PhishFuzzer (DataPhish/PhishFuzzer 2dd52fd, CC BY-NC 4.0) never enters training, threshold '
    'selection or model selection. IAP thresholds are the run_manifest values; E-PhishGen thresholds are the 1b '
    'validation_results.csv values.',
    'Scope by the seed Source: Manual seeds and the rephrased variants of kept Manual seeds are scored; '
    'Warranted*/Spam Archive* seeds enter only the spam slice (their variants are not scored, variant_out_of_scope); '
    'Nazario, CEAS_08, SpamAssassin.csv, spam_assassin.csv and Kaggle seeds and all their variants are excluded '
    '(source_out_of_scope) because those corpora overlap the IAP training sources or have unclear provenance.',
    'Each record becomes one minimal .eml built with the stdlib email package (compat32), as in phase 3a: Subject '
    '(RFC 2047 when non-ASCII, line breaks collapsed), MIME-Version, Content-Type text/plain utf-8, UTF-8 body. '
    'URL axis: urls (primary) appends the URL-list entries that are not already a substring of Body, one per line '
    'after a blank line; body_only (diagnostic) keeps Body as is. Header axis: sender (primary) sets From = Sender '
    '(a non-ASCII display name is RFC 2047 encoded; an empty Sender or one whose strict email.utils.parseaddr result '
    'has no ASCII address falls back to the constant phase-3a sender) plus the constant phase-3a To/Date; bare '
    '(diagnostic) has no From/To/Date. body_only+bare is comparable with phase 3a strip+bare.',
    'Attachments: the File names are not rendered as MIME attachments, so IAP attachment features see no attachment.',
    'Real mail headers (Received, Message-ID, Reply-To, authentication results) are absent in every variant, which '
    'pushes IAP header features out of the training distribution; E-PhishGen reads only subject and body and its '
    'fields are verified identical across header variants.',
    'Rows overlapping the IAP export (exact preprocess.compute_dedup_key of any variant equal to an export '
    '_dedup_key, or 8-token shingle containment >= 0.8 in one exported text, both sides tokenised with the export '
    'cleaner pipeline_cache._process _clean_text and whitespace split, the larger containment of the urls and '
    'body_only texts), variants of an excluded seed (seed_excluded) and internal duplicates (all four variant keys '
    'equal; the first row is kept) are removed before scoring and listed in excluded.csv. Rows with fewer than 8 '
    'tokens are kept and counted as near_check_skipped.',
    'Spam is outside both detectors label scope (the IAP phishing mode drops spam from training): spam rows are '
    'reported only as spam_flag_rate (spam flagged as phishing) and never enter FPR, recall, precision, F1, ROC-AUC '
    'or AP, which use Phishing (1) and Valid (0) rows only.',
    'seed_agreement is the share of rephrased variants whose predicted label equals the predicted label of their '
    'own seed under the same detector, model and email variant; variants of one seed are not independent, so no '
    'confidence interval is given for it.',
    'IAP scores depend on the Python hash seed (gensim seeds inferred Doc2Vec vectors with hash()); external IAP '
    'scores come from PYTHONHASHSEED=0 only, and the reproduction check gates the engineered columns and the primary '
    'MLP labels as in phase 3a (decision of 2026-11-25).',
    'Do not put these numbers in a table with numbers copied from the PhishFuzzer paper (LLM classifiers, three '
    'classes, different scope).',
]

ConfigMismatch = et.ConfigMismatch
ReproductionFailed = et.ReproductionFailed
file_sha256 = iap.file_sha256
save_json = iap.save_json
save_csv = iap.save_csv


def loaded_code():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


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
# Dữ liệu ngoài và phạm vi
# ---------------------------------------------------------------------------------------------------------------

def _read_pinned(path, pin):
    """Đọc một lần, kiểm kích thước + SHA-256 ghim trên đúng byte đó, rồi parse chỉ như JSON."""
    data = Path(path).read_bytes()
    if len(data) != pin['bytes']:
        raise ConfigMismatch(f'data file {path} has {len(data)} bytes, expected {pin["bytes"]}')
    digest = hashlib.sha256(data).hexdigest()
    if digest != pin['sha256']:
        raise ConfigMismatch(f'data file {path}: SHA-256 {digest} != pinned {pin["sha256"]}')
    records = json.loads(data.decode('utf-8'))
    if not isinstance(records, list) or not records:
        raise ConfigMismatch(f'{path} is not a non-empty JSON list')
    return records


def _check_record(path, index, record, variant):
    def bad(why):
        raise ConfigMismatch(f'{path}: record {index} {why}')
    if not isinstance(record, dict):
        bad('is not an object')
    if type(record.get('No.')) is not int:
        bad('lacks an integer No.')
    if not isinstance(record.get('Body'), str):
        bad('lacks a string Body')
    for key in ('Subject', 'Sender'):
        if record.get(key) is not None and not isinstance(record[key], str):
            bad(f'has a non-string {key}')
    urls = record.get('URL')
    if urls is not None and not (isinstance(urls, list) and all(isinstance(u, str) for u in urls)):
        bad('has a URL that is neither null nor a list of strings')
    if record.get('Type') not in TYPES:
        bad(f'has Type {record.get("Type")!r}, expected one of {TYPES}')
    for key in ('Source', 'Language'):
        if not isinstance(record.get(key), str):
            bad(f'lacks a string {key}')
    if variant:
        if type(record.get('Original_ID')) is not int:
            bad('lacks an integer Original_ID')
        if record.get('Entity_Type') not in ENTITY_TYPES or record.get('Length_Type') not in LENGTH_TYPES:
            bad(f'has Entity_Type/Length_Type {record.get("Entity_Type")!r}/{record.get("Length_Type")!r}')


def load_records(data_dir):
    """(seeds, variants) sau khi kiểm hash ghim (download_phishfuzzer) và cấu trúc từng bản ghi."""
    pins = dlf.pins()
    seeds = _read_pinned(Path(data_dir) / pins['seed']['file'], pins['seed'])
    variants = _read_pinned(Path(data_dir) / pins['rephrased']['file'], pins['rephrased'])
    for name, records, variant in (('seed', seeds, False), ('rephrased', variants, True)):
        path = Path(data_dir) / pins[name]['file']
        for index, record in enumerate(records):
            _check_record(path, index, record, variant)
    numbers = [r['No.'] for r in seeds] + [r['No.'] for r in variants]
    if len(set(numbers)) != len(numbers):
        raise ConfigMismatch('PhishFuzzer No. values are not unique across the two files')
    seed_numbers = {r['No.'] for r in seeds}
    orphans = [r['No.'] for r in variants if r['Original_ID'] not in seed_numbers]
    if orphans:
        raise ConfigMismatch(f'{len(orphans)} rephrased record(s) have an Original_ID that is not a seed; first: '
                             f'{orphans[:5]}')
    return seeds, variants


def source_family(source):
    """manual, warranted, spam_archive (trong phạm vi) hoặc out_of_scope; Source lạ thì dừng."""
    text = str(source).strip()
    if text == 'Manual':
        return 'manual'
    if text.startswith('Warranted'):
        return 'warranted'
    if text.lower().startswith('spam archive '):
        return 'spam_archive'
    if text.startswith(OUT_OF_SCOPE_PREFIXES):
        return 'out_of_scope'
    raise ConfigMismatch(f'unknown PhishFuzzer Source {source!r}: add it to the scope rules before scoring')


def language_slice(language):
    return 'en' if str(language).strip().lower() == 'en' else 'other'


def scope_records(seeds, variants):
    """Mọi bản ghi (seed trước, theo thứ tự file, rồi biến thể) với họ nguồn của seed và quyết định phạm vi.
    Trả về DataFrame: No., kind, Original_ID, Type, Source, seed_Source, seed_family, Language, Entity_Type,
    Length_Type, scope (in_scope | source_out_of_scope | variant_out_of_scope)."""
    by_seed = {r['No.']: r for r in seeds}
    rows = []
    for record in seeds:
        family = source_family(record['Source'])
        if family in ('warranted', 'spam_archive') and record['Type'] != 'Spam':
            raise ConfigMismatch(f'seed {record["No."]} from {record["Source"]!r} has Type {record["Type"]!r}, '
                                 'expected Spam')
        rows.append({'No.': record['No.'], 'kind': 'seed', 'Original_ID': record['No.'], 'Type': record['Type'],
                     'Source': record['Source'], 'seed_Source': record['Source'], 'seed_family': family,
                     'Language': record['Language'], 'Entity_Type': None, 'Length_Type': None,
                     'scope': 'source_out_of_scope' if family == 'out_of_scope' else 'in_scope'})
    for record in variants:
        seed = by_seed[record['Original_ID']]
        family = source_family(seed['Source'])
        scope = {'manual': 'in_scope', 'out_of_scope': 'source_out_of_scope'}.get(family, 'variant_out_of_scope')
        rows.append({'No.': record['No.'], 'kind': 'rephrased', 'Original_ID': record['Original_ID'],
                     'Type': record['Type'], 'Source': record['Source'], 'seed_Source': seed['Source'],
                     'seed_family': family, 'Language': record['Language'], 'Entity_Type': record['Entity_Type'],
                     'Length_Type': record['Length_Type'], 'scope': scope})
    return pd.DataFrame(rows)


def scope_counts(scope):
    """Bảng đếm theo kind × họ nguồn × Type × phạm vi (cho --list-scope và manifest)."""
    frame = scope.assign(source_group=scope.seed_Source.str.replace(r'\s+(?:Line|Email)\s+\d+$', '', regex=True))
    return (frame.groupby(['kind', 'seed_family', 'source_group', 'Type', 'scope'], dropna=False).size()
            .rename('n').reset_index())


# ---------------------------------------------------------------------------------------------------------------
# Biến thể và .eml
# ---------------------------------------------------------------------------------------------------------------

def append_urls(body, urls):
    """(body, số URL đã thêm): URL trong danh sách mà chưa là chuỗi con của Body được thêm sau một dòng trống, mỗi
    URL một dòng, không lặp."""
    missing = []
    for url in urls or ():
        url = re.sub(r'\s+', ' ', str(url)).strip()
        if url and url not in body and url not in missing:
            missing.append(url)
    if not missing:
        return body, 0
    return body.rstrip('\r\n') + '\n\n' + '\n'.join(missing) + '\n', len(missing)


def sender_header(sender):
    """(giá trị From, trạng thái): ok (giữ nguyên chuỗi ASCII), encoded (tên hiển thị không ASCII, mã hoá RFC 2047),
    missing hoặc unparsable (dùng người gửi cố định của 3a)."""
    from email.utils import formataddr, parseaddr
    text = re.sub(r'\s*[\r\n]+\s*', ' ', sender or '').strip()
    if not text:
        return FALLBACK_SENDER, 'missing'
    name, address = parseaddr(text)
    if '@' not in address or not address.isascii() or any(c.isspace() for c in address):
        return FALLBACK_SENDER, 'unparsable'
    if text.isascii():
        return text, 'ok'
    return formataddr((name, address), charset='utf-8'), 'encoded'


def build_eml(subject, body, header, sender=None):
    """.eml tối thiểu như et.build_eml (compat32, Subject không gập dòng, body UTF-8 8-bit). header sender: From =
    sender (đã qua sender_header) cùng To/Date cố định của 3a; bare: chỉ Subject, MIME-Version, Content-Type."""
    import email.generator
    import email.message
    import email.policy
    from email.header import Header
    if header not in HEADER_AXIS:
        raise ValueError(f'unknown header variant {header!r}')
    subject = re.sub(r'\s*[\r\n]+\s*', ' ', subject or '').strip()
    msg = email.message.Message()
    if header == 'sender':
        if not sender or not sender.isascii() or re.search(r'[\r\n]', sender):
            raise ValueError('sender must be an ASCII header value from sender_header()')
        msg['From'] = sender
        for name, value in CONSTANT_HEADERS:
            msg[name] = value
    msg['Subject'] = subject if subject.isascii() else Header(subject, 'utf-8')
    msg['MIME-Version'] = '1.0'
    msg['Content-Type'] = 'text/plain; charset="utf-8"'
    msg.set_payload(body.encode('utf-8', 'surrogatepass').decode('ascii', 'surrogateescape'))
    buffer = io.BytesIO()
    email.generator.BytesGenerator(buffer, mangle_from_=False, maxheaderlen=0,
                                   policy=email.policy.compat32.clone(linesep='\n')).flatten(msg)
    return buffer.getvalue()


def record_emails(record):
    """({(url, header): bytes}, thống kê) của một bản ghi."""
    subject = record.get('Subject') or ''
    body_with_urls, appended = append_urls(record['Body'], record.get('URL'))
    sender, status = sender_header(record.get('Sender'))
    bodies = {'urls': body_with_urls, 'body_only': record['Body']}
    emails = {(u, h): build_eml(subject, bodies[u], h, sender) for u, h in VARIANTS}
    return emails, {'urls_listed': len(record.get('URL') or ()), 'urls_appended': appended, 'sender_status': status}


def read_emails(path, rows):
    """{(No., url, header): bytes} của các dòng cần, đọc từ emails.zip của chính run này."""
    with zipfile.ZipFile(path) as archive:
        return {(row, u, h): archive.read(et.member_name(row, u, h)) for row in rows for u, h in VARIANTS}


# ---------------------------------------------------------------------------------------------------------------
# Loại trùng với IAP và trùng nội bộ
# ---------------------------------------------------------------------------------------------------------------

def _clean_texts(raws):
    """_clean_text của pipeline_cache._process cho từng email (cùng bộ làm sạch đã tạo text_<split>.jsonl.gz)."""
    out = []
    for text, _, error in et._iap_features(raws):
        if error is not None:
            raise RuntimeError(f'IAP preprocessing failed on an external email: {error}')
        out.append(text)
    return out


def near_overlap(export, tokens):
    """tokens: {khoá: [token]} (đã làm sạch như export, tách theo khoảng trắng). Mỗi khoá: tỉ lệ shingle 8 token của
    nó có trong MỘT text đã export, lấy text khớp nhiều nhất. Trả về ({khoá: (tỉ lệ, RecordId, Source, split)},
    {khoá: số shingle})."""
    shingles, pairs, index = {}, set(), defaultdict(list)
    for key, words in tokens.items():
        shingles[key] = et.shingle_set(words)
        for i in range(len(words) - SHINGLE + 1):
            pairs.add((words[i], words[i + 1]))  # lọc nhanh, chính xác: shingle khớp thì cặp đầu cũng khớp
        for digest in shingles[key]:
            index[digest].append(key)
    best = {}
    for split in SPLITS:
        meta = pd.read_csv(Path(export) / f'{split}_metadata.csv', usecols=['RecordId', 'Source'], dtype=str,
                           keep_default_na=False)
        started, lines = time.time(), 0
        with gzip.open(Path(export) / f'text_{split}.jsonl.gz', 'rt', encoding='utf-8') as handle:
            for line_number, line in enumerate(handle):
                lines += 1
                words = json.loads(line).split()
                hits = {}
                for j in range(len(words) - SHINGLE + 1):
                    if (words[j], words[j + 1]) not in pairs:
                        continue
                    digest = et.shingle_digest(words[j:j + SHINGLE])
                    for key in index.get(digest, ()):
                        hits.setdefault(key, set()).add(digest)
                for key, found in hits.items():
                    fraction = len(found) / len(shingles[key])
                    if fraction > best.get(key, (0.0,))[0]:
                        best[key] = (fraction, meta.RecordId.iat[line_number], meta.Source.iat[line_number], split)
        if lines != len(meta):
            raise ConfigMismatch(f'text_{split}.jsonl.gz has {lines} rows, {split}_metadata.csv {len(meta)}')
        print(f'  near check {split}: {lines} exported texts, {time.time() - started:.0f} s', flush=True)
    return best, {key: len(s) for key, s in shingles.items()}


EXCLUDED_COLUMNS = ['No.', 'kind', 'Original_ID', 'Type', 'Source', 'seed_Source', 'Language', 'reason',
                    'matched_variant', 'containment', 'matched_RecordId', 'matched_Source', 'matched_split',
                    'duplicate_of', 'seed_reason']


def find_overlaps(built, variant_keys, best, sizes, export):
    """built: dòng trong phạm vi (seed trước biến thể). Theo thứ tự: exact (khoá dedup của biến thể bất kỳ trùng
    _dedup_key export), near (tỉ lệ chứa ≥ 0,8, lớn nhất của hai text urls/body_only), seed_excluded (biến thể của
    seed đã bị loại), trùng nội bộ (cả bốn khoá bằng nhau; giữ dòng đầu). Trả về (rows, excluded)."""
    keys = et.export_keys(export)
    rows, excluded, seen, reasons = [], [], {}, {}
    for record in built.to_dict('records'):
        number = record['No.']
        candidates = [(best.get((number, u), (0.0, None, None, None)), u) for u in URL_AXIS]
        (fraction, record_id, source, split), variant = max(candidates, key=lambda c: c[0][0])
        shingle_count = max(sizes[(number, u)] for u in URL_AXIS)
        info = {**{k: record[k] for k in ('No.', 'kind', 'Original_ID', 'Type', 'seed_family', 'Language',
                                         'Entity_Type', 'Length_Type', 'urls_listed', 'urls_appended',
                                         'sender_status')},
                'Lang': language_slice(record['Language']), 'near_shingles': shingle_count,
                'near_check_skipped': shingle_count == 0, 'near_best_containment': fraction,
                'near_best_variant': variant if fraction > 0 else None, 'near_best_split': split}
        reason = None
        for u, h in VARIANTS:
            match = keys.get(variant_keys[(number, u, h)])
            if match is not None:
                reason = {'reason': 'exact_iap', 'matched_variant': f'{u}_{h}', 'matched_RecordId': match[0],
                          'matched_Source': match[1], 'matched_split': match[2]}
                break
        if reason is None and fraction >= NEAR_THRESHOLD:
            reason = {'reason': 'near_iap', 'matched_variant': variant, 'containment': fraction,
                      'matched_RecordId': record_id, 'matched_Source': source, 'matched_split': split}
        if reason is None and record['kind'] == 'rephrased' and reasons.get(record['Original_ID']) is not None:
            reason = {'reason': 'seed_excluded', 'seed_reason': reasons[record['Original_ID']]}
        if reason is None:
            identity = tuple(variant_keys[(number, u, h)] for u, h in VARIANTS)
            if identity in seen:
                reason = {'reason': 'internal_duplicate', 'duplicate_of': seen[identity]}
            else:
                seen[identity] = number
        reasons[number] = None if reason is None else reason['reason']
        info.update({'kept': reason is None, 'reason': reasons[number]})
        rows.append(info)
        if reason is not None:
            excluded.append({**{k: record[k] for k in ('No.', 'kind', 'Original_ID', 'Type', 'Source', 'seed_Source',
                                                      'Language')}, **reason})
    return pd.DataFrame(rows), pd.DataFrame(excluded, columns=EXCLUDED_COLUMNS)


def run_prepare(output, seeds, variants, export, workers):
    """Bước 1: phạm vi, .eml (emails.zip), loại trùng (rows.csv, excluded.csv)."""
    output = Path(output)
    scope = scope_records(seeds, variants)
    by_number = {r['No.']: r for r in seeds + variants}
    built = scope[scope.scope == 'in_scope'].reset_index(drop=True)
    emails, stats = {}, []
    for number in built['No.']:
        record_variants, info = record_emails(by_number[number])
        for (u, h), raw in record_variants.items():
            emails[(int(number), u, h)] = raw
        stats.append(info)
    built = pd.concat([built, pd.DataFrame(stats)], axis=1)
    et.write_emails_zip(output / 'emails.zip', emails)
    print(f'  {len(built)} in-scope records x {len(VARIANTS)} variants written to emails.zip', flush=True)
    order = sorted(emails)
    variant_keys = dict(zip(order, et.parallel_map(et._dedup_keys, [emails[k] for k in order], workers)))
    text_order = [(int(n), u) for n in built['No.'] for u in URL_AXIS]
    started = time.time()
    texts = et.parallel_map(_clean_texts, [emails[(n, u, PRIMARY_VARIANT[1])] for n, u in text_order], workers,
                            chunk=16)
    print(f'  cleaned {len(texts)} texts with the export cleaner, {time.time() - started:.0f} s', flush=True)
    best, sizes = near_overlap(export, {key: text.split() for key, text in zip(text_order, texts)})
    rows, excluded = find_overlaps(built, variant_keys, best, sizes, export)
    out_of_scope = scope[scope.scope != 'in_scope'].rename(columns={'scope': 'reason'})
    excluded = pd.concat([out_of_scope[[c for c in EXCLUDED_COLUMNS if c in out_of_scope]], excluded],
                         ignore_index=True)[EXCLUDED_COLUMNS]
    for column in ('Original_ID', 'duplicate_of'):
        excluded[column] = excluded[column].astype('Int64')
    save_csv(output / 'rows.csv', rows)
    save_csv(output / 'excluded.csv', excluded)
    return overlap_summary(scope, rows, excluded)


def overlap_summary(scope, rows, excluded):
    kept = rows[rows.kept]

    def counts(frame, *columns):
        return {'|'.join(str(v) for v in (k if isinstance(k, tuple) else (k,))): int(v)
                for k, v in frame.groupby(list(columns), dropna=False).size().sort_index().items()}
    seeds_kept = kept[kept.kind == 'seed']
    return {'records': {'seed': int((scope.kind == 'seed').sum()), 'rephrased': int((scope.kind == 'rephrased').sum())},
            'scope': counts(scope, 'kind', 'scope'),
            'built': int(len(rows)), 'kept': int(len(kept)), 'excluded': int(len(excluded)),
            'excluded_by_reason': {str(k): int(v) for k, v in excluded.reason.value_counts().sort_index().items()},
            'near_check_skipped': int(rows.near_check_skipped.sum()),
            'near_check_skipped_kept': int(kept.near_check_skipped.sum()),
            'near_max_containment_kept': float(kept.near_best_containment.max()) if len(kept) else None,
            'kept_manual_seed_by_type': counts(seeds_kept[seeds_kept.seed_family == 'manual'], 'Type'),
            'kept_spam_by_family': counts(seeds_kept[seeds_kept.Type == 'Spam'], 'seed_family'),
            'kept_rephrased_by_type': counts(kept[kept.kind == 'rephrased'], 'Type'),
            'kept_by_language': counts(kept, 'kind', 'Lang'),
            'sender_status': counts(rows, 'kind', 'sender_status'),
            'rows_with_urls_appended': counts(rows[rows.urls_appended > 0], 'kind', 'Type'),
            'rows_with_url_list': counts(rows[rows.urls_listed > 0], 'kind', 'Type')}


# ---------------------------------------------------------------------------------------------------------------
# E-PhishGen và IAP
# ---------------------------------------------------------------------------------------------------------------

def external_fields(emails, rows, workers):
    """{url: (subjects, texts)} theo thứ tự rows; field phải giống hệt giữa các biến thể header."""
    order = [(row, u, h) for row in rows for u, h in VARIANTS]
    fields = dict(zip(order, et.parallel_map(et._fields_batch, [emails[k] for k in order], workers)))
    different = [(row, u) for row in rows for u in URL_AXIS if len({fields[(row, u, h)] for h in HEADER_AXIS}) != 1]
    if different:
        raise ConfigMismatch(f'E-PhishGen fields differ across header variants for {len(different)} '
                             f'(row, url variant) pair(s); first: {different[:5]}')
    return {u: ([fields[(row, u, HEADER_AXIS[0])][0] for row in rows],
                [fields[(row, u, HEADER_AXIS[0])][1] for row in rows]) for u in URL_AXIS}


def run_ephishgen(output, tfidf_run, tfidf, export, emails, rows, workers, seed):
    """Bước 3: field ngoài (giống hệt giữa header), fit lại 5 model như 1b, kiểm điểm test, rồi mới lưu điểm dữ liệu
    ngoài (scores_ephishgen.npz, khoá <model>__<url>)."""
    output = Path(output)
    print('  extracting E-PhishGen fields of the external emails', flush=True)
    fields = external_fields(emails, rows, workers)
    external = {u: iap.build_features(*fields[u]) for u in URL_AXIS}
    metas = iap.load_metadata(export)
    frames = {}
    for split in ('train', 'test'):
        subjects, texts = iap.load_fields(tfidf_run, split, metas[split])
        frames[split] = iap.build_features(subjects, texts)
        del subjects, texts
        print(f'  1b {split}: features built ({len(frames[split])} rows)', flush=True)
    labels = {split: metas[split].Class.to_numpy(dtype=int) for split in ('train', 'test')}
    results = et.refit_and_score(frames, labels, external, seed)
    del frames
    reference = et.read_reference_scores(Path(tfidf_run) / 'test_scores.csv.gz', metas['test'])
    summary, mismatches = et.compare_reference({n: r['test_scores'] for n, r in results.items()}, reference,
                                               tfidf['thresholds'])
    save_csv(output / 'reproduction_ephishgen.csv', summary)
    print(summary.to_string(index=False), flush=True)
    if not summary.passed.all():
        save_csv(output / MISMATCH_FILE, mismatches.assign(check='ephishgen_test_scores'))
        raise ReproductionFailed(f'E-PhishGen refit does not reproduce the 1b test scores for '
                                 f'{list(summary.Model[~summary.passed])} (rows listed in {output / MISMATCH_FILE})')
    (output / MISMATCH_FILE).unlink(missing_ok=True)
    arrays = {f'{name}__{u}': np.asarray(result['external'][u], dtype=np.float64)
              for name, result in results.items() for u in URL_AXIS}
    arrays['rows'] = np.asarray(rows, dtype=np.int64)
    et._save_npz(output / 'scores_ephishgen.npz', arrays)
    return {'models': {name: {k: v for k, v in result.items() if k not in ('test_scores', 'external')}
                       for name, result in results.items()},
            'thresholds': tfidf['thresholds'],
            'reproduction': summary.to_dict('records'),
            'external_empty_subject': {u: int(sum(not s.strip() for s in fields[u][0])) for u in URL_AXIS},
            'external_empty_text': {u: int(sum(not t.strip() for t in fields[u][1])) for u in URL_AXIS}}


def run_iap(output, iap_run, manifest, emails, rows, workers):
    """Bước 4: vector IAP của từng biến thể, 9 classifier ở ngưỡng manifest (scores_iap.npz, khoá
    <model>__<url>__<header>)."""
    from evaluate import positive_scores
    output = Path(output)
    vectorizer = et.IapVectorizer(iap_run, manifest)
    blocks = []
    for u, h in VARIANTS:
        started = time.time()
        features = et.parallel_map(et._iap_features, [emails[(row, u, h)] for row in rows], workers, chunk=16)
        blocks.append(vectorizer.transform(features))
        print(f'  {u}/{h}: {len(rows)} vectors, {time.time() - started:.0f} s', flush=True)
    X = np.vstack(blocks)
    arrays = {'rows': np.asarray(rows, dtype=np.int64)}
    for name, config in manifest['models'].items():
        started = time.time()
        model = et.load_iap_model(iap_run, config)
        scores = positive_scores(model, X)
        del model
        for k, (u, h) in enumerate(VARIANTS):
            arrays[f'{name}__{u}__{h}'] = scores[k * len(rows):(k + 1) * len(rows)]
        print(f'  {name}: scored in {time.time() - started:.0f} s', flush=True)
    et._save_npz(output / 'scores_iap.npz', arrays)
    return {'thresholds': et.read_iap_thresholds(manifest), 'selected_model': manifest['selected_model'],
            'inference_epochs': vectorizer.epochs}


# ---------------------------------------------------------------------------------------------------------------
# Số liệu
# ---------------------------------------------------------------------------------------------------------------

ROW_COLUMNS = ['No.', 'kind', 'Original_ID', 'Type', 'seed_family', 'Language', 'Lang', 'Entity_Type', 'Length_Type']


def score_table(rows_frame, iap_scores, ephishgen_scores, iap_models):
    """scores.csv.gz: mỗi dòng giữ lại × biến thể một dòng, một cột điểm cho mỗi Detector × Model."""
    kept = rows_frame[rows_frame.kept].reset_index(drop=True)
    rows = kept['No.'].to_numpy(dtype=np.int64)
    for scores in (iap_scores, ephishgen_scores):
        if not np.array_equal(scores['rows'], rows):
            raise ConfigMismatch('stored scores are not aligned with rows.csv')
    parts = []
    for u, h in VARIANTS:
        part = kept[ROW_COLUMNS].copy()
        part['url'], part['header'] = u, h
        for name in iap_models:
            part[f'IAP:{name}'] = iap_scores[f'{name}__{u}__{h}']
        for name in eb.MODELS:
            part[f'EPhishGen:{name}'] = ephishgen_scores[f'{name}__{u}']
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def slice_metrics(types, scores, threshold, seed_scores=None):
    """FPR (Valid) và recall (Phishing) kèm khoảng Wilson, precision/F1/ROC-AUC/AP chỉ trên Phishing ∪ Valid (qua
    et.rate_metrics); spam_flag_rate (spam bị gắn cờ phishing) kèm khoảng Wilson, tách khỏi FPR; seed_agreement khi
    có điểm của seed tương ứng. Ngưỡng được truyền vào, không bao giờ chọn ở đây."""
    types = np.asarray(types, dtype=object)
    scores = np.asarray(scores, dtype=float)
    labelled = types != 'Spam'
    base = et.rate_metrics((types[labelled] == 'Phishing').astype(int), scores[labelled], threshold)
    spam = types == 'Spam'
    n_spam = int(spam.sum())
    flagged = int((scores[spam] >= threshold).sum())
    spam_ci = et.wilson(flagged, n_spam)
    out = {'n': int(len(types)), 'n_valid': base['n_legitimate'], 'TN': base['TN'], 'FP': base['FP'],
           'FPR': base['FPR'], 'FPR_ci_low': base['FPR_ci_low'], 'FPR_ci_high': base['FPR_ci_high'],
           'n_phishing': base['n_phishing'], 'TP': base['TP'], 'FN': base['FN'], 'recall': base['recall'],
           'recall_ci_low': base['recall_ci_low'], 'recall_ci_high': base['recall_ci_high'],
           'n_spam': n_spam, 'spam_flagged': flagged, 'spam_flag_rate': flagged / n_spam if n_spam else None,
           'spam_flag_rate_ci_low': spam_ci[0], 'spam_flag_rate_ci_high': spam_ci[1],
           'precision': base['precision'], 'F1': base['F1'], 'ROC-AUC': base['ROC-AUC'], 'AP': base['AP'],
           'n_seed_pairs': None, 'seed_agreed': None, 'seed_agreement': None, 'threshold': threshold}
    if seed_scores is not None:
        seed_scores = np.asarray(seed_scores, dtype=float)
        if np.isnan(seed_scores).any():
            raise ConfigMismatch('a rephrased row has no kept seed score')
        agreed = int(((scores >= threshold) == (seed_scores >= threshold)).sum())
        out.update({'n_seed_pairs': int(len(scores)), 'seed_agreed': agreed,
                    'seed_agreement': agreed / len(scores) if len(scores) else None})
    return out


def slice_mask(part, slice_name, subslice):
    kind, family, types = part.kind.to_numpy(), part.seed_family.to_numpy(), part.Type.to_numpy()
    if slice_name == 'manual_seed':
        return (kind == 'seed') & (family == 'manual')
    if slice_name == 'spam':
        mask = (kind == 'seed') & (types == 'Spam')
        return mask if subslice == 'all' else mask & (family == subslice)
    if slice_name == 'rephrased':
        mask = kind == 'rephrased'
        if subslice == 'all':
            return mask
        axis, value = subslice.split(':', 1)
        column = part.Entity_Type if axis == 'entity' else part.Length_Type
        return mask & (column.to_numpy() == value)
    raise ValueError(f'unknown slice {slice_name!r}')


def results_table(scores, thresholds, primary_models):
    """results.csv: Detector × Model × url × header × Slice × Subslice × Language."""
    out = []
    for detector in DETECTORS:
        for model, threshold in thresholds[detector].items():
            column = f'{detector}:{model}'
            for u, h in VARIANTS:
                part = scores[(scores.url == u) & (scores.header == h)]
                seed_score = part[part.kind == 'seed'].set_index('No.')[column]
                origin = part.Original_ID.map(seed_score).to_numpy(dtype=float)
                for slice_name, subslice in SLICES:
                    mask = slice_mask(part, slice_name, subslice)
                    for language in LANGUAGES:
                        chosen = mask & ((part.Lang == 'en').to_numpy() if language == 'en' else True)
                        subset = part[chosen]
                        metrics = slice_metrics(subset.Type.to_numpy(), subset[column].to_numpy(), threshold,
                                                origin[chosen] if slice_name == 'rephrased' else None)
                        out.append({'Detector': detector, 'Model': model, 'url': u, 'header': h, 'Slice': slice_name,
                                    'Subslice': subslice, 'Language': language, **metrics,
                                    'primary': bool(model == primary_models[detector] and (u, h) == PRIMARY_VARIANT)})
    return pd.DataFrame(out)


PRIMARY_COLUMNS = ['Detector', 'Model', 'url', 'header', 'Slice', 'Subslice', 'Language', 'n', 'n_valid', 'FP',
                   'FPR', 'FPR_ci_low', 'FPR_ci_high', 'n_phishing', 'TP', 'recall', 'recall_ci_low',
                   'recall_ci_high', 'n_spam', 'spam_flagged', 'spam_flag_rate', 'spam_flag_rate_ci_low',
                   'spam_flag_rate_ci_high', 'ROC-AUC', 'AP', 'n_seed_pairs', 'seed_agreement', 'threshold']


def read_rows(output):
    frame = pd.read_csv(Path(output) / 'rows.csv', dtype={'Language': str, 'Lang': str, 'Type': str,
                                                         'Entity_Type': str, 'Length_Type': str}, keep_default_na=False)
    frame['kept'] = frame.kept.astype(str) == 'True'
    return frame


def run_metrics(output, thresholds, primary_models, iap_models):
    output = Path(output)
    rows_frame = read_rows(output)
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
    primary = results[results.primary][PRIMARY_COLUMNS]
    save_csv(output / 'results_primary.csv', primary)
    return primary


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def config_record(data_dir, export_hashes, iap_hashes, tfidf_hashes, seed):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    return {'kind': 'external_test', 'dataset': DATASET, 'definition_version': DEFINITION_VERSION,
            'data': {'directory': Path(data_dir).name, 'repo': dlf.REPO, 'commit': dlf.COMMIT,
                     'files': dlf.pins(), 'license': dlf.LICENSE},
            'export_sha256': export_hashes, 'iap_run_sha256': iap_hashes, 'tfidf_run_sha256': tfidf_hashes,
            'scope': {'in_scope_seeds': ['Manual', 'Warranted*', 'Spam Archive*'],
                      'scored_variants': 'rephrased variants of kept Manual seeds',
                      'out_of_scope_prefixes': list(OUT_OF_SCOPE_PREFIXES), 'unknown_source': 'refused'},
            'variants': {'url': list(URL_AXIS), 'header': list(HEADER_AXIS), 'primary': list(PRIMARY_VARIANT),
                         'diagnostic': list(DIAGNOSTIC_VARIANT), 'fallback_sender': FALLBACK_SENDER,
                         'constant_headers': [list(h) for h in CONSTANT_HEADERS], 'attachments_rendered': False},
            'overlap': {'shingle': SHINGLE, 'near_threshold': NEAR_THRESHOLD, 'hash': 'blake2b-64',
                        'tokens': 'pipeline_cache._process _clean_text, whitespace split',
                        'near_texts': list(URL_AXIS), 'order': ['exact_iap', 'near_iap', 'seed_excluded',
                                                                'internal_duplicate']},
            'reproduction': {'iap_sample': et.REPRO_SAMPLE, 'iap_seed': et.REPRO_SEED,
                             'iap_engineered_atol': et.REPRO_ATOL, 'iap_doc2vec_gated': False,
                             'iap_gate_primary_labels': True, 'ephishgen_atol': et.EPHISHGEN_ATOL},
            'slices': [list(s) for s in SLICES], 'languages': list(LANGUAGES),
            'seed': int(seed), 'ephishgen_primary': EPHISHGEN_PRIMARY,
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'code_sha256': loaded_code(), 'versions': et.library_versions(),
            'upstream': {'repo': eb.UPSTREAM_REPO, 'commit': eb.UPSTREAM_COMMIT, 'paper': eb.PAPER}}


def list_scope(data_dir):
    seeds, variants = load_records(data_dir)
    counts = scope_counts(scope_records(seeds, variants))
    with pd.option_context('display.max_rows', None, 'display.width', 200):
        print(counts.to_string(index=False))
    totals = counts.groupby(['kind', 'scope']).n.sum()
    print(totals.to_string())
    return 0


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Chấm bộ phát hiện IAP và E-PhishGen đã đóng băng trên PhishFuzzer')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA,
                        help='Thư mục chứa hai file JSON đã kiểm (download_phishfuzzer.py)')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Thư mục train.py --features-only (v6)')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đã đóng băng (chỉ đọc)')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run 1b ephishgen_iap.py (chỉ đọc)')
    parser.add_argument('--output', type=Path, help='Thư mục mới runs/<YYYY-MM-DD>_external_test/phishfuzzer')
    parser.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                        help='Số tiến trình parse email (không đổi kết quả)')
    parser.add_argument('--list-scope', action='store_true',
                        help='Chỉ in số bản ghi theo nguồn/loại/phạm vi rồi thoát (không cần model)')
    args = parser.parse_args(argv)
    if args.list_scope:
        try:
            return list_scope(args.data)
        except (ConfigMismatch, OSError, ValueError) as exc:
            print(f'Refused: {exc}', file=sys.stderr)
            return 2
    if args.output is None:
        parser.error('--output is required unless --list-scope is given')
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
        seeds, variants = load_records(args.data)
        et.refuse_overlapping_output(output, args.export, args.iap_run, args.tfidf_run, args.data)
        export_hashes = iap.check_export(args.export)
        export_pins = {**export_hashes, **et.check_export_text(args.export),
                       'features_manifest.json': file_sha256(Path(args.export) / 'features_manifest.json')}
        config = config_record(args.data, export_pins, et.iap_pins(args.iap_run), et.tfidf_pins(args.tfidf_run),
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
                'environment': {**et.library_versions(), **git_state(), 'cpu_count': os.cpu_count(),
                                'workers': args.workers},
                'deviations': DEVIATIONS, 'stages': {}}
    try:
        print(f'{state} run in {output}', flush=True)
        stages = manifest['stages']
        stages['prepare'] = et.load_stage(output, 'prepare')
        if stages['prepare'] is None:
            print('Stage prepare: scope, variants, .eml, overlap removal', flush=True)
            began = time.time()
            stages['prepare'] = finish_stage(output, 'prepare', run_prepare(output, seeds, variants, args.export,
                                                                            args.workers), began)
        overlap = {k: v for k, v in stages['prepare'].items() if k not in ('outputs_sha256', 'seconds', 'finished')}
        manifest['overlap'] = overlap
        print(f'  kept {overlap["kept"]} of {overlap["built"]} in-scope rows; excluded {overlap["excluded_by_reason"]}; '
              f'near_check_skipped {overlap["near_check_skipped"]}', flush=True)
        del seeds, variants
        # Kiểm tĩnh (hash, chữ ký, ngưỡng) chạy mỗi lần: rẻ, và bảo vệ cả khi chạy tiếp.
        iap_manifest = et.check_iap_static(args.iap_run)
        tfidf = et.check_tfidf_static(args.tfidf_run, export_hashes)
        thresholds = {'IAP': et.read_iap_thresholds(iap_manifest), 'EPhishGen': tfidf['thresholds']}
        primary_models = {'IAP': iap_manifest['selected_model'], 'EPhishGen': EPHISHGEN_PRIMARY}
        manifest.update({'thresholds': thresholds, 'primary_models': primary_models})
        stages['checks'] = et.load_stage(output, 'checks')
        if stages['checks'] is None:
            print('Stage checks: IAP reproduction', flush=True)
            began = time.time()
            stages['checks'] = finish_stage(output, 'checks', et.run_checks(output, args.iap_run, iap_manifest,
                                                                            args.workers), began)
        rows_frame = read_rows(output)
        rows = [int(r) for r in rows_frame.loc[rows_frame.kept, 'No.']]
        emails = None
        stages['ephishgen'] = et.load_stage(output, 'ephishgen')
        if stages['ephishgen'] is None:
            print('Stage ephishgen: refit as 1b, reproduce test scores, then score external emails', flush=True)
            began = time.time()
            emails = read_emails(output / 'emails.zip', rows)
            stages['ephishgen'] = finish_stage(output, 'ephishgen', run_ephishgen(
                output, args.tfidf_run, tfidf, args.export, emails, rows, args.workers, train.SEED), began)
        stages['iap'] = et.load_stage(output, 'iap')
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
        view = primary[(primary.Subslice == 'all')]
        print(view[['Detector', 'Model', 'Slice', 'Language', 'n_valid', 'FPR', 'FPR_ci_low', 'FPR_ci_high',
                    'n_phishing', 'recall', 'recall_ci_low', 'recall_ci_high', 'n_spam', 'spam_flag_rate',
                    'seed_agreement']].to_string(index=False), flush=True)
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


def finish_stage(output, stage, info, started):
    """Như et.finish_stage nhưng với STAGE_FILES của 3b (et.load_stage đọc lại được bản ghi này)."""
    record = {**info, 'outputs_sha256': {name: file_sha256(Path(output) / name) for name in STAGE_FILES[stage]},
              'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
    save_json(et.stage_path(output, stage), record)  # dấu hiệu bước đã xong
    return record


if __name__ == '__main__':
    sys.exit(main())
