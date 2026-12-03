"""Tăng cường dữ liệu train của IAP bằng email bỏ header / bỏ link, rồi so model mới với run IAP đã đóng băng.

Spec: _bmad-output/implementation-artifacts/spec-augmented-training.md. Hai lệnh con:

build-export (.venv311): đọc lại email thô của train và test v6 (ephishgen_iap.iter_split_raw, khoá dedup phải khớp),
    biến đổi mỗi dòng train với xác suất 0,5 (none/strip_headers/strip_links/both = 0,5/1/6/1/6/1/6, rút từng dòng bằng
    np.random.default_rng(0)), trích lại feature và text sạch của dòng đã đổi bằng pipeline_cache._process, và ghi một
    export mới cho train.py --from-features: train cùng RecordId/nhãn, validation và test chép nguyên byte từ v6, cộng
    test_transformed/<biến đổi>/ cho mọi dòng test (chỉ để so sánh, không bao giờ train hay chọn ngưỡng).

    .venv311/Scripts/python.exe augment_training.py build-export --output runs/<YYYY-MM-DD>_augment_export \\
        [--export runs/2026-11-08_features_v6] [--workers N] (mặc định ephishgen_iap.default_workers(): min(4, số CPU))

    Sau đó (cấu hình cố định trong spec, không đổi sau khi xem kết quả tập ngoài):
    PYTHONHASHSEED=0 .venv/Scripts/python.exe train.py --from-features runs/<...>_augment_export --output runs/<...>_augment_train
    .venv/Scripts/python.exe evaluate.py --run runs/<...>_augment_train
    .venv311/Scripts/python.exe external_test.py --iap-run runs/<...>_augment_train --output runs/<...>_external_test_augment/ephishllm
    .venv311/Scripts/python.exe phishfuzzer_test.py --iap-run runs/<...>_augment_train --output runs/<...>_external_test_augment/phishfuzzer

compare (.venv311): model mới − IAP đóng băng (MLP là chính, cộng model chọn trên validation của mỗi run), mỗi model ở
    ngưỡng run_manifest của nó: (1) test v6, (2) từng bản test đã biến đổi, (3) mọi biến thể × lát của 3a/3b. Khoảng 95%
    từ 1.000 lần bootstrap cụm seed 0 (block_ablation.cluster_weights/WeightedArm), McNemar chính xác.

    .venv311/Scripts/python.exe augment_training.py compare --augment-run runs/<...>_augment_train \\
        --external-augment runs/<...>_external_test_augment --output runs/<YYYY-MM-DD>_augment_compare \\
        [--iap-run runs/2026-11-08_baseline_v6_local] [--ephishllm-run ...] [--phishfuzzer-run ...] [--workers N]

Cả hai lệnh tự chạy lại dưới PYTHONHASHSEED=0, chỉ ghi vào thư mục mới hoặc rỗng (không chạy tiếp), và từ chối (exit 2)
trước khi ghi kết quả khi đầu vào không khớp. Bản test đã biến đổi là bằng chứng trong phân phối, không phải tập ngoài.
"""
import argparse
import base64
import codecs
import gzip
import io
import json
import os
import platform
import quopri
import shutil
import subprocess
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import distilbert_external as dx
import ephishgen_iap as iap
import external_test as et
import phishfuzzer_test as pf

BASE_DIR = Path(__file__).resolve().parent
VERSION = 1  # Tăng khi đổi phép biến đổi/cách so sánh: thư mục cũ không còn cùng cấu hình.
CONFIG = 'run_config.json'
EXPORT_KIND = 'augment_export'
COMPARE_KIND = 'augment_compare'
DEFAULT_EXPORT = Path('runs/2026-11-08_features_v6')
DEFAULT_IAP_RUN = et.DEFAULT_IAP_RUN
DEFAULT_EPHISHLLM_RUN = dx.DEFAULT_EPHISHLLM_RUN
DEFAULT_PHISHFUZZER_RUN = dx.DEFAULT_PHISHFUZZER_RUN
# Script này và mọi module của dự án mà nó import (distilbert_external.CODE_FILES đã gồm các import gián tiếp).
CODE_FILES = ('augment_training.py',) + tuple(dx.CODE_FILES)
SPLITS = iap.SPLITS
FEATURE_EXPORT = 'features_manifest.json'

# Phép biến đổi (Decision Q1 của spec: thay thế, không thêm dòng).
TRANSFORMS = ('none', 'strip_headers', 'strip_links', 'both')
TRANSFORM_PROBABILITIES = (0.5, 1 / 6, 1 / 6, 1 / 6)
ASSIGN_SEED = 0
TEST_TRANSFORMS = TRANSFORMS[1:]
KEEP_HEADERS = ('subject', 'mime-version', 'content-type', 'content-transfer-encoding')
TRANSFORM_RULE = {
    'transforms': list(TRANSFORMS), 'probabilities': list(TRANSFORM_PROBABILITIES),
    'assignment': 'np.random.default_rng(0).choice(4, size=n_train, p=probabilities), one draw per train row in '
                  'train_metadata.csv order (replace, not add)',
    'strip_headers': 'email compat32 parse of the raw bytes; keep only the top-level Subject, MIME-Version, '
                     'Content-Type and Content-Transfer-Encoding headers; drop the mbox envelope line',
    'strip_links': 'delete every preprocess.URL_REGEX match in the decoded text of every non-attachment text/plain '
                   'and text/html part (href/src values included), re-encoded with the part charset and '
                   'Content-Transfer-Encoding',
    'both': 'strip_headers and strip_links',
    'serialization': 'email.generator.BytesGenerator, compat32, mangle_from_=False, maxheaderlen=0, line separator '
                     'of the original first line; an email that no rule changes keeps its original bytes',
    'other_parts': 'attachments and other MIME parts unchanged',
    'failure': 'a row whose transform or re-extraction fails keeps its original features and is listed with its '
               'error (augmentation.csv / test_transformed/<transform>/rows.csv)',
    'validation_test': 'copied byte-identical from the source export (Decision Q2)'}

# Kiểm môi trường của build-export: 1.000 dòng train chưa biến đổi trích lại phải bằng export.
GATE_SAMPLE = 1000
GATE_SEED = 0
GATE_ATOL = 1e-5
BATCH_SIZE = 32

# compare
PRIMARY_MODEL = 'MLP'
METRICS = ba.PAIRED_METRICS  # ROC-AUC, Average-Precision, Recall, FPR
EXTERNAL_METRICS = ('ROC-AUC', 'Recall', 'FPR')
EXTERNAL_CHECKED = ('rows.csv', 'scores.csv.gz', 'results.csv')
COMPARE_OUTPUTS = ('in_distribution.csv', 'transformed_test.csv', 'external_contrasts.csv')
CAVEATS = [
    'The augmented run differs from the frozen IAP run in two ways: its train rows (about half of them are replaced '
    'by header-stripped, link-stripped or doubly stripped copies, np.random.default_rng(0)) and its training '
    'environment (trained under PYTHONHASHSEED=0, while the frozen run\'s hash seed was not recorded; gensim Doc2Vec '
    'training and inference depend on it). Validation and test are byte-identical to v6, so model selection and '
    'thresholds stay on original validation mail.',
    'One training seed; no seed spread was measured for either run.',
    'Transformed v6 test copies are in-distribution sources with the evidence removed, not external evidence.',
    'The frozen IAP run was trained without a recorded PYTHONHASHSEED and gensim seeds Doc2Vec inference with '
    'Python hash(), so its vectors for the transformed test copies (PYTHONHASHSEED=0) differ slightly from what its '
    'training process would have produced; the augmented run was trained and scored under PYTHONHASHSEED=0.',
    '3a/3b were scored once, after training, with the configuration fixed in the spec; nothing was retrained or '
    'rescored after seeing them.',
    'Cluster bootstrap: v6 test and its transformed copies resample test _group clusters; 3a resamples rows; 3b '
    'resamples Original_ID clusters on Phishing and Valid rows only. Each arm is at its own run_manifest threshold. '
    'No multiple-comparison correction.',
    'Do not put these numbers in a table with numbers copied from a paper.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): đầu vào không khớp hash/thứ tự, thư mục output không rỗng, đọc lại hoặc kiểm môi trường
    sai. Không ghi kết quả nào."""


REFUSALS = (Refused, iap.ConfigMismatch, dx.Refused)
file_sha256 = iap.file_sha256
save_json = iap.save_json
save_csv = iap.save_csv


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def library_versions():
    return {**et.library_versions(), 'platform': platform.platform()}


def git_commit():
    """Chỉ commit đang checkout (git status trên repo này mất vài giây; hash code đã ghi đủ)."""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:  # không có git: chỉ mất thông tin
        return None


def check_output(output, inputs):
    """Chỉ thư mục mới hoặc rỗng, không chồng lên đầu vào. Không tạo gì ở đây."""
    output = Path(output)
    try:
        et.refuse_overlapping_output(output, *inputs)
    except iap.ConfigMismatch as exc:
        raise Refused(str(exc)) from None
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise Refused(f'{output} exists and is not empty; use a new --output folder')


# ---------------------------------------------------------------------------------------------------------------
# Phép biến đổi trên byte email thô
# ---------------------------------------------------------------------------------------------------------------

def _linesep(raw):
    first = raw.split(b'\n', 1)[0]
    return '\r\n' if first.endswith(b'\r') else '\n'


def strip_headers(msg):
    """Giữ đúng các header cấp cao nhất trong KEEP_HEADERS (thứ tự cũ), bỏ dòng envelope mbox. Trả về có đổi không."""
    before = len(msg.keys())
    for name in dict.fromkeys(msg.keys()):
        if name.lower() not in KEEP_HEADERS:
            del msg[name]  # xoá mọi lần xuất hiện, không phân biệt hoa thường
    changed = len(msg.keys()) != before
    if msg.get_unixfrom() is not None:
        msg.set_unixfrom(None)
        changed = True
    return changed


def text_parts(msg):
    """Các phần lá text/plain và text/html không phải đính kèm (cùng quy tắc với preprocess._get_email_body: bỏ cả
    nhánh có Content-Disposition attachment hoặc tên file)."""
    out = []

    def visit(part):
        if part.get_content_disposition() == 'attachment' or part.get_filename():
            return
        if part.is_multipart():
            for child in part.get_payload():
                visit(child)
        elif part.get_content_type() in ('text/plain', 'text/html'):
            out.append(part)

    visit(msg)
    return out


def strip_part_links(part):
    """Xoá mọi match của preprocess.URL_REGEX trong văn bản đã giải mã của một phần, rồi mã hoá lại bằng charset và
    Content-Transfer-Encoding của chính phần đó. Trả về có đổi không."""
    from preprocess import URL_REGEX
    payload = part.get_payload(decode=True)
    if not payload:
        return False
    charset = part.get_content_charset() or 'utf-8'
    try:
        codecs.lookup(charset)
    except LookupError:
        charset = 'utf-8'
    text = payload.decode(charset, 'surrogateescape')
    stripped = URL_REGEX.sub('', text)
    if stripped == text:
        return False
    data = stripped.encode(charset, 'surrogateescape')
    encoding = str(part.get('Content-Transfer-Encoding', '')).strip().lower()
    if encoding == 'base64':
        body = base64.encodebytes(data).decode('ascii')
    elif encoding == 'quoted-printable':
        body = quopri.encodestring(data).decode('ascii')
    else:  # 7bit/8bit/binary: byte gốc giữ qua surrogateescape như parser bytes của stdlib
        body = data.decode('ascii', 'surrogateescape')
    part.set_payload(body)
    return True


def transform_email(raw, kind):
    """(byte email, có đổi không). kind thuộc TRANSFORMS; email không đổi giữ nguyên byte gốc."""
    import email
    import email.generator
    import email.policy
    if kind not in TRANSFORMS:
        raise ValueError(f'unknown transform {kind!r}')
    if kind == 'none':
        return raw, False
    data = raw.encode('utf-8', 'surrogatepass') if isinstance(raw, str) else raw
    msg = email.message_from_bytes(data, policy=email.policy.compat32)
    changed = False
    if kind in ('strip_headers', 'both'):
        changed |= strip_headers(msg)
    if kind in ('strip_links', 'both'):
        for part in text_parts(msg):
            changed |= strip_part_links(part)
    if not changed:
        return raw, False
    buffer = io.BytesIO()
    generator = email.generator.BytesGenerator(buffer, mangle_from_=False, maxheaderlen=0,
                                               policy=email.policy.compat32.clone(linesep=_linesep(data)))
    generator.flatten(msg, unixfrom=msg.get_unixfrom() is not None)
    return buffer.getvalue(), True


def assign_transforms(n, seed=ASSIGN_SEED):
    """Chỉ số trong TRANSFORMS cho từng dòng train (Decision Q1)."""
    return np.random.default_rng(seed).choice(len(TRANSFORMS), size=int(n), p=TRANSFORM_PROBABILITIES)


def gate_indices(n, size=GATE_SAMPLE, seed=GATE_SEED):
    return np.sort(np.random.default_rng(seed).choice(int(n), size=min(int(size), int(n)), replace=False))


# ---------------------------------------------------------------------------------------------------------------
# Trích feature (trong tiến trình con)
# ---------------------------------------------------------------------------------------------------------------

def extract(raw):
    """(text sạch, 134 feature float32, lỗi) đúng như train.prepare_features (compact) trên byte email."""
    import pipeline_cache
    import preprocess
    result = pipeline_cache._process((raw, 'features', False))
    if '_error' in result:
        return None, None, result['_error']
    text = result['_clean_text']
    vector = np.asarray(preprocess.baseline_feature_vector(result), dtype=np.float32)
    try:
        text.encode('utf-8')  # export ghi JSON ensure_ascii=False bằng utf-8
    except UnicodeError as exc:
        return None, None, f'clean text is not valid UTF-8 ({exc})'
    if not np.isfinite(vector).all():
        return None, None, 'non-finite feature vector'
    return text, vector, None


def process_row(job):
    """job = (raw | None, khoá dedup mong đợi, các phép biến đổi, có kiểm môi trường không)."""
    import preprocess
    raw, expected, transforms, gate = job
    out = {'key_ok': None, 'error': None, 'gate': None, 'results': {}}
    if raw is None:
        return out
    raw = raw.encode('utf-8', 'surrogatepass') if isinstance(raw, str) else raw
    try:
        # Như stage identity của pipeline_cache (và ephishgen_iap.extract_fields): khoá tính trên message đã parse.
        # compute_dedup_key(byte thô) cho khoá khác ở email không có body (khoá dùng byte thô thay vì str(msg)),
        # ví dụ các tấn công chỉ-header của EPVME.
        key = preprocess.compute_dedup_key(preprocess._parse_email(raw))
    except Exception as exc:  # pipeline đã parse được mọi dòng của export
        out['error'] = f'parse error ({type(exc).__name__}: {exc})'
        return out
    out['key_ok'] = key == expected
    if not out['key_ok']:
        return out
    if gate:
        out['gate'] = extract(raw)
    for kind in transforms:
        try:
            transformed, changed = transform_email(raw, kind)
        except Exception as exc:
            out['results'][kind] = (False, None, None, f'transform: {type(exc).__name__}: {exc}')
            continue
        if not changed:
            out['results'][kind] = (False, None, None, None)
            continue
        text, vector, error = extract(transformed)
        out['results'][kind] = ((False, None, None, f'features: {error}') if error is not None
                                else (True, text, vector, None))
    return out


def _process_batch(jobs):
    return [process_row(job) for job in jobs]


class OrderedPool:
    """Chạy theo lô trong tiến trình con nhưng trả kết quả đúng thứ tự; số lô đang chạy có giới hạn để không giữ hết
    email thô trong bộ nhớ."""

    def __init__(self, workers):
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        self.window = deque()
        self.limit = max(2, 2 * workers)

    def submit(self, indices, jobs):
        future = self.pool.submit(_process_batch, jobs) if self.pool else _process_batch(jobs)
        self.window.append((indices, future))
        done = []
        while len(self.window) >= self.limit:
            done.extend(self._pop())
        return done

    def _pop(self):
        indices, future = self.window.popleft()
        results = future.result() if self.pool else future
        return list(zip(indices, results))

    def drain(self):
        done = []
        while self.window:
            done.extend(self._pop())
        return done

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)


def process_split(meta, plan, workers, on_result, label):
    """Đọc lại một split theo thứ tự metadata; plan(i) -> (các phép biến đổi, có kiểm môi trường không).
    on_result(i, kết quả, lỗi đọc) trả về True để dừng sớm. Trả về (số dòng đã xử lý, có dừng sớm không)."""
    expected = meta['_dedup_key'].astype(str).to_numpy()
    pool = OrderedPool(workers)
    handled, stop, started = 0, False, time.time()

    def consume(done):
        nonlocal handled, stop
        for index, (result, read_error) in done:
            handled += 1
            if on_result(index, result, read_error):
                stop = True

    try:
        indices, jobs = [], []
        for index, raw, read_error in iap.iter_split_raw(meta):
            transforms, gate = plan(index)
            indices.append((index, read_error))
            jobs.append((raw if read_error is None else None, expected[index], transforms, gate))
            if len(jobs) >= BATCH_SIZE:
                batch_indices, batch_jobs = indices, jobs
                indices, jobs = [], []
                consume(_pair(pool.submit(batch_indices, batch_jobs)))
            if stop:
                break
            if (index + 1) % 20000 == 0:
                print(f'  {label}: {index + 1}/{len(meta)} rows ({time.time() - started:.0f} s)', flush=True)
        if jobs and not stop:
            consume(_pair(pool.submit(indices, jobs)))
        if not stop:
            consume(_pair(pool.drain()))
    finally:
        pool.close()
    return handled, stop


def _pair(done):
    """[((index, read_error), result)] -> [(index, (result, read_error))]."""
    return [(index, (result, read_error)) for (index, read_error), result in done]


# ---------------------------------------------------------------------------------------------------------------
# build-export
# ---------------------------------------------------------------------------------------------------------------

def split_files(split):
    return (f'features_{split}.npy', f'labels_{split}.npy', f'text_{split}.jsonl.gz', f'{split}_metadata.csv')


def check_source_export(export):
    """features_manifest.json của export nguồn (train.py --features-only) và hash của mọi file nó liệt kê."""
    import train
    export = Path(export)
    path = export / FEATURE_EXPORT
    if not path.exists():
        raise Refused(f'{export} is not a train.py --features-only export (no {FEATURE_EXPORT})')
    manifest = load_json(path)
    if manifest.get('kind') != 'baseline_features' or manifest.get('schema') != 1:
        raise Refused(f'{path} is not a baseline feature export')
    if manifest.get('feature_names') != list(train.BASELINE_FEATURE_NAMES):
        raise Refused(f'{path} feature_names differ from preprocess.BASELINE_FEATURE_NAMES')
    files = manifest.get('files') or {}
    missing = [name for split in SPLITS for name in split_files(split) if name not in files]
    if missing:
        raise Refused(f'{path} does not list {missing}')
    for name, expected in files.items():
        if not (export / name).exists() or file_sha256(export / name) != expected:
            raise Refused(f'{export / name} is missing or differs from the hash in {FEATURE_EXPORT}')
    return manifest


def read_lines(path, wanted=None):
    """{chỉ số dòng: text} của text_<split>.jsonl.gz (chỉ các dòng wanted nếu có) và số dòng."""
    out, count = {}, 0
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            count += 1
            if wanted is None or index in wanted:
                out[index] = json.loads(line)
    return out, count


def write_texts(source, target, replacements, rows):
    """Chép text_<split>.jsonl.gz, thay các dòng trong replacements (như train.export_features ghi)."""
    tmp = Path(target).with_name(Path(target).name + '.part')
    written = 0
    with gzip.open(source, 'rt', encoding='utf-8') as src, gzip.open(tmp, 'wt', encoding='utf-8') as dst:
        for index, line in enumerate(src):
            dst.write(json.dumps(replacements[index], ensure_ascii=False) + '\n' if index in replacements else line)
            written += 1
    if written != rows:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'{source} has {written} rows, expected {rows}')
    os.replace(tmp, target)


def save_npy(path, array):
    path = Path(path)
    tmp = path.with_name(path.stem + '.part.npy')
    np.save(tmp, array, allow_pickle=False)
    os.replace(tmp, path)


def _failure(split, meta, index, reason):
    return {'Split': split, 'RecordId': meta.RecordId.iat[index], 'Location': meta.Location.iat[index],
            'reason': reason}


def _row_problem(result, read_error):
    if read_error is not None:
        return read_error
    if result['error'] is not None:
        return result['error']
    if not result['key_ok']:
        return 'dedup key mismatch'
    return None


def augmentation_summary(assignment, labels, results, rows):
    """Số dòng theo phép biến đổi × lớp: được gán, đã đổi, không đổi, lỗi."""
    out = {}
    for code, kind in enumerate(TRANSFORMS):
        chosen = np.flatnonzero(assignment == code)
        changed = sum(1 for i in chosen if kind != 'none' and results[i][0])
        errors = sum(1 for i in chosen if kind != 'none' and results[i][3] is not None)
        out[kind] = {'assigned': int(len(chosen)), 'positive': int(labels[chosen].sum()),
                     'changed': int(changed), 'unchanged': int(len(chosen) - changed - errors), 'errors': int(errors)}
    out['rows'] = int(rows)
    return out


def build_export(output, export=DEFAULT_EXPORT, workers=4, gate_size=GATE_SAMPLE):
    """Lệnh build-export. Trả về mã thoát: 0 xong, 2 từ chối."""
    import train
    started = time.time()
    output, export = Path(output), Path(export)
    claimed = False
    try:
        check_output(output, (export,))
        print(f'Checking source export {export}', flush=True)
        manifest = check_source_export(export)
        metas = iap.load_metadata(export)
        labels = {split: np.load(export / f'labels_{split}.npy', allow_pickle=False) for split in SPLITS}
        for split in SPLITS:
            if not np.array_equal(metas[split].Class.to_numpy(), labels[split]):
                raise Refused(f'{export}/{split}_metadata.csv Class differs from labels_{split}.npy')
        n_train, n_test = len(metas['train']), len(metas['test'])
        features = {split: np.load(export / f'features_{split}.npy', allow_pickle=False) for split in ('train', 'test')}
        assignment = assign_transforms(n_train)
        gate = gate_indices(n_train, gate_size)
        gate_set = set(int(i) for i in gate)
        gate_texts, rows = read_lines(export / 'text_train.jsonl.gz', gate_set)
        if rows != n_train:
            raise Refused(f'{export}/text_train.jsonl.gz has {rows} rows, train_metadata.csv {n_train}')

        failures, gate_failures, gate_diffs = [], [], []
        train_results = {}

        def plan_train(i):
            kind = TRANSFORMS[assignment[i]]
            return ((kind,) if kind != 'none' else ()), i in gate_set

        def on_train(i, result, read_error):
            problem = _row_problem(result, read_error)
            if problem is not None:
                failures.append(_failure('train', metas['train'], i, problem))
                return False
            if result['gate'] is not None:
                text, vector, error = result['gate']
                diff = None if error is not None else float(np.max(np.abs(vector.astype(np.float64) -
                                                                          features['train'][i].astype(np.float64))))
                gate_diffs.append(diff)
                if error is not None or text != gate_texts[i] or diff > GATE_ATOL:
                    gate_failures.append({'RecordId': metas['train'].RecordId.iat[i], 'error': error,
                                          'text_equal': None if error else text == gate_texts[i], 'max_abs_diff': diff})
                    return True  # sai môi trường: dừng ngay, không ghi gì
            for kind, value in result['results'].items():
                train_results[i] = value
            return False

        print(f'train: re-reading {n_train} raw emails ({int((assignment > 0).sum())} to transform, '
              f'{len(gate)} gate rows)', flush=True)
        t0 = time.time()
        handled, stopped = process_split(metas['train'], plan_train, workers, on_train, 'train')
        if gate_failures:
            first = gate_failures[0]
            raise Refused(f'environment mismatch: re-extracting untransformed train row {first["RecordId"]} with '
                          f'pipeline_cache._process does not reproduce the export ({first}); run build-export with '
                          '.venv311 (Python 3.11.16 with strict email.utils.getaddresses), the environment the v6 '
                          'export was reproduced with. Nothing was written.')
        if not stopped and handled != n_train:
            raise RuntimeError(f'train: handled {handled} of {n_train} rows')
        checked = sum(1 for d in gate_diffs if d is not None)
        if not failures and checked != len(gate):
            raise RuntimeError(f'gate checked {checked} of {len(gate)} rows')
        train_seconds = round(time.time() - t0, 1)
        print(f'train: done in {train_seconds} s; gate {checked}/{len(gate)} rows equal to the export', flush=True)

        test_results = {kind: {} for kind in TEST_TRANSFORMS}

        def on_test(i, result, read_error):
            problem = _row_problem(result, read_error)
            if problem is not None:
                failures.append(_failure('test', metas['test'], i, problem))
                return False
            for kind, value in result['results'].items():
                test_results[kind][i] = value
            return False

        print(f'test: re-reading {n_test} raw emails, {len(TEST_TRANSFORMS)} transforms each', flush=True)
        t0 = time.time()
        handled, _ = process_split(metas['test'], lambda i: (TEST_TRANSFORMS, False), workers, on_test, 'test')
        if handled != n_test:
            raise RuntimeError(f'test: handled {handled} of {n_test} rows')
        test_seconds = round(time.time() - t0, 1)
        if failures:
            frame = pd.DataFrame(failures, columns=['Split', 'RecordId', 'Location', 'reason'])
            output.mkdir(parents=True, exist_ok=True)
            save_csv(output / 'reread_failures.csv', frame)
            counts = frame.reason.str.replace(r' \(.*', '', regex=True).value_counts().to_dict()
            hint = ('' if iap.getaddresses_is_strict() or 'dedup key mismatch' not in counts else
                    ' This Python lacks strict email.utils.getaddresses; run with .venv311 (Python 3.11.16).')
            raise Refused(f'{len(frame)} row(s) could not be re-read or have a different dedup key ({counts}); '
                          f'listed in {output / "reread_failures.csv"}.{hint}')
        missing = [i for i in range(n_train) if assignment[i] > 0 and i not in train_results]
        missing += [i for kind in TEST_TRANSFORMS for i in range(n_test) if i not in test_results[kind]]
        if missing:
            raise RuntimeError(f'{len(missing)} transformed row(s) have no result')

        # Mọi kiểm tra đã đạt: bắt đầu ghi.
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        config = {'kind': EXPORT_KIND, 'version': VERSION, 'transform_rule': TRANSFORM_RULE,
                  'source_export': {'path': export.as_posix(), FEATURE_EXPORT: file_sha256(export / FEATURE_EXPORT),
                                    'files': manifest['files']},
                  'gate': {'sample': int(len(gate)), 'seed': GATE_SEED, 'atol': GATE_ATOL,
                           'rule': 'np.random.default_rng(0).choice(n_train, size, replace=False), original raw '
                                   'bytes re-extracted with pipeline_cache._process; text equal and the 134 '
                                   'features within atol',
                           'checked': int(checked), 'max_abs_diff': float(max(gate_diffs)) if gate_diffs else None},
                  'workers': int(workers), 'code_sha256': code_hashes(), 'libraries': library_versions(),
                  'python_hash_seed': os.environ.get('PYTHONHASHSEED')}
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': git_commit()})
        written = []
        for split in ('validation', 'test'):
            for name in split_files(split):
                shutil.copyfile(export / name, output / name)
                written.append(name)
        for name in ('labels_train.npy', 'train_metadata.csv'):
            shutil.copyfile(export / name, output / name)
            written.append(name)
        for name in train.FEATURE_PROVENANCE:
            if (export / name).exists() and name not in written:
                shutil.copyfile(export / name, output / name)
                written.append(name)

        print('writing the augmented train split', flush=True)
        replaced = features['train'].copy()
        texts = {}
        for i, (changed, text, vector, _) in train_results.items():
            if changed:
                replaced[i] = vector
                texts[i] = text
        save_npy(output / 'features_train.npy', replaced)
        del replaced
        write_texts(export / 'text_train.jsonl.gz', output / 'text_train.jsonl.gz', texts, n_train)
        written += ['features_train.npy', 'text_train.jsonl.gz']
        ledger = pd.DataFrame({'RecordId': metas['train'].RecordId,
                               'transform': [TRANSFORMS[c] for c in assignment],
                               'changed': [bool(train_results[i][0]) if i in train_results else False
                                           for i in range(n_train)],
                               'error': [train_results[i][3] if i in train_results else None for i in range(n_train)]})
        save_csv(output / 'augmentation.csv', ledger)
        written.append('augmentation.csv')
        all_results = {i: train_results.get(i, (False, None, None, None)) for i in range(n_train)}
        summary = {'train': augmentation_summary(assignment, labels['train'], all_results, n_train)}

        print('writing the transformed test copies', flush=True)
        summary['test_transformed'] = {}
        for kind in TEST_TRANSFORMS:
            folder = output / 'test_transformed' / kind
            folder.mkdir(parents=True)
            results = test_results[kind]
            copy = features['test'].copy()
            texts = {}
            for i, (changed, text, vector, _) in results.items():
                if changed:
                    copy[i] = vector
                    texts[i] = text
            save_npy(folder / 'features.npy', copy)
            del copy
            write_texts(export / 'text_test.jsonl.gz', folder / 'text.jsonl.gz', texts, n_test)
            save_csv(folder / 'rows.csv', pd.DataFrame({
                'RecordId': metas['test'].RecordId, 'changed': [bool(results[i][0]) for i in range(n_test)],
                'error': [results[i][3] for i in range(n_test)]}))
            written += [f'test_transformed/{kind}/{name}' for name in ('features.npy', 'text.jsonl.gz', 'rows.csv')]
            summary['test_transformed'][kind] = {
                'rows': int(n_test), 'changed': int(sum(results[i][0] for i in range(n_test))),
                'errors': int(sum(results[i][3] is not None for i in range(n_test))),
                'changed_positive': int(sum(results[i][0] and labels['test'][i] == 1 for i in range(n_test)))}

        new_manifest = dict(manifest)
        new_manifest['files'] = {name: file_sha256(output / name) for name in manifest['files']}
        new_manifest['augmentation'] = {'kind': EXPORT_KIND, 'version': VERSION, 'source_export': export.as_posix(),
                                        'source_features_manifest_sha256': config['source_export'][FEATURE_EXPORT],
                                        'transform_rule': TRANSFORM_RULE, 'summary': summary}
        save_json(output / FEATURE_EXPORT, new_manifest)
        written.append(FEATURE_EXPORT)
        unchanged = [name for split in ('validation', 'test') for name in split_files(split)] + \
            ['labels_train.npy', 'train_metadata.csv']
        differing = [name for name in unchanged if new_manifest['files'][name] != manifest['files'][name]]
        if differing:
            raise RuntimeError(f'copied files differ from the source export: {differing}')
        state = load_json(output / CONFIG)
        state.update({'status': 'complete', 'finished': time.ctime(), 'seconds': round(time.time() - started, 1),
                      'stage_seconds': {'train': train_seconds, 'test': test_seconds}, 'summary': summary,
                      'outputs_sha256': {name: file_sha256(output / name) for name in written}})
        save_json(output / CONFIG, state)
        print(json.dumps(summary, indent=2), flush=True)
        print(f'Done: {output}; train with: PYTHONHASHSEED=0 python train.py --from-features {output} '
              '--output runs/<YYYY-MM-DD>_augment_train', flush=True)
        return 0
    except REFUSALS as exc:
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        return 2
    except BaseException as exc:
        if claimed:
            try:
                state = load_json(output / CONFIG)
                state.update({'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
                save_json(output / CONFIG, state)
            except Exception:
                pass
        raise


# ---------------------------------------------------------------------------------------------------------------
# compare: kiểm đầu vào
# ---------------------------------------------------------------------------------------------------------------

def load_run(run):
    """et.check_iap_static (hash artifact, chữ ký tiền xử lý, feature_names), X/y/metadata test thẳng hàng."""
    run = Path(run)
    manifest = et.check_iap_static(run)
    if not (run / 'evaluation_results.csv').exists():
        raise Refused(f'{run / "evaluation_results.csv"} is missing; run evaluate.py --run {run} first')
    if PRIMARY_MODEL not in manifest['models']:
        raise Refused(f'{et.iap_manifest_path(run)} has no {PRIMARY_MODEL}')
    X = np.load(run / 'data_X_test.npy', allow_pickle=False)
    y = np.load(run / 'data_y_test.npy', allow_pickle=False)
    meta = pd.read_csv(run / 'test_metadata.csv', usecols=['RecordId', 'Class', '_group'], dtype={'RecordId': str},
                       keep_default_na=False)
    if not (len(X) == len(y) == len(meta)) or not np.array_equal(meta.Class.to_numpy(dtype=int), y.astype(int)):
        raise Refused(f'{run}: data_X_test, data_y_test and test_metadata.csv are not aligned')
    return {'path': run, 'manifest': manifest, 'X': X, 'y': y.astype(int), 'meta': meta}


def model_pairs(new_manifest, frozen_manifest):
    """[(Comparison, model nhánh mới, model nhánh đóng băng)]: MLP, rồi model chọn trên validation nếu khác."""
    pairs = [(PRIMARY_MODEL, PRIMARY_MODEL, PRIMARY_MODEL)]
    selected = (new_manifest['selected_model'], frozen_manifest['selected_model'])
    if selected != (PRIMARY_MODEL, PRIMARY_MODEL):
        pairs.append(('selected', *selected))
    return pairs


def check_confusion(run, models):
    """Điểm trên data_X_test ở ngưỡng run_manifest phải cho đúng TN/FP/FN/TP của evaluation_results.csv.
    Trả về {model: (điểm, ngưỡng, ma trận)}."""
    from evaluate import classification_metrics, positive_scores
    stored = pd.read_csv(run['path'] / 'evaluation_results.csv')
    thresholds = et.read_iap_thresholds(run['manifest'])
    out = {}
    for name in models:
        model = et.load_iap_model(run['path'], run['manifest']['models'][name])
        scores = positive_scores(model, run['X'])
        del model
        metrics = classification_metrics(run['y'], scores, thresholds[name])
        confusion = {k: int(metrics[k]) for k in ('TN', 'FP', 'FN', 'TP')}
        expected = stored[stored.Model == name]
        if len(expected) != 1:
            raise Refused(f'{run["path"]}/evaluation_results.csv has no single {name} row')
        expected = {k: int(expected[k].iat[0]) for k in ('TN', 'FP', 'FN', 'TP')}
        if confusion != expected:
            raise Refused(f'{name} of {run["path"]} on data_X_test at its manifest threshold gives {confusion}, but '
                          f'evaluation_results.csv records {expected}')
        print(f'  {run["path"].name} {name}: TN/FP/FN/TP {list(confusion.values())} match', flush=True)
        out[name] = (scores, thresholds[name], confusion)
    return out


def check_augment_export(export, augment, frozen):
    """Export của build-export: hoàn tất, file khớp outputs_sha256 và features_manifest.json, test_metadata.csv đúng là
    file của run mới, validation/test chép nguyên từ export nguồn, bản test biến đổi thẳng hàng với test và dòng không
    đổi giữ đúng feature/text gốc. Trả về (bản ghi, {phép biến đổi: (features, texts, changed, số lỗi)})."""
    export = Path(export)
    path = export / CONFIG
    if not path.exists():
        raise Refused(f'{path} is missing: {export} is not an augment_training.py build-export folder')
    state = load_json(path)
    config = state.get('config') or {}
    if config.get('kind') != EXPORT_KIND or state.get('status') != 'complete':
        raise Refused(f'{path} is not a complete build-export run')
    outputs = state.get('outputs_sha256') or {}
    for name, expected in outputs.items():
        if not (export / name).exists() or file_sha256(export / name) != expected:
            raise Refused(f'{export / name} differs from the hash recorded in {path}')
    manifest = load_json(export / FEATURE_EXPORT)
    for name, expected in manifest['files'].items():
        if outputs.get(name) != expected:
            raise Refused(f'{export / FEATURE_EXPORT} hash of {name} differs from {path}')
    if manifest['files']['test_metadata.csv'] != augment['manifest']['artifacts'].get('test_metadata.csv'):
        raise Refused(f'{export}/test_metadata.csv is not the test_metadata.csv of {augment["path"]}')
    source = config['source_export']['files']
    for split in ('validation', 'test'):
        for name in split_files(split):
            if manifest['files'][name] != source[name]:
                raise Refused(f'{export}/{name} is not byte-identical to the source export')
    if frozen['manifest']['artifacts'].get('test_metadata.csv') != source['test_metadata.csv']:
        raise Refused(f'{frozen["path"]}/test_metadata.csv differs from the test split of the source export')
    record_ids = augment['meta'].RecordId.to_numpy()
    original = np.load(export / 'features_test.npy', allow_pickle=False)
    original_texts, rows = read_lines(export / 'text_test.jsonl.gz')
    if len(original) != len(record_ids) or rows != len(record_ids):
        raise Refused(f'{export} test features/text are not aligned with test_metadata.csv')
    copies = {}
    for kind in TEST_TRANSFORMS:
        folder = export / 'test_transformed' / kind
        features = np.load(folder / 'features.npy', allow_pickle=False)
        texts, count = read_lines(folder / 'text.jsonl.gz')
        frame = pd.read_csv(folder / 'rows.csv', dtype={'RecordId': str, 'error': str}, keep_default_na=False)
        changed = frame.changed.astype(str).to_numpy() == 'True'
        if features.shape != original.shape or count != len(record_ids) or \
                not np.array_equal(frame.RecordId.to_numpy(), record_ids):
            raise Refused(f'{folder} is not aligned with the test split')
        same = ~changed
        if not np.array_equal(features[same], original[same]) or \
                any(texts[i] != original_texts[i] for i in np.flatnonzero(same)):
            raise Refused(f'{folder}: rows marked unchanged differ from the original test features or text')
        copies[kind] = (features, [texts[i] for i in range(count)], changed, int((frame.error != '').sum()))
    record = {'path': export.as_posix(), CONFIG: file_sha256(path), FEATURE_EXPORT: file_sha256(export / FEATURE_EXPORT),
              'transform_rule': config.get('transform_rule'), 'summary': state.get('summary')}
    return record, copies


class EphishllmPair:
    """3a: biến thể placeholder × header, lát ngôn ngữ et.SLICES, đơn vị bootstrap là dòng."""
    name = 'ephishllm'
    axis = 'placeholder'
    variants = et.VARIANTS
    primary = et.PRIMARY_VARIANT
    row_column = 'row'
    label_column = 'type'
    unit = 'row'
    columns = ['row', 'type', 'Language', 'Slice', 'placeholder', 'header']
    dtypes = {'Language': str, 'Slice': str, 'placeholder': str, 'header': str}

    @staticmethod
    def slices(part):
        """[(mô tả lát, mask, y, đơn vị, khoá ô results.csv)]."""
        out = []
        for name in et.SLICES:
            mask = et.slice_mask(part.Slice.to_numpy(), name)
            out.append(({'Slice': name, 'Subslice': '', 'Language': ''}, mask, part.type.to_numpy(dtype=int)[mask],
                        part.row.to_numpy()[mask], {'Slice': name}))
        return out


class PhishfuzzerPair:
    """3b: biến thể URL × header, lát pf.SLICES × pf.LANGUAGES có dòng Phishing/Valid (spam ngoài phạm vi nhãn),
    đơn vị bootstrap là cụm Original_ID."""
    name = 'phishfuzzer'
    axis = 'url'
    variants = pf.VARIANTS
    primary = pf.PRIMARY_VARIANT
    row_column = 'No.'
    label_column = 'Type'
    unit = 'Original_ID cluster'
    columns = ['No.', 'kind', 'Original_ID', 'Type', 'seed_family', 'Lang', 'Entity_Type', 'Length_Type', 'url',
               'header']
    dtypes = {'kind': str, 'Type': str, 'seed_family': str, 'Lang': str, 'Entity_Type': str, 'Length_Type': str,
              'url': str, 'header': str}

    @staticmethod
    def slices(part):
        out = []
        labelled = part.Type.to_numpy() != 'Spam'
        for name, subslice in pf.SLICES:
            if name == 'spam':
                continue
            for language in pf.LANGUAGES:
                mask = pf.slice_mask(part, name, subslice) & labelled
                if language == 'en':
                    mask &= part.Lang.to_numpy() == 'en'
                out.append(({'Slice': name, 'Subslice': subslice, 'Language': language}, mask,
                            (part.Type.to_numpy()[mask] == 'Phishing').astype(int), part.Original_ID.to_numpy()[mask],
                            {'Slice': name, 'Subslice': subslice, 'Language': language}))
        return out


EXTERNAL = (EphishllmPair, PhishfuzzerPair)
SAME_EXTERNAL_CONFIG = ('kind', 'dataset', 'definition_version', 'data', 'export_sha256', 'tfidf_run_sha256',
                        'variants', 'overlap')


def check_external_run(run, spec, iap_run):
    """Run 3a/3b hoàn tất, đúng tập, chấm đúng run IAP này (iap_run_sha256), rows.csv/scores.csv.gz/results.csv khớp
    outputs_sha256. Trả về manifest."""
    run = Path(run)
    path = run / 'manifest.json'
    if not path.exists():
        raise Refused(f'{path} is missing: not a {spec.name} external-test run')
    manifest = load_json(path)
    config = manifest.get('config') or {}
    if manifest.get('status') != 'complete' or config.get('dataset') != spec.name:
        raise Refused(f'{path} is not a complete {spec.name} external-test run')
    if config.get('iap_run_sha256') != et.iap_pins(iap_run):
        raise Refused(f'{path} was not scored with the IAP run {iap_run} (iap_run_sha256 differs)')
    outputs = manifest.get('outputs_sha256') or {}
    for name in EXTERNAL_CHECKED:
        if outputs.get(name) is None or not (run / name).exists() or file_sha256(run / name) != outputs[name]:
            raise Refused(f'{run / name} does not match the hash recorded in {path}')
    return manifest


def kept_rows(run, spec):
    frame = pd.read_csv(Path(run) / 'rows.csv', dtype=str, keep_default_na=False)
    kept = frame[frame.kept == 'True']
    return kept[[spec.row_column, spec.label_column]].reset_index(drop=True)


def load_external_pair(spec, runs, models, iap_runs):
    """runs: {'augmented': run 3a/3b của run mới, 'frozen': run của IAP đóng băng}; models: {nhánh: [model]}. Kiểm cùng
    dòng giữ lại, cùng cấu hình dữ liệu, ngưỡng = run_manifest, mỗi arm bằng ô results.csv. Trả về (bản ghi, lát)."""
    manifests = {arm: check_external_run(runs[arm], spec, iap_runs[arm]['path']) for arm in runs}
    configs = {arm: manifests[arm]['config'] for arm in runs}
    differing = [k for k in SAME_EXTERNAL_CONFIG if configs['augmented'].get(k) != configs['frozen'].get(k)]
    if differing:
        raise Refused(f'{spec.name}: the two external runs differ in {differing}')
    kept = {arm: kept_rows(runs[arm], spec) for arm in runs}
    if not kept['augmented'].equals(kept['frozen']):
        raise Refused(f'{spec.name}: the two external runs keep different rows (rows.csv)')
    thresholds = {}
    for arm in runs:
        manifest_thresholds = et.read_iap_thresholds(iap_runs[arm]['manifest'])
        for model in models[arm]:
            recorded = (manifests[arm].get('thresholds') or {}).get('IAP', {}).get(model)
            if recorded is None or float(recorded) != manifest_thresholds[model]:
                raise Refused(f'{runs[arm]}/manifest.json IAP {model} threshold differs from the run_manifest of '
                              f'{iap_runs[arm]["path"]}')
            thresholds[(arm, model)] = manifest_thresholds[model]
    parts, results = {}, {}
    for arm in runs:
        columns = spec.columns + [f'IAP:{m}' for m in models[arm]]
        scores = pd.read_csv(Path(runs[arm]) / 'scores.csv.gz', usecols=columns, dtype=spec.dtypes,
                             keep_default_na=False, float_precision='round_trip')
        results[arm] = pd.read_csv(Path(runs[arm]) / 'results.csv', float_precision='round_trip')
        for variant in spec.variants:
            part = scores[(scores[spec.axis] == variant[0]) & (scores.header == variant[1])]
            part = part.sort_values(spec.row_column, kind='mergesort').reset_index(drop=True)
            if not len(part) or part[spec.row_column].duplicated().any():
                raise Refused(f'{runs[arm]}/scores.csv.gz has no rows or duplicate rows for variant {variant}')
            for model in models[arm]:
                values = pd.to_numeric(part[f'IAP:{model}'], errors='coerce').to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise Refused(f'{runs[arm]}/scores.csv.gz has non-finite IAP:{model} scores for {variant}')
                part[f'IAP:{model}'] = values
            parts[(arm, variant)] = part
    out = []
    for variant in spec.variants:
        new, old = parts[('augmented', variant)], parts[('frozen', variant)]
        if not new[spec.columns].equals(old[spec.columns]):
            raise Refused(f'{spec.name}: scores.csv.gz rows of variant {variant} differ between the two runs')
        for head, mask, y, units, cell in spec.slices(new):
            if not len(y):
                continue
            arms = {}
            for arm in runs:
                part = parts[(arm, variant)]
                for model in models[arm]:
                    values = part[f'IAP:{model}'].to_numpy(dtype=float)[mask]
                    dx.check_cell(results[arm], 'IAP', model, {spec.axis: variant[0], 'header': variant[1], **cell},
                                  y, values, thresholds[(arm, model)], f'{runs[arm]}/results.csv')
                    arms[(arm, model)] = (values, thresholds[(arm, model)])
            out.append({'variant': variant, 'head': head, 'y': y, 'units': units, 'arms': arms})
    record = {arm: {'path': Path(runs[arm]).as_posix(),
                    'manifest_sha256': file_sha256(Path(runs[arm]) / 'manifest.json'),
                    'outputs_sha256': {n: manifests[arm]['outputs_sha256'][n] for n in EXTERNAL_CHECKED}}
              for arm in runs}
    record['kept_rows'] = int(len(kept['augmented']))
    return record, out


# ---------------------------------------------------------------------------------------------------------------
# compare: số liệu cặp
# ---------------------------------------------------------------------------------------------------------------

def point_metrics(y, scores, threshold):
    """ROC-AUC, AP (cần cả hai lớp), recall, FPR ở ngưỡng; NaN khi không xác định."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = scores >= threshold
    positive, negative = y == 1, y == 0
    both = positive.any() and negative.any()
    return {'ROC-AUC': float(roc_auc_score(y, scores)) if both else float('nan'),
            'Average-Precision': float(average_precision_score(y, scores)) if both else float('nan'),
            'Recall': float(predicted[positive].mean()) if positive.any() else float('nan'),
            'FPR': float(predicted[negative].mean()) if negative.any() else float('nan')}


def _interval(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float('nan'), float('nan'), 0
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(len(finite))


def paired_rows(y, units, arms, pairs, metrics=METRICS, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """Mỗi cặp (Comparison, khoá arm mới, khoá arm đóng băng): mới − đóng băng cho từng metric, khoảng 95% từ bootstrap
    cặp theo cụm units (cùng các lần bốc cho mọi arm, rng mới seed), McNemar chính xác trên nhãn ở ngưỡng của mỗi arm.
    arms: {khoá: (điểm, ngưỡng)}."""
    y = np.asarray(y, dtype=int)
    codes, uniques = pd.factorize(pd.Series(units))
    clusters = len(uniques)
    keys = list(dict.fromkeys(k for _, new, old in pairs for k in (new, old)))
    weighted = {k: ba.WeightedArm(y, arms[k][0], arms[k][1]) for k in keys}
    draws = {k: {m: np.empty(resamples) for m in metrics} for k in keys}
    rng = np.random.default_rng(seed)
    for index in range(resamples):
        weights = ba.cluster_weights(codes, clusters, rng)
        for k in keys:
            values = weighted[k].metrics(weights)
            for m in metrics:
                draws[k][m][index] = values[m]
    full = {k: point_metrics(y, *arms[k]) for k in keys}
    rows = []
    for comparison, new, old in pairs:
        correct_new = (np.asarray(arms[new][0]) >= arms[new][1]) == (y == 1)
        correct_old = (np.asarray(arms[old][0]) >= arms[old][1]) == (y == 1)
        new_only, old_only = int(np.sum(correct_new & ~correct_old)), int(np.sum(~correct_new & correct_old))
        p_value = ba.mcnemar_exact(new_only, old_only)
        for m in metrics:
            low, high, valid = _interval(draws[new][m] - draws[old][m])
            rows.append({'Comparison': comparison, 'Primary_model': comparison == PRIMARY_MODEL,
                         'New-model': new[1], 'Frozen-model': old[1], 'Metric': m,
                         'New-value': full[new][m], 'Frozen-value': full[old][m],
                         'Delta': full[new][m] - full[old][m], 'CI-low': low, 'CI-high': high,
                         'CI_excludes_0': bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0)),
                         'New-threshold': float(arms[new][1]), 'Frozen-threshold': float(arms[old][1]),
                         'n': int(len(y)), 'n_legitimate': int((y == 0).sum()), 'n_phishing': int((y == 1).sum()),
                         'Clusters': int(clusters), 'Bootstrap-resamples': int(resamples), 'Bootstrap-seed': int(seed),
                         'Valid-resamples': valid, 'Disagreements': new_only + old_only, 'New-only-correct': new_only,
                         'Frozen-only-correct': old_only, 'McNemar-p': p_value})
    return rows


def arm_pairs(pairs):
    return [(comparison, ('augmented', new), ('frozen', old)) for comparison, new, old in pairs]


_VECTORIZER = None


def _init_vectorizer(run, manifest):
    global _VECTORIZER
    _VECTORIZER = et.IapVectorizer(run, manifest)


def _vectorize_chunk(items):
    return _VECTORIZER.transform(items)


def vectorize(run, manifest, features, texts, workers, chunk=1000):
    """Doc2Vec ⊕ scaler.transform của chính run đó (et.IapVectorizer), song song theo khối, giữ thứ tự."""
    items = [(texts[i], features[i], None) for i in range(len(texts))]
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if workers <= 1 or len(chunks) <= 1:
        _init_vectorizer(run, manifest)
        return np.vstack([_vectorize_chunk(c) for c in chunks])
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_vectorizer,
                             initargs=(str(run), manifest)) as pool:
        return np.vstack(list(pool.map(_vectorize_chunk, chunks)))


def compare(output, augment_run, external_augment, iap_run=DEFAULT_IAP_RUN, ephishllm_run=DEFAULT_EPHISHLLM_RUN,
            phishfuzzer_run=DEFAULT_PHISHFUZZER_RUN, augment_export=None, workers=4,
            resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """Lệnh compare. Trả về mã thoát: 0 xong, 2 từ chối (không ghi gì)."""
    from evaluate import positive_scores
    started = time.time()
    output = Path(output)
    external_runs = {'ephishllm': {'augmented': Path(external_augment) / 'ephishllm', 'frozen': Path(ephishllm_run)},
                     'phishfuzzer': {'augmented': Path(external_augment) / 'phishfuzzer',
                                     'frozen': Path(phishfuzzer_run)}}
    claimed = False
    try:
        if int(resamples) < 1:
            raise Refused('--resamples must be >= 1')
        inputs = [augment_run, iap_run, external_augment, ephishllm_run, phishfuzzer_run]
        check_output(output, inputs + ([augment_export] if augment_export else []))
        print('Checking the two IAP runs', flush=True)
        runs = {'augmented': load_run(augment_run), 'frozen': load_run(iap_run)}
        new, old = runs['augmented'], runs['frozen']
        if not (np.array_equal(new['meta'].RecordId.to_numpy(), old['meta'].RecordId.to_numpy()) and
                np.array_equal(new['y'], old['y']) and
                np.array_equal(new['meta']._group.astype(str).to_numpy(), old['meta']._group.astype(str).to_numpy())):
            raise Refused('the two runs have different test rows, labels or _group clusters')
        pairs = model_pairs(new['manifest'], old['manifest'])
        models = {'augmented': list(dict.fromkeys(p[1] for p in pairs)),
                  'frozen': list(dict.fromkeys(p[2] for p in pairs))}
        for arm in runs:
            missing = [m for m in models[arm] if m not in runs[arm]['manifest']['models']]
            if missing:
                raise Refused(f'{runs[arm]["path"]} has no model(s) {missing}')
        base = {arm: check_confusion(runs[arm], models[arm]) for arm in runs}
        trained_from = new['manifest']['settings'].get('features_from')
        if not trained_from:
            raise Refused(f'{et.iap_manifest_path(augment_run)} records no settings.features_from')
        export = Path(augment_export or trained_from)
        if not export.is_dir():
            raise Refused(f'augmented export {export} not found (pass --augment-export)')
        # Đường dẫn tương đối của features_from tính từ thư mục làm việc (như train.py ghi lúc train).
        if export.resolve() != Path(trained_from).resolve():
            raise Refused(f'{export} is not the export the augmented run was trained from (settings.features_from '
                          f'= {trained_from})')
        print(f'Checking the augmented export {export}', flush=True)
        export_record, copies = check_augment_export(export, new, old)
        print('Checking the external runs', flush=True)
        externals, external_slices = {}, {}
        for spec in EXTERNAL:
            externals[spec.name], external_slices[spec.name] = load_external_pair(spec, external_runs[spec.name],
                                                                                 models, runs)
        config = {
            'kind': COMPARE_KIND, 'version': VERSION,
            'runs': {arm: {'path': runs[arm]['path'].as_posix(), **et.iap_pins(runs[arm]['path']),
                           'selected_model': runs[arm]['manifest']['selected_model'],
                           'models': {m: {'threshold': base[arm][m][1], 'confusion': base[arm][m][2]}
                                      for m in models[arm]}} for arm in runs},
            'comparisons': [{'Comparison': c, 'augmented': a, 'frozen': b} for c, a, b in pairs],
            'augment_export': export_record,
            'external_runs': externals,
            'bootstrap': {'resamples': int(resamples), 'seed': int(seed), 'v6_unit': 'test _group cluster',
                          'ephishllm_unit': 'row', 'phishfuzzer_unit': 'Original_ID cluster, Phishing and Valid rows',
                          'metrics': list(METRICS), 'external_metrics': list(EXTERNAL_METRICS),
                          'mcnemar': 'exact two-sided binomial on labels at each arm\'s own threshold'},
            'transform_rule': TRANSFORM_RULE, 'workers': int(workers),
            'code_sha256': code_hashes(), 'libraries': library_versions(),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED')}
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': git_commit(), 'caveats': CAVEATS})

        y, units = new['y'], new['meta']._group.astype(str).to_numpy()
        print('(1) v6 test', flush=True)
        arms = {(arm, m): (base[arm][m][0], base[arm][m][1]) for arm in runs for m in models[arm]}
        rows = paired_rows(y, units, arms, arm_pairs(pairs), METRICS, int(resamples), int(seed))
        in_distribution = pd.DataFrame([{'Section': 'v6_test', **row} for row in rows])
        save_csv(output / 'in_distribution.csv', in_distribution)

        print('(2) transformed test copies', flush=True)
        frames, checks = [], {}
        for kind in TEST_TRANSFORMS:
            features, texts, changed, errors = copies[kind]
            arms = {}
            for arm in runs:
                t0 = time.time()
                X = vectorize(runs[arm]['path'], runs[arm]['manifest'], features, texts, workers)
                dim = int(runs[arm]['manifest']['settings']['doc2vec_dim'])
                same = ~changed
                diff = np.abs(X[same].astype(np.float64) - runs[arm]['X'][same].astype(np.float64))
                checks[f'{kind}:{arm}'] = {
                    'seconds': round(time.time() - t0, 1), 'unchanged_rows': int(same.sum()),
                    'unchanged_doc2vec_max_abs_diff': float(diff[:, :dim].max()) if same.any() else None,
                    'unchanged_engineered_max_abs_diff': float(diff[:, dim:].max()) if same.any() else None}
                for m in models[arm]:
                    model = et.load_iap_model(runs[arm]['path'], runs[arm]['manifest']['models'][m])
                    arms[(arm, m)] = (positive_scores(model, X), base[arm][m][1])
                    del model
                del X, diff
                print(f'  {kind} {arm}: vectorized and scored in {time.time() - t0:.0f} s', flush=True)
            head = {'Section': 'transformed_test', 'Transform': kind, 'Changed_rows': int(changed.sum()),
                    'Changed_fraction': float(changed.mean()), 'Transform_errors': errors}
            rows = paired_rows(y, units, arms, arm_pairs(pairs), METRICS, int(resamples), int(seed))
            frames.append(pd.DataFrame([{**head, **row} for row in rows]))
        save_csv(output / 'transformed_test.csv', pd.concat(frames, ignore_index=True))

        print('(3) external sets', flush=True)
        frames = []
        for spec in EXTERNAL:
            for item in external_slices[spec.name]:
                variant = item['variant']
                head = {'Dataset': spec.name, 'Variant': f'{variant[0]}+{variant[1]}', 'Primary_variant':
                        variant == spec.primary, **item['head'], 'Unit': spec.unit}
                rows = paired_rows(item['y'], item['units'], item['arms'], arm_pairs(pairs), EXTERNAL_METRICS,
                                   int(resamples), int(seed))
                frames.append(pd.DataFrame([{**head, **row} for row in rows]))
        save_csv(output / 'external_contrasts.csv', pd.concat(frames, ignore_index=True))

        code_now = code_hashes()
        state = load_json(output / CONFIG)
        state.update({'status': 'complete', 'finished': time.ctime(), 'seconds': round(time.time() - started, 1),
                      'vectorization_checks': checks,
                      'outputs_sha256': {name: file_sha256(output / name) for name in COMPARE_OUTPUTS},
                      'code_changed_during_run': sorted(f for f, h in code_now.items()
                                                        if h != config['code_sha256'][f])})
        save_json(output / CONFIG, state)
        print(in_distribution[['Comparison', 'Metric', 'New-value', 'Frozen-value', 'Delta', 'CI-low',
                               'CI-high']].to_string(index=False), flush=True)
        print(f'Done: {output}', flush=True)
        return 0
    except REFUSALS as exc:
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        return 2
    except BaseException as exc:
        if claimed:
            try:
                state = load_json(output / CONFIG)
                state.update({'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
                save_json(output / CONFIG, state)
            except Exception:
                pass
        raise


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Train IAP trên email bỏ header/bỏ link và so với run đóng băng '
                                                 '(xem README).')
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build-export', help='Export mới với train đã biến đổi (chạy bằng .venv311)')
    build.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_augment_export')
    build.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Export v6 nguồn (chỉ đọc)')
    build.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                       help='Số tiến trình parse email (không đổi kết quả)')
    cmp = commands.add_parser('compare', help='Run mới − run IAP đóng băng (chạy bằng .venv311)')
    cmp.add_argument('--augment-run', type=Path, required=True, help='Run train.py --from-features trên export mới')
    cmp.add_argument('--external-augment', type=Path, required=True,
                     help='Thư mục chứa ephishllm/ và phishfuzzer/ chấm bằng run mới')
    cmp.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_augment_compare')
    cmp.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đóng băng (chỉ đọc)')
    cmp.add_argument('--ephishllm-run', type=Path, default=DEFAULT_EPHISHLLM_RUN, help='Run 3a của run đóng băng')
    cmp.add_argument('--phishfuzzer-run', type=Path, default=DEFAULT_PHISHFUZZER_RUN, help='Run 3b của run đóng băng')
    cmp.add_argument('--augment-export', type=Path, default=None,
                     help='Export của build-export (mặc định: settings.features_from của run mới)')
    cmp.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                     help='Số tiến trình suy luận Doc2Vec (không đổi kết quả)')
    args = parser.parse_args(argv)
    # Vector Doc2Vec phụ thuộc hash seed của Python: luôn chạy với PYTHONHASHSEED=0.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    if args.command == 'build-export':
        return build_export(args.output, args.export, args.workers)
    return compare(args.output, args.augment_run, args.external_augment, args.iap_run, args.ephishllm_run,
                   args.phishfuzzer_run, args.augment_export, args.workers)


if __name__ == '__main__':
    sys.exit(main())
