"""Chạy bộ phát hiện TF-IDF × {LR, NB, RF, SVM, MLP} của E-PhishGen trên đúng split train/validation/test v6 của IAP.

Bước 1b của kế hoạch benchmark (spec _bmad-output/implementation-artifacts/spec-ephishgen-iap-split.md). Dùng lại
nguyên ephishgen_baseline.py (làm sạch text, 6 feature số, transformer, siêu tham số, seed 42 = train.SEED), nhưng:

- Mỗi email của export runs/2026-11-08_features_v6 được đọc lại từ file thô theo Location của nó; preprocess.
  compute_dedup_key phải bằng _dedup_key đã ghi, sai một dòng là từ chối (liệt kê RecordId).
- Giữ mọi dòng (không lọc như notebook: subject/body rỗng thành ""), để tập test đúng bằng tập test của IAP.
- Ngưỡng của từng model chọn trên validation bằng evaluate.select_threshold (sàn precision train.MIN_VALIDATION_
  PRECISION); điểm là xác suất lớp dương, hoặc decision_function với SVM. Vẫn báo cả số liệu của predict().
- SVM là LinearSVC(hinge) chỉ khi bước kiểm trên dữ liệu của tác giả (so với SVC tuyến tính của run 1a) đạt.

    .venv311/Scripts/python.exe ephishgen_iap.py --export runs/2026-11-08_features_v6 \
        --authors-data external/ephishgen/datasets_ML --replication runs/2026-11-23_ephishgen_replication \
        --output runs/2026-11-24_ephishgen_tfidf [--iap-run runs/2026-11-08_baseline_v6_local] [--workers 4]

Cần Python 3.11 có email.utils.getaddresses(strict=...) (ví dụ .venv311, 3.11.16): khoá dedup của export v6 được tính
bằng bản đó, python.org 3.11.2 (.venv) cho khoá khác ở vài email nên bị từ chối ở bước đọc lại.

Ba bước, mỗi bước chạy tiếp được: (1) kiểm LinearSVC, (2) đọc lại email thô và lưu fields_{split}.jsonl.gz,
(3) train/chọn ngưỡng/đánh giá (điểm của từng model lưu riêng trong scores/). run_config.json khoá cấu hình, hash
code, hash dữ liệu và phiên bản thư viện: khác thì từ chối. Không lưu model, chỉ lưu điểm.
"""
import argparse
import gzip
import itertools
import json
import os
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import ephishgen_baseline as eb
import replicate_ephishgen as rep

BASE_DIR = Path(__file__).resolve().parent
CODE_FILES = ('ephishgen_iap.py', 'ephishgen_baseline.py', 'replicate_ephishgen.py', 'load_data.py', 'preprocess.py',
              'evaluate.py', 'train.py')
DEFINITION_VERSION = 1  # Tăng khi đổi cách đọc/chấm: thư mục cũ không còn được coi là cùng cấu hình.
MARKER = 'run_config.json'
SPLITS = ('train', 'validation', 'test')
DEFAULT_AUTHORS_DATA = Path('external/ephishgen/datasets_ML')
DEFAULT_REPLICATION = Path('runs/2026-11-23_ephishgen_replication')
DEFAULT_IAP_RUN = Path('runs/2026-11-08_baseline_v6_local')
# Ngưỡng của bước kiểm LinearSVC (Design Notes của spec): |ΔF1| trung bình trên 40 lần chấm đường chéo, và
# |ΔF1| trung bình qua seed của từng dataset.
LINEARSVC_MEAN_TOLERANCE = 0.005
LINEARSVC_DATASET_TOLERANCE = 0.01
LINEARSVC_PARAMS = {'C': 0.05, 'loss': 'hinge', 'class_weight': 'balanced', 'max_iter': 10000}
# Thứ tự train: NB (transformer riêng, nhanh) trước, Random Forest (chậm nhất) cuối; mỗi model có seed riêng
# nên thứ tự không đổi kết quả.
TRAIN_ORDER = ('NB', 'LR', 'SVM', 'MLP', 'RF')
COMPARED = ('Precision', 'Recall', 'F1-score', 'FPR')
BATCH_SIZE = 64
DEVIATIONS = [
    'Split: the IAP v6 group-disjoint train/validation/test split (runs/2026-11-08_features_v6), not the notebook\'s '
    'stratified 70/30 split of one dataset; labels follow IAP phishing mode (0 legitimate; 1 phishing, malspam and '
    'EPVME synthetic attacks), whereas the E-PhishGen datasets mix spam and phishing in the positive class.',
    'No notebook row filters: every exported row is kept (an empty subject or body becomes ""; identical '
    '(subject, text) pairs are not dropped), so the test set equals the IAP one.',
    'Subject and body are re-read from the raw email (RecordId/Location): subject = decoded Subject header, body = '
    'text/plain parts plus text/html parts stripped to text (preprocess._strip_html), joined without repeats, as in '
    'preprocess.extract_content_stats_features; attachments are ignored. The notebook reads the authors\' '
    'subject/body CSV columns.',
    'Each model\'s threshold is chosen on validation with evaluate.select_threshold (precision floor '
    'train.MIN_VALIDATION_PRECISION); the notebook uses predict() (0.5). predict() metrics are also reported.',
    'SVM: LinearSVC(C=0.05, loss="hinge", class_weight="balanced") replaces SVC(kernel="linear", C=0.05) only if the '
    'check against the 1a SVC on the authors\' data passes (linearsvc_check.csv); liblinear also regularizes the '
    'intercept. SVM scores are decision_function values.',
    'preprocess._strip_html keeps only visible text and drops href targets, so the notebook\'s num_urls (counted in '
    'the text) undercounts URLs in HTML-only mail, and attachment-only mail (e.g. malspam) gets near-empty text.',
    'One model seed (42 = train.SEED); seed variance is measured by the seed 43/44 runs of the phase-2 leave-one-source-out ablation; bootstrap CIs come later.',
    'Library versions differ from the authors\' Colab environment (see environment).',
]


class ConfigMismatch(RuntimeError):
    """--output thuộc cấu hình/code/dữ liệu khác, hoặc dữ liệu đầu vào không khớp hash đã ghi."""


class RereadFailed(RuntimeError):
    """Có email không đọc lại được hoặc khoá dedup khác export."""


file_sha256 = rep.file_sha256
save_json = rep.save_json
save_csv = rep.save_csv


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def getaddresses_is_strict():
    """email.utils.getaddresses có tham số strict (bản vá CVE-2023-27043: python.org 3.11.16, Debian 3.11.2) hay
    không. Khoá dedup của export v6 được tính bằng bản có strict; python.org 3.11.2 (.venv) cho khoá khác ở vài email
    có header From lạ, nên bước đọc lại sẽ từ chối các dòng đó."""
    import email.utils
    import inspect
    return 'strict' in inspect.signature(email.utils.getaddresses).parameters


def library_versions():
    import bs4
    return {**rep.library_versions(), 'bs4': bs4.__version__, 'email_getaddresses_strict': getaddresses_is_strict()}


def make_linearsvc(seed):
    from sklearn.svm import LinearSVC
    return LinearSVC(**LINEARSVC_PARAMS, random_state=seed)


# ---------------------------------------------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------------------------------------------

def check_export(export):
    """Hash các file metadata của export so với features_manifest.json; trả về {tên file: sha256}."""
    export = Path(export)
    manifest_path = export / 'features_manifest.json'
    if not manifest_path.exists():
        raise ConfigMismatch(f'{export} is not a train.py --features-only export (no features_manifest.json)')
    recorded = _load_json(manifest_path).get('files', {})
    hashes = {}
    for split in SPLITS:
        name = f'{split}_metadata.csv'
        path = export / name
        if not path.exists():
            raise ConfigMismatch(f'{path} is missing')
        digest = file_sha256(path)
        if recorded.get(name) != digest:
            raise ConfigMismatch(f'{name} differs from (or has no) hash recorded in features_manifest.json')
        hashes[name] = digest
    return hashes


def check_replication(replication, authors_data):
    """Run 1a phải hoàn tất, results_raw.csv khớp manifest, mọi CSV của tác giả khớp hash trong run_config.json."""
    replication, authors_data = Path(replication), Path(authors_data)
    config_path, manifest_path = replication / 'run_config.json', replication / 'manifest.json'
    if not config_path.exists() or not manifest_path.exists():
        raise ConfigMismatch(f'{replication} is not a complete E-PhishGen replication run')
    config, manifest = _load_json(config_path), _load_json(manifest_path)
    if config.get('kind') != 'ephishgen_replication' or manifest.get('status') != 'complete':
        raise ConfigMismatch(f'{replication} is not a complete E-PhishGen replication run')
    results = replication / 'results_raw.csv'
    expected = (manifest.get('outputs_sha256') or {}).get('results_raw.csv')
    if not results.exists() or file_sha256(results) != expected:
        raise ConfigMismatch(f'{results} does not match the hash recorded in {manifest_path}')
    datasets = []
    for record in config['datasets']:
        path = authors_data / record['file']
        if not path.exists():
            raise ConfigMismatch(f'{path} is missing (dataset {record["name"]} of the 1a run)')
        if file_sha256(path) != record['sha256']:
            raise ConfigMismatch(f'{path} differs from the CSV hash recorded by the 1a run')
        datasets.append({'name': record['name'], 'file': record['file'], 'sha256': record['sha256']})
    return {'datasets': datasets, 'seeds': [int(s) for s in config['seeds']], 'results_raw_sha256': expected}


def check_iap_run(iap_run):
    """Hash các file của run IAP dùng để so sánh; None nếu thiếu (khi đó bỏ qua phần so sánh)."""
    iap_run = Path(iap_run)
    names = ('evaluation_results.csv', 'evaluation_by_source.csv', 'test_metadata.csv',
             'dumped_models/classification/run_manifest.json')
    if not all((iap_run / n).exists() for n in names):
        return None
    return {n: file_sha256(iap_run / n) for n in names}


def config_record(export_hashes, replication, iap_hashes, seed, min_precision):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    return {'kind': 'ephishgen_iap_split', 'definition_version': DEFINITION_VERSION, 'seed': int(seed),
            'min_validation_precision': float(min_precision), 'models': list(eb.MODELS),
            'linearsvc': {'params': LINEARSVC_PARAMS, 'mean_tolerance': LINEARSVC_MEAN_TOLERANCE,
                          'dataset_tolerance': LINEARSVC_DATASET_TOLERANCE},
            'export_sha256': export_hashes, 'replication': replication, 'iap_run_sha256': iap_hashes,
            'code_sha256': {name: file_sha256(BASE_DIR / name) for name in CODE_FILES},
            'versions': library_versions(),
            'upstream': {'repo': eb.UPSTREAM_REPO, 'commit': eb.UPSTREAM_COMMIT, 'paper': eb.PAPER}}


def claim_output(output, config):
    """Chỉ ghi vào thư mục mới, hoặc thư mục của chính bước này có run_config.json khớp cấu hình hiện tại."""
    output = Path(output)
    for parent in output.resolve().parents:
        if any((parent / name).exists() for name in ('manifest.json', 'features_manifest.json', MARKER,
                                                     'ablation.json')):
            raise ConfigMismatch(f'--output must not be inside another run folder ({parent})')
    marker = output / MARKER
    if marker.exists():
        stored = _load_json(marker)
        if stored != config:
            changed = sorted(k for k in set(stored) | set(config) if stored.get(k) != config.get(k))
            raise ConfigMismatch(f'{output} was started with a different configuration ({", ".join(changed)} differ: '
                                 'code, data, settings or library versions); use a new --output folder')
        return 'resume'
    if output.exists() and any(output.iterdir()):
        raise ConfigMismatch(f'{output} is not empty and is not an E-PhishGen IAP-split folder')
    output.mkdir(parents=True, exist_ok=True)
    save_json(marker, config)
    return 'new'


# ---------------------------------------------------------------------------------------------------------------
# Bước 1: LinearSVC so với SVC(kernel="linear") của run 1a
# ---------------------------------------------------------------------------------------------------------------

def linearsvc_decision(rows):
    """Đạt khi |ΔF1| trung bình (mọi dataset × seed) ≤ 0,005 và |ΔF1| trung bình qua seed của từng dataset ≤ 0,01."""
    frame = pd.DataFrame(rows)
    per_dataset = frame.groupby('dataset', sort=False).abs_delta.mean()
    mean_abs = float(frame.abs_delta.mean())
    passed = bool(mean_abs <= LINEARSVC_MEAN_TOLERANCE and (per_dataset <= LINEARSVC_DATASET_TOLERANCE).all())
    return {'passed': passed, 'mean_abs_delta_f1': mean_abs, 'max_dataset_abs_delta_f1': float(per_dataset.max()),
            'dataset_mean_abs_delta_f1': {k: float(v) for k, v in per_dataset.items()},
            'mean_delta_f1': float(frame.delta.mean()), 'evaluations': int(len(frame)),
            'svm_used': 'LinearSVC' if passed else 'SVC(kernel="linear")'}


def run_linearsvc_check(output, authors_data, replication_dir, replication):
    """Mỗi (dataset, seed) của run 1a: train LinearSVC trên 70% như notebook, chấm trên 30% cùng dataset, so F1 với
    dòng SVM đường chéo của results_raw.csv."""
    from sklearn.exceptions import ConvergenceWarning
    raw = pd.read_csv(Path(replication_dir) / 'results_raw.csv')
    diagonal = raw[(raw.model == 'SVM') & (raw.trained_on == raw.tested_on)]
    reference = {(r.trained_on, int(r.seed)): float(r.f1) for r in diagonal.itertuples()}
    missing = [(d['name'], s) for d in replication['datasets'] for s in replication['seeds']
               if (d['name'], s) not in reference]
    if missing:
        raise ConfigMismatch(f'the 1a run lacks SVM diagonal rows for {missing}')
    rows = []
    for record in replication['datasets']:
        name, frame, info = rep.prepare_one(record['name'], Path(authors_data) / record['file'])
        if not info['accepted']:
            raise ConfigMismatch(f'dataset {name} is not accepted by the notebook filters ({info["skip_reasons"]})')
        for seed in replication['seeds']:
            started = time.time()
            X_train, X_test, y_train, y_test = rep.split(frame, seed)
            model = make_linearsvc(seed)
            transformer = eb.build_transformer(model)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(transformer.fit_transform(X_train), y_train)
            scores = rep.score(y_test.to_numpy(), model.predict(transformer.transform(X_test)))
            svc_f1 = reference[(name, seed)]
            rows.append({'dataset': name, 'seed': int(seed), 'n_train': int(len(y_train)), 'n_test': int(len(y_test)),
                         'svc_f1': svc_f1, 'linearsvc_f1': scores['f1'], 'delta': scores['f1'] - svc_f1,
                         'abs_delta': abs(scores['f1'] - svc_f1), 'linearsvc_precision': scores['precision'],
                         'linearsvc_recall': scores['recall'],
                         'converged': not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                         'seconds': round(time.time() - started, 1)})
            print(f'LinearSVC check {name} seed {seed}: F1 {scores["f1"]:.4f} vs SVC {svc_f1:.4f}', flush=True)
        del frame
    decision = linearsvc_decision(rows)
    save_csv(Path(output) / 'linearsvc_check.csv', pd.DataFrame(rows))
    record = {**decision, 'linearsvc_check_sha256': file_sha256(Path(output) / 'linearsvc_check.csv'),
              'finished': time.ctime()}
    save_json(Path(output) / 'linearsvc_check.json', record)  # dấu hiệu bước 1 đã xong
    return record


def load_stage1(output):
    path = Path(output) / 'linearsvc_check.json'
    if not path.exists():
        return None
    record = _load_json(path)
    csv_path = Path(output) / 'linearsvc_check.csv'
    if not csv_path.exists() or file_sha256(csv_path) != record.get('linearsvc_check_sha256'):
        raise ConfigMismatch(f'{csv_path} changed after the LinearSVC check finished')
    return record


# ---------------------------------------------------------------------------------------------------------------
# Bước 2: đọc lại email thô theo Location
# ---------------------------------------------------------------------------------------------------------------

def strip_long_prefix(path):
    path = os.fspath(path)
    if path.startswith('\\\\?\\UNC\\'):
        return '\\\\' + path[8:]
    if path.startswith('\\\\?\\'):
        return path[4:]
    return path


def parse_location(location):
    """'<path>:message:<i>' hoặc '<path>:record:<n>' -> (path, kind, số)."""
    path, kind, number = str(location).rsplit(':', 2)
    if kind not in ('message', 'record'):
        raise ValueError(f'unknown Location form: {location}')
    return path, kind, int(number)


def location_key(location):
    """So sánh Location sau khi bỏ tiền tố \\\\?\\ (và không phân biệt hoa thường trên Windows)."""
    path, kind, number = parse_location(location)
    return f'{os.path.normcase(os.path.normpath(strip_long_prefix(path)))}:{kind}:{number}'


def _single_message_file(path):
    import load_data
    parents = [p.lower() for p in Path(strip_long_prefix(path)).parts[:-1]]
    return any(p in load_data.SINGLE_MESSAGE_DIRNAMES for p in parents)


def _malspam_root(path):
    import load_data
    if not strip_long_prefix(path).lower().endswith('.zip'):
        return None
    for parent in Path(strip_long_prefix(path)).parents:
        if parent.name.lower() == load_data.MALSPAM_DIRNAME:
            return parent
    return None


def read_raw_file(path, numbers):
    """{số message: bytes} của một file thô, theo đúng quy tắc của load_data._iter_rows/_prefetch_raw: cả file là
    một email khi thư mục corpus thuộc SINGLE_MESSAGE_DIRNAMES hoặc file không phải mbox, ngược lại tách mbox."""
    import load_data
    with open(load_data._win_long_path(path), 'rb') as handle:
        content = handle.read()
    name = os.path.basename(strip_long_prefix(path)).lower()
    if _single_message_file(path) or not (content.startswith(b'From ') or name.endswith('.mbox')):
        return {0: content}
    del content
    wanted, found = set(numbers), {}
    messages = load_data._iter_mbox_messages(path)
    try:
        for index, message in enumerate(messages):
            if index in wanted:
                found[index] = message
                if len(found) == len(wanted):
                    break
    finally:
        messages.close()
    return found


def read_csv_records(path, keys):
    """{location_key: email} của các dòng CSV cần (load_data._read_csv_emails, khớp row[3])."""
    import load_data
    wanted, found = set(keys), {}
    for row in load_data._read_csv_emails(path, with_metadata=True):
        key = location_key(row[3])
        if key in wanted:
            found[key] = row[0]
            if len(found) == len(wanted):
                break
    return found


def extract_fields(raw):
    """(subject, text, dedup_key) đúng như stage identity của pipeline_cache: parse một lần, rồi body, rồi khoá."""
    import preprocess
    if isinstance(raw, str):  # pipeline_cache.EmailStore lưu chuỗi dưới dạng utf-8 (surrogatepass)
        raw = raw.encode('utf-8', 'surrogatepass')
    msg = preprocess._parse_email(raw)
    plain, markup = preprocess._get_email_body(msg)
    key = preprocess.compute_dedup_key(msg)
    subject = msg.get('Subject')
    subject = '' if subject is None else str(subject)
    text = '\n'.join(dict.fromkeys(p for p in (plain, preprocess._strip_html(markup)) if p.strip()))
    return subject, text, key


def _extract_batch(raws):
    """raws: [bytes | str | None]; None (lỗi đọc file, đã ghi ở tiến trình chính) trả về None."""
    results = []
    for raw in raws:
        if raw is None:
            results.append(None)
            continue
        try:
            results.append(extract_fields(raw) + (None,))
        except Exception as exc:  # pipeline đã parse được mọi dòng của export, nên đây là lỗi đọc lại
            results.append(('', '', None, f'{type(exc).__name__}: {exc}'))
    return results


class _Extractor:
    """Parse theo lô, song song nhưng giữ đúng thứ tự; số lô đang chạy có giới hạn để không giữ hết email thô."""

    def __init__(self, workers):
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        self.window = deque()
        self.limit = max(2, 2 * workers)

    def submit(self, batch):
        """batch: [(chỉ số dòng, raw | None, lỗi | None)]; trả về [(chỉ số, kết quả, lỗi)] đã xong, theo thứ tự."""
        raws = [raw if error is None else None for _, raw, error in batch]
        future = self.pool.submit(_extract_batch, raws) if self.pool else _extract_batch(raws)
        self.window.append(([(i, error) for i, _, error in batch], future))
        done = []
        while len(self.window) >= self.limit:
            done.extend(self._pop())
        return done

    def _pop(self):
        meta, future = self.window.popleft()
        results = future.result() if self.pool else future
        return [(i, result, error) for (i, error), result in zip(meta, results)]

    def drain(self):
        done = []
        while self.window:
            done.extend(self._pop())
        return done

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)


def iter_split_raw(meta):
    """Sinh (chỉ số dòng, raw email | None, lý do lỗi | None) theo đúng thứ tự metadata. Các dòng cùng file nằm liền
    nhau trong export, nên mỗi file (mbox, CSV) chỉ được đọc một lần cho mỗi split; malspam đọc cả thư mục một lần."""
    import load_data
    locations = [parse_location(loc) for loc in meta.Location]
    keys = [location_key(loc) for loc in meta.Location]
    malspam, roots = {}, {}
    for (path, _, _), key in zip(locations, keys):
        root = _malspam_root(path)
        if root is not None:
            roots.setdefault(os.path.normcase(str(root)), (root, set()))[1].add(key)
    for root, wanted in roots.values():
        for row in load_data._iter_malspam_rows(root):
            key = location_key(row[3])
            if key in wanted:
                malspam[key] = row[0]
    for path, group in itertools.groupby(range(len(meta)), key=lambda i: locations[i][0]):
        group = list(group)
        if _malspam_root(path) is not None:
            for i in group:
                raw = malspam.pop(keys[i], None)
                yield i, raw, None if raw is not None else 'malspam message not found in its zip'
            continue
        kinds = {locations[i][1] for i in group}
        try:
            if kinds == {'record'}:
                found = read_csv_records(path, [keys[i] for i in group])
                messages = {i: found.get(keys[i]) for i in group}
            elif kinds == {'message'}:
                found = read_raw_file(path, [locations[i][2] for i in group])
                messages = {i: found.get(locations[i][2]) for i in group}
            else:
                raise ValueError('mixed record/message Locations for one file')
        except (OSError, ValueError, UnicodeError) as exc:
            for i in group:
                yield i, None, f'cannot read file ({type(exc).__name__}: {exc})'
            continue
        for i in group:
            raw = messages.pop(i)
            yield i, raw, None if raw is not None else 'record/message number not found in file'


def reread_split(meta, path, workers):
    """Đọc lại một split, ghi fields jsonl.gz (RecordId, subject, text) theo thứ tự metadata.
    Trả về (thống kê, danh sách lỗi); có lỗi thì không để lại file."""
    failures = []
    stats = {'rows': int(len(meta)), 'empty_subject': 0, 'empty_text': 0, 'empty_both': 0}
    expected = meta['_dedup_key'].astype(str).to_numpy()
    record_ids = meta['RecordId'].astype(str).to_numpy()
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    extractor = _Extractor(workers)
    written = 0

    def write(handle, done):
        nonlocal written
        for index, result, error in done:
            if index != written:
                raise RuntimeError('re-read results out of order')
            if error is None and result[3] is not None:
                error = f'parse error ({result[3]})'
            elif error is None and result[2] != expected[index]:
                error = 'dedup key mismatch'
            if error is not None:
                failures.append({'RecordId': record_ids[index], 'Location': meta.Location.iat[index],
                                 'reason': error})
            subject, text = ('', '') if result is None else result[:2]
            stats['empty_subject'] += not subject.strip()
            stats['empty_text'] += not text.strip()
            stats['empty_both'] += not (subject.strip() or text.strip())
            # ensure_ascii giữ được surrogate lẻ (header 8-bit qua compat32) mà vẫn là JSON hợp lệ.
            handle.write(json.dumps({'RecordId': record_ids[index], 'subject': subject, 'text': text}) + '\n')
            written += 1

    try:
        with gzip.open(tmp, 'wt', encoding='utf-8', newline='\n') as handle:
            batch = []
            for index, raw, error in iter_split_raw(meta):
                batch.append((index, raw, error))
                if len(batch) >= BATCH_SIZE:
                    write(handle, extractor.submit(batch))
                    batch = []
                if (index + 1) % 20000 == 0:
                    print(f'  re-read {index + 1}/{len(meta)}', flush=True)
            if batch:
                write(handle, extractor.submit(batch))
            write(handle, extractor.drain())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        extractor.close()
    if written != len(meta):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'wrote {written} of {len(meta)} rows')
    if failures:
        tmp.unlink(missing_ok=True)
    else:
        os.replace(tmp, path)
    return stats, failures


def run_reread(output, metas, workers):
    """Bước 2 cho cả ba split; split đã xong (sidecar fields_<split>.json khớp hash) được bỏ qua.
    Có dòng lỗi thì ghi reread_failures.csv và từ chối."""
    output = Path(output)
    records, failures = {}, []
    for split in SPLITS:
        path, sidecar = output / f'fields_{split}.jsonl.gz', output / f'fields_{split}.json'
        if sidecar.exists():
            record = _load_json(sidecar)
            if not path.exists() or file_sha256(path) != record.get('sha256'):
                raise ConfigMismatch(f'{path} changed after it was re-read; use a new --output folder')
            records[split] = record
            print(f'{split}: re-read already complete ({record["rows"]} rows)', flush=True)
            continue
        print(f'{split}: re-reading {len(metas[split])} raw emails', flush=True)
        started = time.time()
        stats, split_failures = reread_split(metas[split], path, workers)
        if split_failures:
            failures.extend({'Split': split, **f} for f in split_failures)
            print(f'{split}: {len(split_failures)} row(s) failed', flush=True)
            continue
        record = {**stats, 'dedup_key_mismatches': 0, 'missing': 0, 'sha256': file_sha256(path),
                  'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
        save_json(sidecar, record)  # dấu hiệu split đã đọc lại xong
        records[split] = record
        print(f'{split}: {stats["rows"]} rows, 0 dedup-key mismatches, empty subject {stats["empty_subject"]}, '
              f'empty body {stats["empty_text"]}', flush=True)
    report = output / 'reread_failures.csv'
    if failures:
        frame = pd.DataFrame(failures, columns=['Split', 'RecordId', 'Location', 'reason'])
        save_csv(report, frame)
        counts = frame.reason.str.replace(r' \(.*', '', regex=True).value_counts().to_dict()
        shown = ', '.join(frame.RecordId.head(20))
        hint = ('' if getaddresses_is_strict() or 'dedup key mismatch' not in counts else
                ' This Python lacks strict email.utils.getaddresses, which the v6 export was extracted with; run with '
                'a Python 3.11 that has it (e.g. .venv311, 3.11.16).')
        raise RereadFailed(f'{len(frame)} row(s) could not be re-read or have a different dedup key ({counts}); '
                           f'RecordIds listed in {report}; first: {shown}.{hint}')
    report.unlink(missing_ok=True)
    return records


# ---------------------------------------------------------------------------------------------------------------
# Bước 3: train trên train, chọn ngưỡng trên validation, chấm trên test
# ---------------------------------------------------------------------------------------------------------------

def load_fields(output, split, meta):
    subjects, texts = [], []
    with gzip.open(Path(output) / f'fields_{split}.jsonl.gz', 'rt', encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            record = json.loads(line)
            if index >= len(meta) or record['RecordId'] != meta.RecordId.iat[index]:
                raise ConfigMismatch(f'fields_{split}.jsonl.gz is not aligned with {split}_metadata.csv')
            subjects.append(record['subject'])
            texts.append(record['text'])
    if len(subjects) != len(meta):
        raise ConfigMismatch(f'fields_{split}.jsonl.gz has {len(subjects)} rows, expected {len(meta)}')
    return subjects, texts


def build_features(subjects, texts):
    """Như ephishgen_baseline.prepare_dataset nhưng không lọc dòng: 6 feature số từ text thô + text đã làm sạch."""
    frame = pd.DataFrame([eb.numeric_features(s, t) for s, t in zip(subjects, texts)],
                         columns=list(eb.NUMERIC_COLUMNS)).astype(int)
    frame['subject_clean'] = [eb.clean_text(s) for s in subjects]
    frame['text_clean'] = [eb.clean_text(t) for t in texts]
    return frame[list(eb.FEATURE_COLUMNS)]


def build_models(seed, svm_linear):
    models = eb.load_models(seed)
    if svm_linear:
        models['SVM'] = make_linearsvc(seed)
    return models


def model_scores(model, X):
    """Xác suất lớp dương (evaluate.positive_scores) nếu model có predict_proba, ngược lại decision_function."""
    from evaluate import positive_scores
    if hasattr(model, 'predict_proba'):
        return positive_scores(model, X), 'positive_class_probability'
    if list(model.classes_) != [0, 1]:
        raise ValueError('Classifier must have classes [0, 1]')
    scores = np.asarray(model.decision_function(X), dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Invalid decision_function scores')
    return scores, 'decision_function'


def _variant(model):
    from sklearn.naive_bayes import MultinomialNB
    return 'tfidf_only' if isinstance(model, MultinomialNB) else 'tfidf_numeric'


def score_path(output, name):
    return Path(output) / 'scores' / f'{name}.npz'


def load_model_record(output, name):
    """Bản ghi của model đã chấm xong (scores/<model>.json + .npz khớp hash), hoặc None."""
    sidecar = Path(output) / 'scores' / f'{name}.json'
    if not sidecar.exists():
        return None
    record = _load_json(sidecar)
    path = score_path(output, name)
    if not path.exists() or file_sha256(path) != record.get('sha256'):
        raise ConfigMismatch(f'{path} changed after {name} was scored; use a new --output folder')
    return record


def train_and_score(output, frames, labels, seed, svm_linear):
    """Fit mỗi biến thể ColumnTransformer một lần trên train rồi dùng chung cho các model của nó (TF-IDF và scaler
    tất định nên kết quả bằng fit từng pipeline). Điểm validation/test của từng model lưu riêng để chạy tiếp được."""
    from sklearn.exceptions import ConvergenceWarning
    (Path(output) / 'scores').mkdir(exist_ok=True)
    models = build_models(seed, svm_linear)
    variants = {name: _variant(model) for name, model in models.items()}
    pending = [n for n in TRAIN_ORDER if load_model_record(output, n) is None]
    for variant in ('tfidf_only', 'tfidf_numeric'):
        names = [n for n in pending if variants[n] == variant]
        if not names:
            continue
        started = time.time()
        transformer = eb.build_transformer(models[names[0]])
        X_train = transformer.fit_transform(frames['train'])
        X_val, X_test = transformer.transform(frames['validation']), transformer.transform(frames['test'])
        vocabulary = {step: len(transformer.named_transformers_[step].vocabulary_)
                      for step in ('subject_tfidf', 'text_tfidf')}
        transform_seconds = round(time.time() - started, 1)
        print(f'{variant}: {X_train.shape[1]} features {vocabulary}, {transform_seconds} s', flush=True)
        for name in names:
            model = models[name]
            started = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                warnings.filterwarnings('ignore', category=FutureWarning)  # 'penalty' của LR (giữ như notebook)
                model.fit(X_train, labels['train'])
            fitted = time.time()
            val_scores, kind = model_scores(model, X_val)
            test_scores, _ = model_scores(model, X_test)
            arrays = {'validation_scores': val_scores, 'test_scores': test_scores,
                      'validation_predict': np.asarray(model.predict(X_val), dtype=np.int8),
                      'test_predict': np.asarray(model.predict(X_test), dtype=np.int8)}
            path = score_path(output, name)
            tmp = path.with_name(path.stem + '.part.npz')
            np.savez(tmp, **arrays)
            os.replace(tmp, path)
            record = {'model': name, 'estimator': repr(model), 'variant': variant, 'score': kind,
                      'n_features': int(X_train.shape[1]), 'vocabulary': vocabulary,
                      'convergence_warnings': [str(w.message) for w in caught
                                               if issubclass(w.category, ConvergenceWarning)],
                      'seconds': {'transform': transform_seconds, 'fit': round(fitted - started, 1),
                                  'score': round(time.time() - fitted, 1)},
                      'sha256': file_sha256(path), 'finished': time.ctime()}
            save_json(Path(output) / 'scores' / f'{name}.json', record)  # dấu hiệu model đã chấm xong
            print(f'{name}: fit {record["seconds"]["fit"]} s', flush=True)
            models[name] = model = None
        del X_train, X_val, X_test, transformer
    return {name: load_model_record(output, name) for name in eb.MODELS}


def predict_metrics(y, predicted):
    """Số liệu của predict() (luật mặc định của model: 0,5 với xác suất, 0 với decision_function)."""
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'Precision@predict': float(precision_score(y, predicted, zero_division=0)),
            'Recall@predict': float(recall_score(y, predicted, zero_division=0)),
            'F1@predict': float(f1_score(y, predicted, zero_division=0)),
            'FPR@predict': float(fp / (fp + tn)) if fp + tn else None,
            'FP@predict': int(fp), 'FN@predict': int(fn)}


def evaluate_scores(output, metas, labels, records, min_precision):
    """Ngưỡng từ validation (không bao giờ dùng test), rồi số liệu test tổng và theo nguồn (cùng cột với
    evaluation_results.csv / evaluation_by_source.csv của evaluate.py)."""
    from sklearn.metrics import average_precision_score
    from evaluate import classification_metrics, select_threshold
    validation_rows, test_rows, source_rows = [], [], []
    test_meta = metas['test']
    scores_frame = test_meta[['RecordId', 'Source', 'Class']].copy()
    groups = test_meta.groupby('Source', dropna=False).groups
    for name in eb.MODELS:
        with np.load(score_path(output, name)) as stored:
            arrays = {key: stored[key] for key in stored.files}
        val_scores, test_scores = arrays['validation_scores'], arrays['test_scores']
        if len(val_scores) != len(labels['validation']) or len(test_scores) != len(labels['test']):
            raise ConfigMismatch(f'scores/{name}.npz is not aligned with the export')
        decision = select_threshold(labels['validation'], val_scores, min_precision)
        threshold = decision['threshold']
        estimator = records[name]['estimator'].split('(')[0]
        validation_rows.append({'Model': name, 'Estimator': estimator, 'Score': records[name]['score'], **decision,
                                'average_precision': float(average_precision_score(labels['validation'], val_scores)),
                                **predict_metrics(labels['validation'], arrays['validation_predict']),
                                'convergence_warning': bool(records[name]['convergence_warnings'])})
        test_rows.append({'Model': name, 'Estimator': estimator,
                          **classification_metrics(labels['test'], test_scores, threshold), 'Threshold': threshold,
                          'Precision-target-met-on-validation': decision['precision_target_met'],
                          **predict_metrics(labels['test'], arrays['test_predict'])})
        for source, indices in groups.items():
            idx = np.asarray(list(indices), dtype=int)
            source_rows.append({'Model': name, 'Source': source, 'Count': int(len(idx)),
                                **classification_metrics(labels['test'][idx], test_scores[idx], threshold)})
        scores_frame[name] = test_scores
    return pd.DataFrame(validation_rows), pd.DataFrame(test_rows), pd.DataFrame(source_rows), scores_frame


def _metric(value):
    return None if value is None or pd.isna(value) else float(value)


def compare_to_iap(iap_run, iap_hashes, test_meta, evaluation, by_source):
    """Precision/recall/F1/FPR test của từng model E-PhishGen cạnh model IAP được chọn trên validation (MLP), tổng
    (Source = ALL) và theo nguồn. Trả về (frame | None, thông tin); RecordId test khác export thì bỏ qua và nói rõ."""
    iap_run = Path(iap_run)
    if iap_hashes is None:
        return None, {'skipped': True, 'reason': f'{iap_run} lacks evaluation_results.csv, evaluation_by_source.csv, '
                                                 'test_metadata.csv or its run manifest'}
    manifest = _load_json(iap_run / 'dumped_models' / 'classification' / 'run_manifest.json')
    if manifest.get('artifacts', {}).get('test_metadata.csv') != iap_hashes['test_metadata.csv']:
        return None, {'skipped': True, 'reason': 'IAP test_metadata.csv differs from the hash in its run manifest'}
    iap_ids = pd.read_csv(iap_run / 'test_metadata.csv', usecols=['RecordId'], dtype=str).RecordId
    if len(iap_ids) != len(test_meta) or set(iap_ids) != set(test_meta.RecordId.astype(str)):
        return None, {'skipped': True, 'reason': 'IAP run test RecordIds differ from the export test split'}
    iap_model = manifest['selected_model']
    iap_eval = pd.read_csv(iap_run / 'evaluation_results.csv')
    iap_eval = iap_eval[iap_eval.Model == iap_model]
    if len(iap_eval) != 1:
        return None, {'skipped': True, 'reason': f'IAP evaluation_results.csv has no single row for {iap_model}'}
    iap_all = iap_eval.iloc[0]
    iap_source = pd.read_csv(iap_run / 'evaluation_by_source.csv')
    iap_source = {r['Source']: r for r in iap_source[iap_source.Model == iap_model].to_dict('records')}
    rows = []
    for ours in evaluation.to_dict('records'):
        scopes = [('ALL', ours['TN'] + ours['FP'] + ours['FN'] + ours['TP'], ours,
                   int(iap_all.TN + iap_all.FP + iap_all.FN + iap_all.TP), iap_all.to_dict())]
        for mine in by_source[by_source.Model == ours['Model']].to_dict('records'):
            theirs = iap_source.get(mine['Source'])
            scopes.append((mine['Source'], mine['Count'], mine, None if theirs is None else int(theirs['Count']),
                           theirs))
        for source, count, mine, iap_count, theirs in scopes:
            row = {'Source': source, 'Count': int(count), 'IAP_Count': iap_count, 'Model': ours['Model'],
                   'Threshold': float(ours['Threshold'])}
            row.update({metric: _metric(mine[metric]) for metric in COMPARED})
            row.update({'IAP_Model': iap_model, 'IAP_Threshold': float(iap_all['Threshold'])})
            row.update({f'IAP_{metric}': None if theirs is None else _metric(theirs[metric]) for metric in COMPARED})
            for metric in COMPARED:
                a, b = row[metric], row[f'IAP_{metric}']
                row[f'Delta_{metric}'] = None if a is None or b is None else a - b
            rows.append(row)
    frame = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(eb.MODELS)}
    frame = frame.assign(_scope=frame.Source != 'ALL', _model=frame.Model.map(order)).sort_values(
        ['_scope', 'Source', '_model'], kind='stable').drop(columns=['_scope', '_model']).reset_index(drop=True)
    return frame, {'skipped': False, 'iap_model': iap_model, 'iap_threshold': float(iap_all['Threshold']),
                   'counts_match': bool((frame.Count == frame.IAP_Count).all())}


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def default_workers():
    return max(1, min(4, os.cpu_count() or 1))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return number


def load_metadata(export):
    metas = {}
    for split in SPLITS:
        meta = pd.read_csv(Path(export) / f'{split}_metadata.csv',
                           usecols=['RecordId', 'Source', 'Location', 'Class', '_dedup_key'],
                           dtype={'RecordId': str, 'Source': str, 'Location': str, '_dedup_key': str})
        if meta.RecordId.duplicated().any() or not meta.Class.isin([0, 1]).all():
            raise ConfigMismatch(f'{split}_metadata.csv has duplicate RecordIds or labels outside 0/1')
        metas[split] = meta
    return metas


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Chạy baseline TF-IDF của E-PhishGen trên split v6 của IAP')
    parser.add_argument('--export', type=Path, required=True, help='Thư mục train.py --features-only (split v6)')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_ephishgen_tfidf/')
    parser.add_argument('--authors-data', type=Path, default=DEFAULT_AUTHORS_DATA,
                        help='8 CSV datasets_ML của tác giả (cho bước kiểm LinearSVC)')
    parser.add_argument('--replication', type=Path, default=DEFAULT_REPLICATION, help='Run tái lập 1a đã hoàn tất')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP cùng split để so sánh (chỉ đọc)')
    parser.add_argument('--workers', type=positive_int, default=default_workers(),
                        help='Số tiến trình parse email khi đọc lại (không đổi kết quả)')
    args = parser.parse_args(argv)
    try:
        eb.require_nltk()
    except RuntimeError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 3
    import train
    try:
        export_hashes = check_export(args.export)
        replication = check_replication(args.replication, args.authors_data)
        iap_hashes = check_iap_run(args.iap_run)
        config = config_record(export_hashes, replication, iap_hashes, train.SEED, train.MIN_VALIDATION_PRECISION)
        state = claim_output(args.output, config)
        lock = rep.acquire_lock(args.output)
    except (ConfigMismatch, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    output = Path(args.output)
    started = time.time()
    manifest = {'status': 'incomplete', 'config': config,
                'inputs': {'export': str(args.export), 'authors_data': str(args.authors_data),
                           'replication': str(args.replication), 'iap_run': str(args.iap_run)},
                'environment': {**library_versions(), **rep.git_state(), 'cpu_count': os.cpu_count(),
                                'workers': args.workers},
                'deviations': DEVIATIONS}
    try:
        print(f'{state} run in {output}', flush=True)
        stage1 = load_stage1(output)
        if stage1 is None:
            print('Stage 1: LinearSVC vs SVC(kernel="linear") on the authors\' data', flush=True)
            stage1 = run_linearsvc_check(output, args.authors_data, args.replication, replication)
        manifest['linearsvc_check'] = stage1
        print(f'Stage 1: mean |dF1| {stage1["mean_abs_delta_f1"]:.4f}, max dataset |dF1| '
              f'{stage1["max_dataset_abs_delta_f1"]:.4f} -> SVM = {stage1["svm_used"]}', flush=True)
        metas = load_metadata(args.export)
        print('Stage 2: re-reading raw email by Location', flush=True)
        manifest['reread'] = run_reread(output, metas, args.workers)
        print('Stage 3: train on train, thresholds on validation, metrics on test', flush=True)
        labels = {split: metas[split].Class.to_numpy(dtype=int) for split in SPLITS}
        if any(load_model_record(output, n) is None for n in eb.MODELS):
            frames = {}
            for split in SPLITS:
                subjects, texts = load_fields(output, split, metas[split])
                frames[split] = build_features(subjects, texts)
                del subjects, texts
                print(f'  {split}: features built', flush=True)
            records = train_and_score(output, frames, labels, train.SEED, stage1['passed'])
            del frames
        else:
            records = {n: load_model_record(output, n) for n in eb.MODELS}
        manifest['models'] = records
        validation, evaluation, by_source, scores = evaluate_scores(output, metas, labels, records,
                                                                    train.MIN_VALIDATION_PRECISION)
        save_csv(output / 'validation_results.csv', validation)
        save_csv(output / 'evaluation_results.csv', evaluation)
        save_csv(output / 'evaluation_by_source.csv', by_source)
        tmp = output / 'test_scores.csv.gz.part'
        scores.to_csv(tmp, index=False, compression='gzip')
        os.replace(tmp, output / 'test_scores.csv.gz')
        outputs = ['linearsvc_check.csv', 'validation_results.csv', 'evaluation_results.csv',
                   'evaluation_by_source.csv', 'test_scores.csv.gz']
        comparison, info = compare_to_iap(args.iap_run, iap_hashes, metas['test'], evaluation, by_source)
        manifest['comparison_to_iap'] = info
        if comparison is not None:
            save_csv(output / 'comparison_to_iap.csv', comparison)
            outputs.append('comparison_to_iap.csv')
        else:
            (output / 'comparison_to_iap.csv').unlink(missing_ok=True)
            print(f'IAP comparison skipped: {info["reason"]}', flush=True)
        manifest.update({'status': 'complete', 'test_rows': int(len(metas['test'])),
                         'outputs_sha256': {name: file_sha256(output / name) for name in outputs}})
        print(evaluation[['Model', 'Precision', 'Recall', 'F1-score', 'FPR', 'Threshold']].to_string(index=False),
              flush=True)
        return 0
    except (RereadFailed, ConfigMismatch) as exc:
        manifest.update({'status': 'refused', 'refusal': str(exc)})
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    finally:
        manifest['last_invocation'] = {'started': time.ctime(started), 'finished': time.ctime(),
                                       'seconds': round(time.time() - started, 1)}
        save_json(output / 'manifest.json', manifest)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    sys.exit(main())


