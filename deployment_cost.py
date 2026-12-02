"""Đo chi phí triển khai của IAP, E-PhishGen và DistilBERT đã đóng băng trên một mẫu cố định 1.000 email test v6.

Spec: _bmad-output/implementation-artifacts/spec-deployment-cost.md. Mẫu là 1.000 dòng test của
runs/2026-11-08_features_v6 (numpy default_rng(0), không lặp, sắp theo thứ tự export), đọc lại từ file thô bằng
ephishgen_iap.iter_split_raw; mọi dòng phải đọc được và khớp _dedup_key, sai thì chỉ ghi reread_failures.csv và
thoát mã 2 trước khi đo. Mỗi bộ phát hiện chạy từ email thô đến điểm trong một tiến trình con riêng (đo tuần tự,
không chạy song song), nên bộ nhớ đỉnh là của riêng nó:

- IAP MLP và IAP XGBoost (runs/2026-11-08_baseline_v6_local, ngưỡng run_manifest): .venv311.
- E-PhishGen MLP: transformer + MLP của 1b fit lại trên fields_train của 1b đúng như external_test.refit_and_score
  (trong tiến trình con riêng, không lưu pickle: model đi qua pipe sang tiến trình đo): .venv311.
- DistilBERT runs/2026-12-01_distilbert/selected_model trên CUDA (fp16 autocast như lúc train) và trên CPU (fp32):
  .venv ở gốc (torch).

Mỗi email ở batch 1 được bấm giờ theo ba bước (parse/trích feature, vector hoá, chấm điểm) bằng time.perf_counter:
50 email khởi động, rồi 3 lần lặp trên cả mẫu; thêm thông lượng theo lô (IAP/E-PhishGen cả mẫu, DistilBERT lô 64).
Điểm tính lại được kiểm với điểm đã lưu của từng run (verification.csv); sai ở phép kiểm có chặn thì thoát mã 2 và
không ghi bảng kết quả.

    .venv311/Scripts/python.exe deployment_cost.py --output runs/<YYYY-MM-DD>_cost \\
        [--export runs/2026-11-08_features_v6] [--iap-run runs/2026-11-08_baseline_v6_local] \\
        [--tfidf-run runs/2026-11-24_ephishgen_tfidf] [--distilbert-run runs/2026-12-01_distilbert] \\
        [--weights external/distilbert] [--iap-python .venv311/Scripts/python.exe] \\
        [--torch-python .venv/Scripts/python.exe]

Chỉ ghi vào thư mục --output mới hoặc rỗng; không chạy tiếp. Chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
Không đo song song với việc nặng khác: số liệu thời gian phụ thuộc máy đang rảnh.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
KIND = 'deployment_cost'
VERSION = 1  # Tăng khi đổi cách lấy mẫu/đo/kiểm.
CONFIG = 'run_config.json'
WORK = '_work'  # email thô và kết quả trung gian của tiến trình con; xoá khi xong
LOGS = 'logs'

DEFAULT_EXPORT = Path('runs/2026-11-08_features_v6')
DEFAULT_IAP_RUN = Path('runs/2026-11-08_baseline_v6_local')
DEFAULT_TFIDF_RUN = Path('runs/2026-11-24_ephishgen_tfidf')
DEFAULT_DISTILBERT_RUN = Path('runs/2026-12-01_distilbert')
DEFAULT_WEIGHTS = Path('external/distilbert')
DEFAULT_BLOCK_ABLATION = Path('runs/2026-11-28_block_ablation')
DEFAULT_E3_REFERENCE = Path('runs/2026-11-09_dataset_ablation/reference')
DEFAULT_IAP_PYTHON = Path('.venv311/Scripts/python.exe')
DEFAULT_TORCH_PYTHON = Path('.venv/Scripts/python.exe')

SAMPLE_SIZE = 1000
SAMPLE_SEED = 0
WARMUP = 50
REPEATS = 3
DISTILBERT_BATCH = 64
STAGES = ('parse', 'vectorize', 'score')
TIMED = STAGES + ('end_to_end',)
IAP_ENGINEERED_ATOL = 1e-5  # như external_test.REPRO_ATOL
EPHISHGEN_ATOL = 1e-6  # như external_test.EPHISHGEN_ATOL
IAP_MODELS = ('MLP', 'XGBoost')
EPHISHGEN_MODEL = 'MLP'
INFERENCE_KEYS = ('max_length', 'char_window', 'eval_batch_size', 'fp16_autocast')
RESULT_TABLES = ('latency.csv', 'throughput.csv', 'memory.csv', 'artifacts.csv', 'training_time.csv',
                 'latency_per_email.csv.gz')
VERIFICATION = 'verification.csv'
REREAD_FAILURES = 'reread_failures.csv'
# Script này và mọi module của dự án mà nó hoặc tiến trình con import (trực tiếp hoặc gián tiếp).
CODE_FILES = ('deployment_cost.py', 'ephishgen_iap.py', 'ephishgen_baseline.py', 'replicate_ephishgen.py',
              'external_test.py', 'download_ephishllm.py', 'distilbert_baseline.py', 'download_distilbert.py',
              'block_ablation.py', 'dataset_ablation.py', 'evaluate.py', 'train.py', 'preprocess.py',
              'pipeline_cache.py', 'load_data.py')

# Tiến trình con, chạy tuần tự theo thứ tự này. python: 'iap' (.venv311) hoặc 'torch' (.venv).
WORKERS = (
    {'name': 'iap_mlp', 'kind': 'iap', 'detector': 'IAP', 'model': 'MLP', 'device': 'cpu', 'python': 'iap'},
    {'name': 'iap_xgboost', 'kind': 'iap', 'detector': 'IAP', 'model': 'XGBoost', 'device': 'cpu', 'python': 'iap'},
    {'name': 'ephishgen_refit', 'kind': 'ephishgen_refit', 'detector': 'E-PhishGen', 'model': 'MLP',
     'device': 'cpu', 'python': 'iap'},
    {'name': 'ephishgen_mlp', 'kind': 'ephishgen', 'detector': 'E-PhishGen', 'model': 'MLP', 'device': 'cpu',
     'python': 'iap', 'stdin_from': 'ephishgen_refit'},
    {'name': 'distilbert_cuda', 'kind': 'distilbert', 'detector': 'DistilBERT', 'model': 'DistilBERT',
     'device': 'cuda', 'python': 'torch'},
    {'name': 'distilbert_cpu', 'kind': 'distilbert', 'detector': 'DistilBERT', 'model': 'DistilBERT',
     'device': 'cpu', 'python': 'torch'},
)
STAGE_DESCRIPTIONS = {
    'iap': {'parse': 'MIME parse + 134 engineered features + cleaned text (pipeline_cache._process, '
                     'preprocess.baseline_feature_vector)',
            'vectorize': 'Doc2Vec infer_vector (manifest inference_epochs) + feature scaler',
            'score': 'classifier predict_proba'},
    'ephishgen': {'parse': 'MIME parse + subject/body + 6 numeric features + stemmed cleaned text (build_features)',
                  'vectorize': 'ColumnTransformer.transform (subject/body TF-IDF + scaler)',
                  'score': 'MLPClassifier predict_proba'},
    'distilbert': {'parse': 'MIME parse + subject/body + compose',
                   'vectorize': 'WordPiece tokenization (head 512 tokens)',
                   'score': 'DistilBERT forward pass (CUDA fp16 autocast / CPU fp32)'},
    'stub': {'parse': 'stub', 'vectorize': 'stub', 'score': 'stub'},
}


class Refused(RuntimeError):
    """Từ chối chạy (exit 2) trước khi đo: đầu vào không khớp hash/thứ tự, thư mục output không mới."""


class WorkerFailed(RuntimeError):
    def __init__(self, name, returncode, log):
        super().__init__(f'worker {name} exited with code {returncode} (stderr in {log})')
        self.name, self.returncode, self.log = name, returncode, log


class Unavailable(RuntimeError):
    """Thiết bị của bộ phát hiện không có trên máy (ví dụ không có CUDA)."""


# ---------------------------------------------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------------------------------------------

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(values):
    return hashlib.sha256('\n'.join(map(str, values)).encode()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default), encoding='utf-8')
    os.replace(tmp, path)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f'not JSON serializable: {type(value).__name__}')


def save_csv(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    frame.to_csv(tmp, index=False, compression='gzip' if path.name.endswith('.gz') else None)
    os.replace(tmp, path)


def save_npz(path, arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + '.part.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES if (BASE_DIR / name).exists()}


def mb(value):
    return None if value is None else round(value / 2 ** 20, 2)


# ---------------------------------------------------------------------------------------------------------------
# Bộ nhớ tiến trình và thông tin máy (chỉ stdlib ctypes, không psutil)
# ---------------------------------------------------------------------------------------------------------------

class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


class _PowerStatus(ctypes.Structure):
    _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte),
                ('BatteryLifePercent', ctypes.c_ubyte), ('SystemStatusFlag', ctypes.c_ubyte),
                ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]


def process_memory():
    """Working set hiện tại/đỉnh và private bytes hiện tại/đỉnh của chính tiến trình này (byte)."""
    if os.name == 'nt':
        kernel32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters),
                                               ctypes.c_ulong)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError('GetProcessMemoryInfo failed')
        return {'working_set': int(counters.WorkingSetSize), 'peak_working_set': int(counters.PeakWorkingSetSize),
                'private': int(counters.PagefileUsage), 'peak_private': int(counters.PeakPagefileUsage),
                'method': 'GetProcessMemoryInfo'}
    import resource  # ngoài Windows: chỉ có đỉnh RSS
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    return {'working_set': None, 'peak_working_set': int(peak), 'private': None, 'peak_private': None,
            'method': 'getrusage ru_maxrss'}


def _cpu_model():
    if os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return str(winreg.QueryValueEx(key, 'ProcessorNameString')[0]).strip()
        except OSError:
            pass
    return platform.processor() or None


def _physical_cores():
    """Số nhân vật lý qua GetLogicalProcessorInformation (RelationProcessorCore = 0); None nếu không đọc được."""
    if os.name != 'nt':
        return None
    try:
        kernel32 = ctypes.WinDLL('kernel32')
        length = ctypes.c_ulong(0)
        kernel32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        buffer = ctypes.create_string_buffer(length.value)
        if not kernel32.GetLogicalProcessorInformation(buffer, ctypes.byref(length)):
            return None
        pointer = ctypes.sizeof(ctypes.c_void_p)
        size = pointer + 8 + 16 if pointer == 8 else pointer + 4 + 16  # ULONG_PTR, enum (+ đệm), union 16 byte
        raw = buffer.raw[:length.value]
        return sum(1 for i in range(0, len(raw) - size + 1, size)
                   if int.from_bytes(raw[i + pointer:i + pointer + 4], 'little') == 0)
    except (OSError, AttributeError, ValueError):
        return None


def _total_ram():
    if os.name == 'nt':
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.WinDLL('kernel32').GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None
    try:
        return int(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))
    except (ValueError, OSError, AttributeError):
        return None


def _power():
    if os.name != 'nt':
        return {}
    status = _PowerStatus()
    if not ctypes.WinDLL('kernel32').GetSystemPowerStatus(ctypes.byref(status)):
        return {}
    plan = _command(['powercfg', '/getactivescheme'])
    return {'ac_line': {0: 'offline', 1: 'online'}.get(status.ACLineStatus, 'unknown'),
            'battery_percent': None if status.BatteryLifePercent == 255 else int(status.BatteryLifePercent),
            'power_scheme': plan}


def _command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def machine_info():
    gpu = _command(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'])
    return {'cpu_model': _cpu_model(), 'logical_cores': os.cpu_count(), 'physical_cores': _physical_cores(),
            'ram_bytes': _total_ram(), 'ram_gb': None if _total_ram() is None else round(_total_ram() / 2 ** 30, 2),
            'platform': platform.platform(), 'nvidia_smi': gpu, **_power()}


def worker_environment():
    """Phiên bản trình thông dịch/thư viện đã nạp và số luồng (đọc sau khi đo)."""
    versions = {}
    for module in ('numpy', 'pandas', 'sklearn', 'scipy', 'xgboost', 'gensim', 'nltk', 'magika', 'torch',
                   'transformers', 'tokenizers', 'safetensors'):
        if module in sys.modules:
            versions[module] = getattr(sys.modules[module], '__version__', None)
    threads = {name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        threads['torch_num_threads'] = torch.get_num_threads()
        threads['torch_num_interop_threads'] = torch.get_num_interop_threads()
        versions['torch_cuda'] = torch.version.cuda
    try:
        from threadpoolctl import threadpool_info
        threads['threadpools'] = [{k: v for k, v in pool.items() if k in ('user_api', 'internal_api', 'num_threads',
                                                                          'version')} for pool in threadpool_info()]
    except ImportError:
        threads['threadpools'] = None
    return {'python': platform.python_version(), 'executable': sys.executable, 'libraries': versions,
            'threads': threads, 'python_hash_seed': os.environ.get('PYTHONHASHSEED')}


# ---------------------------------------------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------------------------------------------

def draw_sample(rows, size=SAMPLE_SIZE, seed=SAMPLE_SEED):
    """Chỉ số dòng test được chọn (không lặp, tăng dần) bằng numpy default_rng(seed)."""
    if not 0 < size <= rows:
        raise ValueError(f'sample size {size} must be in 1..{rows}')
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=size, replace=False))


def summarize_ms(seconds):
    """Trung vị, p95 (numpy percentile, nội suy tuyến tính), trung bình và lớn nhất, đơn vị mili giây."""
    ms = np.asarray(seconds, dtype=np.float64).ravel() * 1000.0
    if not len(ms):
        return {'Median_ms': None, 'P95_ms': None, 'Mean_ms': None, 'Max_ms': None}
    return {'Median_ms': float(np.median(ms)), 'P95_ms': float(np.percentile(ms, 95)),
            'Mean_ms': float(ms.mean()), 'Max_ms': float(ms.max())}


def expit(values):
    from scipy.special import expit as scipy_expit  # như distilbert_baseline.probabilities
    return scipy_expit(np.asarray(values, dtype=np.float64))


# ---------------------------------------------------------------------------------------------------------------
# Tiến trình con: bộ phát hiện
# ---------------------------------------------------------------------------------------------------------------

def message_fields(raw):
    """(subject, body) đúng như ephishgen_iap.extract_fields nhưng không tính khoá dedup (khoá dedup không thuộc bộ
    phát hiện nào). Phép kiểm điểm/token của E-PhishGen và DistilBERT bảo đảm kết quả giống hệt."""
    import preprocess
    if isinstance(raw, str):
        raw = raw.encode('utf-8', 'surrogatepass')
    msg = preprocess._parse_email(raw)
    plain, markup = preprocess._get_email_body(msg)
    subject = msg.get('Subject')
    subject = '' if subject is None else str(subject)
    text = '\n'.join(dict.fromkeys(p for p in (plain, preprocess._strip_html(markup)) if p.strip()))
    return subject, text


class StubDetector:
    """Chỉ cho test: điểm tất định theo độ dài email. job['fail'] làm hỏng lúc nạp, job['unavailable'] báo thiếu
    thiết bị."""

    def __init__(self, job):
        self.job = job

    def load(self):
        if self.job.get('fail'):
            raise RuntimeError('stub failure requested')
        if self.job.get('unavailable'):
            raise Unavailable('stub device unavailable')
        self.received = sys.stdin.buffer.read().decode('utf-8') if self.job.get('read_stdin') else None

    def parse(self, raw):
        return [len(raw)]

    def vectorize(self, parsed):
        return np.asarray(parsed, dtype=np.float64).reshape(-1, 1)

    def score(self, X):
        return (X[:, 0] % 7) / 7

    def parse_batch(self, raws):
        return [len(raw) for raw in raws]

    vectorize_batch = vectorize
    score_batch = score

    def keep(self, X):
        return X[0]

    def extras(self, kept):
        return {'kept': np.stack(kept)}

    def info(self):
        return {'stub': True, 'received': self.received}


class IapDetector:
    """Doc2Vec ⊕ 134 feature đã scale rồi một classifier của run IAP, đúng đường external_test (_iap_features,
    IapVectorizer, load_iap_model) mà kiểm tái lập 3a/3b dùng."""

    def __init__(self, job):
        self.job = job

    def load(self):
        import external_test as et
        from evaluate import positive_scores
        run = Path(self.job['iap_run'])
        manifest = load_json(run / 'dumped_models' / 'classification' / 'run_manifest.json')
        self.et, self.positive_scores = et, positive_scores
        self.vectorizer = et.IapVectorizer(run, manifest)
        self.model = et.load_iap_model(run, manifest['models'][self.job['model']])

    def parse(self, raw):
        return self.et._iap_features([raw])

    def vectorize(self, features):
        return self.vectorizer.transform(features)

    def score(self, X):
        return self.positive_scores(self.model, X)

    def parse_batch(self, raws):
        return self.et._iap_features(raws)

    vectorize_batch = vectorize
    score_batch = score

    def keep(self, X):
        return np.asarray(X[0], dtype=np.float32)

    def extras(self, kept):
        return {'X': np.stack(kept).astype(np.float32)}

    def info(self):
        params = self.model.get_params() if hasattr(self.model, 'get_params') else {}
        return {'inference_epochs': self.vectorizer.epochs, 'estimator': type(self.model).__name__,
                'n_jobs': params.get('n_jobs'), 'nthread': params.get('nthread')}


class EphishgenDetector:
    """Transformer + MLP của 1b fit lại trong tiến trình ephishgen_refit, nhận qua stdin (pickle chỉ trong bộ nhớ)."""

    def __init__(self, job):
        self.job = job

    def load(self):
        import pickle
        import ephishgen_baseline as eb
        import ephishgen_iap as iap
        eb.require_nltk()
        bundle = pickle.load(sys.stdin.buffer)  # do chính ephishgen_refit của run này tạo
        self.iap, self.transformer, self.model = iap, bundle['transformer'], bundle['model']

    def parse(self, raw):
        subject, text = message_fields(raw)
        return self.iap.build_features([subject], [text])

    def vectorize(self, frame):
        return self.transformer.transform(frame)

    def score(self, X):
        return self.iap.model_scores(self.model, X)[0]

    def parse_batch(self, raws):
        fields = [message_fields(raw) for raw in raws]
        return self.iap.build_features([f[0] for f in fields], [f[1] for f in fields])

    vectorize_batch = vectorize
    score_batch = score

    def keep(self, X):
        return None

    def extras(self, kept):
        return {}

    def info(self):
        return {'estimator': repr(self.model), 'n_features_in': int(getattr(self.model, 'n_features_in_', 0))}


class DistilbertDetector:
    """selected_model/ của run 4a, tokenizer của thư mục trọng số đã ghim, hàm compose/encode_texts/predict_margins
    của distilbert_baseline. CUDA dùng fp16 autocast như lúc train, CPU chạy fp32."""

    def __init__(self, job):
        self.job = job

    def load(self):
        import torch
        if self.job['device'] == 'cuda' and not torch.cuda.is_available():
            raise Unavailable('torch.cuda.is_available() is false')
        import distilbert_baseline as db
        import tokenizers
        import transformers
        from transformers import AutoModelForSequenceClassification
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()
        run = Path(self.job['distilbert_run'])
        state = load_json(run / 'run_config.json')
        # Token và điểm được tạo lại bằng thư viện đang cài: phải đúng phiên bản đã train 4a.
        recorded = (state.get('config') or {}).get('libraries') or {}
        installed = {'torch': torch.__version__, 'transformers': transformers.__version__,
                     'tokenizers': tokenizers.__version__}
        differ = {k: (recorded.get(k), v) for k, v in installed.items() if recorded.get(k) != v}
        if differ:
            raise RuntimeError(f'library versions differ from the 4a run (recorded, installed): {differ}')
        hyper = state['config']['hyperparameters']
        self.hp = {k: hyper[k] for k in INFERENCE_KEYS}
        self.hp['eval_batch_size'] = int(self.job['batch'])
        self.db, self.torch = db, torch
        self.device = torch.device(self.job['device'])
        self.tokenizer = db.load_tokenizer(Path(self.job['weights']))
        self.pad_id = self.tokenizer.pad_token_id
        model, info = AutoModelForSequenceClassification.from_pretrained(
            str(run / 'selected_model'), local_files_only=True, use_safetensors=True, output_loading_info=True)
        problems = {k: v for k, v in info.items() if k in ('missing_keys', 'unexpected_keys', 'mismatched_keys') and v}
        if problems or model.config.num_labels != 2:
            raise RuntimeError(f'selected_model does not load as a complete 2-class model: {problems}')
        self.model = model.to(self.device)
        self.model.eval()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

    def parse(self, raw):
        subject, text = message_fields(raw)
        return self.db.SURROGATE.sub('�', self.db.compose(subject, text))

    def vectorize(self, text):
        return self.vectorize_batch([text])

    def score(self, tokens):
        return self.db.predict_margins(self.model, tokens, self.hp, self.device, self.pad_id)

    def parse_batch(self, raws):
        return [self.parse(raw) for raw in raws]

    def vectorize_batch(self, texts):
        encoded, _ = self.db.encode_texts(self.tokenizer, texts, self.hp['max_length'], self.hp['char_window'])
        lengths = [len(e) for e in encoded]
        return {'ids': np.concatenate(encoded).astype(np.int64),
                'offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}

    score_batch = score

    def keep(self, tokens):
        return tokens['ids'].copy()

    def extras(self, kept):
        lengths = [len(k) for k in kept]
        return {'token_ids': np.concatenate(kept).astype(np.int64),
                'token_offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}

    def cuda_memory(self):
        if self.device.type != 'cuda':
            return None
        torch = self.torch
        return {'cuda_allocated': int(torch.cuda.memory_allocated()),
                'cuda_max_allocated': int(torch.cuda.max_memory_allocated()),
                'cuda_max_reserved': int(torch.cuda.max_memory_reserved())}

    def info(self):
        record = {'device': str(self.device), 'hyperparameters': self.hp}
        if self.device.type == 'cuda':
            torch = self.torch
            record.update({'gpu_name': torch.cuda.get_device_name(0),
                           'cuda_allocated': int(torch.cuda.memory_allocated()),
                           'cuda_max_allocated': int(torch.cuda.max_memory_allocated()),
                           'cuda_max_reserved': int(torch.cuda.max_memory_reserved()),
                           'cudnn': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None})
        return record


DETECTORS = {'iap': IapDetector, 'ephishgen': EphishgenDetector, 'distilbert': DistilbertDetector,
             'stub': StubDetector}


def _one(scores):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) != 1:
        raise RuntimeError(f'batch-1 scoring returned {len(values)} values')
    return float(values[0])


def measure(detector, raws, warmup, repeats, memory=None, clock=time.perf_counter):
    """Khởi động bằng warmup email đầu, rồi repeats lần lặp batch 1 trên cả mẫu (thời gian từng bước của từng email),
    rồi thông lượng theo lô (khởi động một lô warmup email, rồi repeats lần trên cả mẫu).
    Trả về (mảng, danh sách vector giữ lại của lần lặp đầu)."""
    n = len(raws)
    warm = raws[:warmup]
    for raw in warm:
        detector.score(detector.vectorize(detector.parse(raw)))
    latency = np.empty((repeats, n, len(TIMED)), dtype=np.float64)
    scores = np.empty((repeats, n), dtype=np.float64)
    kept = [None] * n
    for repeat in range(repeats):
        for index, raw in enumerate(raws):
            t0 = clock()
            parsed = detector.parse(raw)
            t1 = clock()
            vector = detector.vectorize(parsed)
            t2 = clock()
            score = detector.score(vector)
            t3 = clock()
            latency[repeat, index] = (t1 - t0, t2 - t1, t3 - t2, t3 - t0)
            scores[repeat, index] = _one(score)
            if repeat == 0:
                kept[index] = detector.keep(vector)
        print(f'  batch-1 repeat {repeat + 1}/{repeats}: median end-to-end '
              f'{np.median(latency[repeat, :, -1]) * 1000:.2f} ms', flush=True)
    if memory is not None:
        memory['after_latency'] = process_memory()
        cuda = getattr(detector, 'cuda_memory', None)
        if cuda is not None and cuda() is not None:  # đỉnh CUDA của pha batch 1, trước pha lô
            memory['after_latency_cuda'] = cuda()
    if warm:
        detector.score_batch(detector.vectorize_batch(detector.parse_batch(warm)))
    batch = np.empty((repeats, len(TIMED)), dtype=np.float64)
    batch_scores = np.empty((repeats, n), dtype=np.float64)
    for repeat in range(repeats):
        t0 = clock()
        parsed = detector.parse_batch(raws)
        t1 = clock()
        vectors = detector.vectorize_batch(parsed)
        t2 = clock()
        values = np.asarray(detector.score_batch(vectors), dtype=np.float64).reshape(-1)
        t3 = clock()
        if len(values) != n:
            raise RuntimeError(f'batch scoring returned {len(values)} values for {n} emails')
        batch[repeat] = (t1 - t0, t2 - t1, t3 - t2, t3 - t0)
        batch_scores[repeat] = values
        print(f'  throughput repeat {repeat + 1}/{repeats}: {t3 - t0:.2f} s', flush=True)
    if memory is not None:
        memory['after_throughput'] = process_memory()
    arrays = {'latency': latency, 'scores': scores, 'batch_seconds': batch, 'batch_scores': batch_scores}
    return arrays, kept


def read_emails(path):
    with zipfile.ZipFile(path) as archive:
        names = sorted(archive.namelist())
        return [archive.read(name) for name in names]


def write_emails(path, raws):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
        for index, raw in enumerate(raws):
            archive.writestr(f'{index:05d}.eml', raw)


def refit_worker(job, payload):
    """Fit lại transformer tfidf_numeric + MLP của 1b trên fields_train (như external_test.refit_and_score: cùng
    build_models, build_transformer, cách bắt cảnh báo) rồi ghi pickle ra stdout cho tiến trình đo; không ghi file."""
    import pickle
    import warnings
    import ephishgen_baseline as eb
    import ephishgen_iap as iap
    from sklearn.exceptions import ConvergenceWarning
    eb.require_nltk()
    seconds = {}
    began = time.perf_counter()
    metas = iap.load_metadata(job['export'])
    subjects, texts = iap.load_fields(job['tfidf_run'], 'train', metas['train'])
    seconds['load_fields'] = time.perf_counter() - began
    began = time.perf_counter()
    frame = iap.build_features(subjects, texts)
    del subjects, texts
    seconds['build_features'] = time.perf_counter() - began
    labels = metas['train'].Class.to_numpy(dtype=int)
    print(f'  build_features: {len(frame)} train rows, {seconds["build_features"]:.0f} s', flush=True)
    model = iap.build_models(int(job['seed']), svm_linear=True)[EPHISHGEN_MODEL]
    if iap._variant(model) != 'tfidf_numeric':
        raise RuntimeError('the E-PhishGen MLP is expected to use the tfidf_numeric transformer')
    transformer = eb.build_transformer(model)
    began = time.perf_counter()
    X_train = transformer.fit_transform(frame)
    seconds['transformer_fit_transform'] = time.perf_counter() - began
    began = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        warnings.filterwarnings('ignore', category=FutureWarning)  # 'penalty' của LR (giữ như notebook)
        model.fit(X_train, labels)
    seconds['fit'] = time.perf_counter() - began
    print(f'  transformer {seconds["transformer_fit_transform"]:.0f} s, MLP fit {seconds["fit"]:.0f} s', flush=True)
    n_features = int(X_train.shape[1])
    del X_train, frame
    bundle = pickle.dumps({'transformer': transformer, 'model': model}, protocol=pickle.HIGHEST_PROTOCOL)
    payload.write(bundle)
    payload.flush()
    vocabulary = {step: len(transformer.named_transformers_[step].vocabulary_)
                  for step in ('subject_tfidf', 'text_tfidf')}
    record = {'name': job['name'], 'kind': job['kind'], 'available': True,
              'seconds': {k: round(v, 3) for k, v in seconds.items()},
              'pickled_bytes': {'transformer_and_model': len(bundle),
                                'transformer': len(pickle.dumps(transformer, protocol=pickle.HIGHEST_PROTOCOL)),
                                'model': len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))},
              'stop_words_attribute': any(hasattr(transformer.named_transformers_[s], 'stop_words_')
                                          for s in vocabulary),
              'vocabulary': vocabulary, 'n_features': n_features, 'estimator': repr(model),
              'train_rows': int(len(labels)),
              'convergence_warnings': [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
              'memory': {'end': process_memory()}, 'environment': worker_environment()}
    save_json(job['result_json'], record)
    return 0


def worker_main(name, job_path):
    """Điểm vào của tiến trình con. stdout chỉ dành cho dữ liệu (pickle của ephishgen_refit); log ra stderr."""
    if os.environ.get('PYTHONHASHSEED') != '0':
        print('worker must run under PYTHONHASHSEED=0', file=sys.stderr)
        return 3
    payload = sys.stdout.buffer
    sys.stdout = sys.stderr
    job = load_json(job_path)
    if job['kind'] == 'ephishgen_refit':
        return refit_worker(job, payload)
    if job['kind'] == 'stub_producer':  # chỉ cho test giao thức stdout -> stdin
        payload.write(job['payload'].encode('utf-8'))
        payload.flush()
        save_json(job['result_json'], {'name': name, 'kind': job['kind'], 'available': True,
                                       'memory': {'end': process_memory()}, 'environment': worker_environment()})
        return 0
    memory = {'start': process_memory()}
    raws = read_emails(job['emails'])
    memory['after_sample'] = process_memory()
    record = {'name': name, 'kind': job['kind'], 'detector': job.get('detector'), 'model': job.get('model'),
              'device': job.get('device'), 'sample_emails': len(raws), 'sample_bytes': int(sum(map(len, raws)))}
    detector = DETECTORS[job['kind']](job)
    began = time.perf_counter()
    try:
        detector.load()
    except Unavailable as exc:
        record.update({'available': False, 'reason': str(exc), 'environment': worker_environment()})
        save_json(job['result_json'], record)
        print(f'{name}: unavailable ({exc})', flush=True)
        return 0
    record['load_seconds'] = time.perf_counter() - began
    memory['after_load'] = process_memory()
    record['after_load'] = detector.info()
    print(f'{name}: loaded in {record["load_seconds"]:.2f} s; measuring {len(raws)} emails', flush=True)
    arrays, kept = measure(detector, raws, int(job['warmup']), int(job['repeats']), memory)
    memory['end'] = process_memory()
    record.update({'available': True, 'memory': memory, 'info': detector.info(),
                   'environment': worker_environment()})
    save_npz(job['result_npz'], {**arrays, **detector.extras(kept)})
    save_json(job['result_json'], record)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Điều phối: kiểm đầu vào, mẫu, đọc lại
# ---------------------------------------------------------------------------------------------------------------

def resolve_python(path):
    path = Path(path)
    path = path if path.is_absolute() else (Path.cwd() / path)
    if not path.is_file():
        raise Refused(f'interpreter {path} does not exist')
    return path.resolve()


def check_output(output, inputs):
    """--output phải mới hoặc rỗng, không trùng/chứa/nằm trong đầu vào. Không ghi gì."""
    output = Path(output)
    resolved = output.resolve()
    for folder in inputs:
        folder = Path(folder).resolve()
        if resolved == folder or folder in resolved.parents or resolved in folder.parents:
            raise Refused(f'--output must not overlap the input {folder}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise Refused(f'{output} exists and is not an empty folder; use a new --output')


def check_distilbert_static(run, test_ids_sha256):
    """Như distilbert_external.check_distilbert_run nhưng không cần torch (kiểm phiên bản thư viện làm trong tiến
    trình đo): run 4a hoàn tất, selected_model, token và điểm test khớp hash, cùng ghim trọng số, cùng RecordId test."""
    import download_distilbert as dl
    run = Path(run)
    path = run / 'run_config.json'
    if not path.exists():
        raise Refused(f'{path} is missing: not a DistilBERT baseline run')
    state = load_json(path)
    config = state.get('config') or {}
    if state.get('status') != 'complete' or config.get('kind') != 'distilbert_baseline' or \
            state.get('test_used_for_selection') is not False:
        raise Refused(f'{path} is not a complete DistilBERT baseline run selected without test data')
    selected = state.get('selected_model') or {}
    for name in ('model.safetensors', 'config.json'):
        file = run / 'selected_model' / name
        if selected.get(name) is None or not file.exists() or file_sha256(file) != selected[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    test_scores = state.get('test_scores') or {}
    if test_scores.get('checkpoint_sha256') != selected['model.safetensors'] or \
            test_scores.get('epoch') != state.get('selected_epoch'):
        raise Refused(f'{path}: test scores and selected_model do not belong together')
    tokens = (state.get('tokens') or {}).get('test') or {}
    for file, expected in ((run / 'tokens' / 'test.npz', tokens.get('sha256')),
                           (run / 'scores' / 'test.npz', test_scores.get('sha256'))):
        if expected is None or not file.exists() or file_sha256(file) != expected:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    if tokens.get('record_ids_sha256') != test_ids_sha256:
        raise Refused(f'{run}/tokens/test.npz rows are not the export test RecordIds (order included)')
    threshold = float((state.get('threshold') or {}).get('threshold', float('nan')))
    if not 0.0 <= threshold <= 1.0:
        raise Refused(f'{path} has no validation threshold in [0, 1]')
    hyper = config.get('hyperparameters') or {}
    missing = [k for k in INFERENCE_KEYS if k not in hyper]
    if missing:
        raise Refused(f'{path} lacks hyper-parameters {missing}')
    weights = {k: v for k, v in (config.get('weights') or {}).items() if k != 'path'}
    if weights != json.loads(json.dumps(dl.pins_record())):
        raise Refused(f'{path} was trained from other pretrained files than the pinned tokenizer/weights')
    return {'path': run.as_posix(), 'run_config_sha256': file_sha256(path), 'threshold': threshold,
            'selected_model': selected, 'tokens_test_sha256': tokens['sha256'],
            'scores_test_sha256': test_scores['sha256'], 'inference': {k: hyper[k] for k in INFERENCE_KEYS},
            'device_trained': config.get('device'), 'libraries': config.get('libraries')}


def check_inputs(args, metas):
    """Mọi phép kiểm đầu vào (hash, chữ ký tiền xử lý, ngưỡng, thứ tự dòng) trước khi ghi bất kỳ file nào."""
    import download_distilbert as dl
    import ephishgen_iap as iap
    import external_test as et
    export_hashes = iap.check_export(args.export)
    test_ids = metas['test'].RecordId.astype(str).tolist()
    test_ids_sha256 = text_sha256(test_ids)
    iap_manifest = et.check_iap_static(args.iap_run)
    missing = [m for m in IAP_MODELS if m not in iap_manifest['models']]
    if missing:
        raise Refused(f'{args.iap_run} has no {missing} in its run manifest')
    import pandas as pd
    iap_meta = pd.read_csv(Path(args.iap_run) / 'test_metadata.csv', usecols=['RecordId'], dtype={'RecordId': str})
    if iap_meta.RecordId.tolist() != test_ids:
        raise Refused(f'{args.iap_run}/test_metadata.csv RecordIds differ from the export test split')
    tfidf = et.check_tfidf_static(args.tfidf_run, export_hashes)
    tfidf_manifest = load_json(Path(args.tfidf_run) / 'manifest.json')
    mlp_sidecar = load_json(Path(args.tfidf_run) / 'scores' / f'{EPHISHGEN_MODEL}.json')
    mlp_npz = Path(args.tfidf_run) / 'scores' / f'{EPHISHGEN_MODEL}.npz'
    expected = ((tfidf_manifest.get('models') or {}).get(EPHISHGEN_MODEL) or {}).get('sha256')
    if not mlp_npz.exists() or file_sha256(mlp_npz) != mlp_sidecar.get('sha256') or expected != mlp_sidecar['sha256']:
        raise Refused(f'{mlp_npz} does not match the hash recorded in its sidecar and the 1b manifest')
    distil = check_distilbert_static(args.distilbert_run, test_ids_sha256)
    weights = dl.verify_folder(args.weights)
    settings = iap_manifest['settings']
    return {
        'export': {'path': Path(args.export).as_posix(), 'sha256': export_hashes,
                   'test_record_ids_sha256': test_ids_sha256, 'test_rows': len(test_ids)},
        'iap_run': {'path': Path(args.iap_run).as_posix(), 'pins': et.iap_pins(args.iap_run),
                    'artifacts_sha256': iap_manifest['artifacts'],
                    'thresholds': {m: float(iap_manifest['models'][m]['threshold']) for m in IAP_MODELS},
                    'selected_model': iap_manifest['selected_model'], 'doc2vec_dim': int(settings['doc2vec_dim']),
                    'inference_epochs': int(settings['inference_epochs'])},
        'tfidf_run': {'path': Path(args.tfidf_run).as_posix(), 'pins': et.tfidf_pins(args.tfidf_run),
                      'fields_sha256': tfidf['fields_sha256'], 'model': EPHISHGEN_MODEL,
                      'scores_sha256': mlp_sidecar['sha256'], 'threshold': float(tfidf['thresholds'][EPHISHGEN_MODEL])},
        'distilbert_run': distil,
        'weights': {'path': Path(args.weights).as_posix(), 'sha256': weights},
        'records': {key: record_hashes(args, key) for key in RECORD_FOLDERS},
    }


def reread_sample(sample):
    """Đọc lại email thô của mẫu (iter_split_raw) và kiểm khoá dedup. Trả về (danh sách bytes, danh sách lỗi)."""
    import ephishgen_iap as iap
    raws, failures, seen = [None] * len(sample), [], set()
    expected = sample['_dedup_key'].astype(str).to_numpy()
    for index, raw, error in iap.iter_split_raw(sample):
        seen.add(index)
        data = None
        if error is None:
            data = raw.encode('utf-8', 'surrogatepass') if isinstance(raw, str) else bytes(raw)
            try:
                key = iap.extract_fields(data)[2]
            except Exception as exc:  # export đã parse được mọi dòng, nên đây là lỗi đọc lại
                error = f'parse error ({type(exc).__name__}: {exc})'
            else:
                if key != expected[index]:
                    error = 'dedup key mismatch'
        if error is not None:
            failures.append({'RecordId': sample.RecordId.iat[index], 'Location': sample.Location.iat[index],
                             'reason': error})
        else:
            raws[index] = data
    for index in range(len(sample)):
        if index not in seen:
            failures.append({'RecordId': sample.RecordId.iat[index], 'Location': sample.Location.iat[index],
                             'reason': 'not yielded by iter_split_raw'})
    return raws, failures


# ---------------------------------------------------------------------------------------------------------------
# Điều phối: tiến trình con
# ---------------------------------------------------------------------------------------------------------------

def run_worker(python, spec, job, work, logs, stdin=None, capture=False):
    """Chạy một tiến trình con (PYTHONHASHSEED=0); stderr (và stdout khi không lấy dữ liệu) vào logs/<tên>.log.
    Mã thoát khác 0 thì WorkerFailed. Trả về stdout (bytes) khi capture."""
    name = spec['name']
    job_path = Path(work) / f'job_{name}.json'
    save_json(job_path, job)
    log_path = Path(logs) / f'{name}.log'
    environment = {**os.environ, 'PYTHONHASHSEED': '0', 'PYTHONIOENCODING': 'utf-8'}
    command = [str(python), str(SCRIPT), '--worker', name, '--job', str(job_path)]
    with open(log_path, 'wb') as log:
        process = subprocess.run(command, input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE if capture else log, stderr=log, cwd=str(BASE_DIR),
                                 env=environment)
    if process.returncode != 0:
        raise WorkerFailed(name, process.returncode, log_path)
    return process.stdout if capture else None


def worker_job(spec, args, inputs, work, warmup, repeats):
    job = {'name': spec['name'], 'kind': spec['kind'], 'detector': spec['detector'], 'model': spec['model'],
           'device': spec['device'], 'emails': str(Path(work) / 'emails.zip'), 'warmup': warmup, 'repeats': repeats,
           'result_json': str(Path(work) / f'{spec["name"]}.json'), 'result_npz': str(Path(work) / f'{spec["name"]}.npz')}
    if spec['kind'] == 'iap':
        job['iap_run'] = str(Path(args.iap_run).resolve())
    elif spec['kind'] == 'ephishgen_refit':
        import train
        job.update({'export': str(Path(args.export).resolve()), 'tfidf_run': str(Path(args.tfidf_run).resolve()),
                    'seed': int(train.SEED)})
    elif spec['kind'] == 'distilbert':
        job.update({'distilbert_run': str(Path(args.distilbert_run).resolve()),
                    'weights': str(Path(args.weights).resolve()), 'batch': DISTILBERT_BATCH})
    return job


def run_workers(specs, jobs, pythons, work, logs):
    """Chạy tuần tự; trả về {tên: {'record': json, 'arrays': dict | None}}. Dữ liệu stdout của tiến trình có
    stdin_from được chuyển sang stdin của tiến trình kế tiếp (không ghi ra đĩa)."""
    results, payloads = {}, {}
    consumers = {spec.get('stdin_from') for spec in specs}
    for spec in specs:
        name = spec['name']
        print(f'Worker {name} ({spec["python"]} interpreter)', flush=True)
        began = time.time()
        stdin = payloads.pop(spec['stdin_from']) if spec.get('stdin_from') else None
        output = run_worker(pythons[spec['python']], spec, jobs[name], work, logs, stdin=stdin,
                            capture=name in consumers)
        if name in consumers:
            payloads[name] = output
        record = load_json(jobs[name]['result_json'])
        record['wall_seconds'] = round(time.time() - began, 1)
        npz = Path(jobs[name]['result_npz'])
        arrays = None
        if npz.exists():
            with np.load(npz, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
        results[name] = {'record': record, 'arrays': arrays}
        print(f'  {name}: done in {record["wall_seconds"]} s', flush=True)
    return results


# ---------------------------------------------------------------------------------------------------------------
# Kiểm điểm tính lại
# ---------------------------------------------------------------------------------------------------------------

def _row(detector, model, device, path, check, rows, value, tolerance, bad, gated, record_ids, note=''):
    bad = np.asarray(bad, dtype=bool)
    ids = [str(record_ids[i]) for i in np.flatnonzero(bad)[:20]] if record_ids is not None else []
    return {'Detector': detector, 'Model': model, 'Device': device, 'Path': path, 'Check': check, 'Rows': int(rows),
            'Value': None if value is None else float(value), 'Tolerance': tolerance,
            'Mismatches': int(bad.sum()), 'Gated': bool(gated), 'Passed': not bool(bad.any()),
            'First_mismatch_RecordIds': ';'.join(ids), 'Note': note}


def _max(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmax(values)) if values.size else 0.0


def verify_iap(model, X_ours, X_stored, scores, batch_scores, stored_scores, threshold, record_ids, dim):
    """134 cột feature kỹ thuật trong IAP_ENGINEERED_ATOL và nhãn batch 1 (mọi lần lặp) giống nhãn của chính model
    trên vector đã lưu: có chặn. Sai lệch Doc2Vec, |Δ điểm|, lặp lại và đường lô: chỉ ghi lại (như 3a)."""
    args = ('IAP', model, 'cpu')
    X_ours, X_stored = np.asarray(X_ours, dtype=np.float64), np.asarray(X_stored, dtype=np.float64)
    engineered = np.abs(X_ours[:, dim:] - X_stored[:, dim:]).max(axis=1)
    doc2vec = np.abs(X_ours[:, :dim] - X_stored[:, :dim]).max(axis=1)
    stored_labels = np.asarray(stored_scores) >= threshold
    labels = np.asarray(scores) >= threshold
    n = len(X_ours)
    return [
        _row(*args, 'batch1', 'engineered_columns_max_abs_diff', n, _max(engineered), IAP_ENGINEERED_ATOL,
             ~(engineered <= IAP_ENGINEERED_ATOL), True, record_ids),
        _row(*args, 'batch1', 'doc2vec_columns_max_abs_diff', n, _max(doc2vec), None, np.zeros(n), False, record_ids,
             'recorded only: gensim inference depends on the hash seed of the unrecorded training run'),
        _row(*args, 'batch1', 'labels_equal_stored_vector_labels', n, (labels != stored_labels).any(axis=0).sum(),
             None, (labels != stored_labels).any(axis=0), True, record_ids, f'threshold {threshold!r}, all repeats'),
        _row(*args, 'batch1', 'score_max_abs_diff_vs_stored_vector', n,
             _max(np.abs(np.asarray(scores)[0] - stored_scores)), None, np.zeros(n), False, record_ids),
        *_common_rows(args, scores, batch_scores, threshold, record_ids),
    ]


def _common_rows(args, scores, batch_scores, threshold, record_ids, reference_labels=None):
    """Lặp lại cho cùng điểm, và đường lô so với batch 1: chỉ ghi lại."""
    scores, batch_scores = np.asarray(scores), np.asarray(batch_scores)
    n = scores.shape[1]
    repeat_diff = (scores != scores[0]).any(axis=0)
    batch_repeat_diff = (batch_scores != batch_scores[0]).any(axis=0)
    batch_labels = batch_scores[0] >= threshold
    single_labels = scores[0] >= threshold if reference_labels is None else reference_labels
    return [
        _row(*args, 'batch1', 'scores_identical_across_repeats', n, repeat_diff.sum(), None, repeat_diff, False,
             record_ids),
        _row(*args, 'batch', 'scores_identical_across_repeats', n, batch_repeat_diff.sum(), None, batch_repeat_diff,
             False, record_ids),
        _row(*args, 'batch', 'score_max_abs_diff_vs_batch1', n, _max(np.abs(batch_scores[0] - scores[0])), None,
             np.zeros(n), False, record_ids),
        _row(*args, 'batch', 'label_flips_vs_reference', n, (batch_labels != single_labels).sum(), None,
             batch_labels != single_labels, False, record_ids,
             'recorded only' if reference_labels is not None else 'recorded only (vs batch-1 labels)'),
    ]


def verify_ephishgen(scores, batch_scores, reference, threshold, record_ids):
    """|điểm − điểm 1b scores/MLP.npz| ≤ EPHISHGEN_ATOL và nhãn ở ngưỡng 1b giống hệt, mọi lần lặp batch 1: có chặn."""
    args = ('E-PhishGen', EPHISHGEN_MODEL, 'cpu')
    scores, reference = np.asarray(scores, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    diff = np.abs(scores - reference).max(axis=0)
    flips = ((scores >= threshold) != (reference >= threshold)).any(axis=0)
    n = scores.shape[1]
    return [
        _row(*args, 'batch1', 'score_max_abs_diff_vs_1b', n, _max(diff), EPHISHGEN_ATOL, ~(diff <= EPHISHGEN_ATOL),
             True, record_ids, 'all repeats'),
        _row(*args, 'batch1', 'labels_equal_1b', n, flips.sum(), None, flips, True, record_ids,
             f'threshold {threshold!r}, all repeats'),
        *_common_rows(args, scores, batch_scores, threshold, record_ids, reference_labels=reference >= threshold),
    ]


TOKEN_NOTE = ('recorded only (decision 2026-12-03): the DistilBERT worker parses with the root .venv (Python 3.11.2), '
              'whose html.parser strips some HTML (e.g. <noframes>) differently from Python 3.11.16, which extracted '
              'the 1b fields behind the 4a tokens (85 of 78,398 test rows differ)')


def split_tokens(ids, offsets):
    return [np.asarray(ids[offsets[i]:offsets[i + 1]], dtype=np.int64) for i in range(len(offsets) - 1)]


def verify_distilbert(device, available, tokens, reference_tokens, margins, batch_margins, reference_margins,
                      threshold, record_ids):
    """Nhãn CUDA batch 1 giống nhãn 4a (có chặn). Token so với token test của 4a, chênh lệch và nhãn CPU chỉ ghi lại
    (quyết định 2026-12-03: html.parser của .venv 3.11.2 bóc vài HTML, ví dụ <noframes>, khác 3.11.16 đã tạo field 1b
    sau token 4a; 85/78.398 dòng test)."""
    args = ('DistilBERT', 'DistilBERT', device)
    if not available:
        return [_row(*args, 'batch1', 'not_run', 0, None, None, [], False, None, f'{device} unavailable')]
    n = len(reference_tokens)
    token_bad = np.asarray([len(a) != len(b) or not np.array_equal(a, b) for a, b in zip(tokens, reference_tokens)]
                           + [True] * (n - len(tokens)))
    probabilities = expit(margins)
    reference = expit(reference_margins) >= threshold
    flips = ((probabilities >= threshold) != reference).any(axis=0)
    gated = device == 'cuda'
    diff = np.abs(np.asarray(margins) - np.asarray(reference_margins)).max(axis=0)
    return [
        _row(*args, 'batch1', 'tokens_equal_4a', n, token_bad.sum(), None, token_bad, False, record_ids,
             TOKEN_NOTE),
        _row(*args, 'batch1', 'labels_equal_4a', n, flips.sum(), None, flips, gated, record_ids,
             f'threshold {threshold!r}, all repeats' + ('' if gated else '; recorded only (CPU fp32)')),
        _row(*args, 'batch1', 'margin_max_abs_diff_vs_4a', n, _max(diff), None, np.zeros(n), False, record_ids),
        *_common_rows(args, expit(margins), expit(batch_margins), threshold, record_ids, reference_labels=reference),
    ]


def gated_failures(verification):
    """Số phép kiểm có chặn không đạt."""
    return int((verification.Gated.astype(bool) & ~verification.Passed.astype(bool)).sum())


def finish(output, verification, build_tables):
    """Ghi verification.csv; nếu có phép kiểm có chặn sai thì không ghi bảng kết quả nào và trả về 2. Ngược lại gọi
    build_tables() -> {tên file: DataFrame} và ghi đủ RESULT_TABLES, trả về 0."""
    output = Path(output)
    save_csv(output / VERIFICATION, verification)
    if gated_failures(verification):
        return 2
    tables = build_tables()
    missing = [name for name in RESULT_TABLES if name not in tables]
    if missing:
        raise RuntimeError(f'result tables missing: {missing}')
    for name in RESULT_TABLES:
        save_csv(output / name, tables[name])
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Bảng kết quả
# ---------------------------------------------------------------------------------------------------------------

PRODUCER_KINDS = ('ephishgen_refit', 'stub_producer')  # không đo độ trễ: chỉ tạo model cho tiến trình sau


def _measured_specs(specs):
    return [spec for spec in specs if spec['kind'] not in PRODUCER_KINDS]


def latency_table(specs, results):
    import pandas as pd
    rows = []
    for spec in _measured_specs(specs):
        result = results.get(spec['name'])
        available = bool(result and result['record'].get('available'))
        latency = result['arrays']['latency'] if available else None
        for k, stage in enumerate(TIMED):
            row = {'Detector': spec['detector'], 'Model': spec['model'], 'Device': spec['device'], 'Stage': stage,
                   'Stage_description': STAGE_DESCRIPTIONS[spec['kind']].get(stage, 'parse + vectorize + score'),
                   'Batch_size': 1, 'Available': available}
            if available:
                values = latency[:, :, k]
                row.update({'Emails': int(values.shape[1]), 'Repeats': int(values.shape[0]),
                            'Measurements': int(values.size), **summarize_ms(values),
                            'Repeat_medians_ms': ';'.join(f'{np.median(r) * 1000:.4f}' for r in values)})
            else:
                row.update({'Emails': None, 'Repeats': None, 'Measurements': None, **summarize_ms([]),
                            'Repeat_medians_ms': None,
                            'Note': (result or {}).get('record', {}).get('reason', 'not measured')})
            rows.append(row)
    return pd.DataFrame(rows)


def latency_per_email_table(specs, results, sample_frame):
    """Thời gian từng bước của từng email ở mỗi lần lặp batch 1 (để kiểm lại đuôi phân phối): một dòng cho mỗi
    email × bộ phát hiện × lần lặp."""
    import pandas as pd
    frames = []
    for spec in _measured_specs(specs):
        result = results.get(spec['name'])
        if not (result and result['record'].get('available')):
            continue
        latency = result['arrays']['latency']
        repeats, n = latency.shape[:2]
        if n != len(sample_frame):
            raise RuntimeError(f'{spec["name"]} timed {n} emails, the sample has {len(sample_frame)}')
        for repeat in range(repeats):
            frame = sample_frame[['RecordId', 'Source', 'raw_bytes']].reset_index(drop=True).copy()
            frame.insert(0, 'test_index', sample_frame['test_index'].to_numpy())
            frame['Detector'], frame['Model'], frame['Device'] = spec['detector'], spec['model'], spec['device']
            frame['Repeat'] = repeat + 1
            for k, stage in enumerate(TIMED):
                frame[f'{stage}_seconds'] = latency[repeat, :, k]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def throughput_table(specs, results):
    import pandas as pd
    rows = []
    for spec in _measured_specs(specs):
        result = results.get(spec['name'])
        available = bool(result and result['record'].get('available'))
        for k, stage in enumerate(TIMED):
            if spec['kind'] == 'distilbert':
                batching = (f'scored in batches of {DISTILBERT_BATCH} (sorted by length)' if stage == 'score' else
                            f'whole sample; scoring in batches of {DISTILBERT_BATCH}' if stage == 'end_to_end' else
                            'whole sample as one list')
            else:
                batching = 'whole sample as one batch'
            row = {'Detector': spec['detector'], 'Model': spec['model'], 'Device': spec['device'], 'Stage': stage,
                   'Batching': batching, 'Available': available}
            if available:
                seconds = result['arrays']['batch_seconds'][:, k]
                n = int(result['arrays']['batch_scores'].shape[1])
                median = float(np.median(seconds))
                row.update({'Emails': n, 'Repeats': int(len(seconds)), 'Median_seconds': median,
                            'Min_seconds': float(seconds.min()), 'Max_seconds': float(seconds.max()),
                            'Emails_per_second': n / median if median > 0 else None,
                            'Ms_per_email': median * 1000 / n})
            else:
                row.update({'Emails': None, 'Repeats': None, 'Median_seconds': None, 'Min_seconds': None,
                            'Max_seconds': None, 'Emails_per_second': None, 'Ms_per_email': None})
            rows.append(row)
    return pd.DataFrame(rows)


def memory_table(specs, results):
    import pandas as pd
    rows = []
    for spec in specs:
        result = results.get(spec['name'])
        record = (result or {}).get('record') or {}
        available = bool(record.get('available'))
        environment = record.get('environment') or {}
        memory = record.get('memory') or {}
        info = record.get('info') or {}
        after_load = record.get('after_load') or {}
        refit = spec['kind'] == 'ephishgen_refit'
        row = {'Detector': spec['detector'], 'Model': spec['model'], 'Device': spec['device'],
               'Phase': 'refit on 1b fields_train (training, not inference)' if refit else 'inference',
               'Worker': spec['name'], 'Python': environment.get('python'), 'Available': available,
               'Load_seconds': record.get('load_seconds'),
               'Sample_MB': mb(record.get('sample_bytes')),
               'Working_set_after_sample_MB': mb((memory.get('after_sample') or {}).get('working_set')),
               'Working_set_after_load_MB': mb((memory.get('after_load') or {}).get('working_set')),
               'Peak_working_set_after_load_MB': mb((memory.get('after_load') or {}).get('peak_working_set')),
               'Peak_working_set_after_latency_MB': mb((memory.get('after_latency') or {}).get('peak_working_set')),
               'Peak_working_set_MB': mb((memory.get('end') or {}).get('peak_working_set')),
               'Peak_private_MB': mb((memory.get('end') or {}).get('peak_private')),
               'CUDA_allocated_after_load_MB': mb(after_load.get('cuda_allocated')),
               'CUDA_max_allocated_after_latency_MB': mb((memory.get('after_latency_cuda') or {})
                                                         .get('cuda_max_allocated')),
               'CUDA_max_reserved_after_latency_MB': mb((memory.get('after_latency_cuda') or {})
                                                        .get('cuda_max_reserved')),
               'CUDA_max_allocated_MB': mb(info.get('cuda_max_allocated')),
               'CUDA_max_reserved_MB': mb(info.get('cuda_max_reserved')),
               'Note': record.get('reason', '')}
        rows.append(row)
    return pd.DataFrame(rows)


def doc2vec_breakdown(path):
    """Mảng trong model Doc2Vec đã pickle và mảng nào suy luận DBOW thực sự đọc (gensim infer_vector với
    learn_words/learn_hidden False: chỉ syn1neg/syn1, cum_table, sample_int và từ điển; không đọc dv.vectors của email
    train, và chỉ DM mới đọc wv.vectors). Trả về (dòng bảng, bản ghi thời gian train trong lifecycle_events)."""
    import pickle
    path = Path(path)
    with open(path, 'rb') as handle:
        model = pickle.load(handle)  # hash đã khớp run_manifest (check_iap_static)
    dbow = bool(getattr(model, 'sg', not model.dm))
    negative, hs = int(model.negative or 0), bool(model.hs)
    arrays = [('dv.vectors', getattr(model.dv, 'vectors', None), 'training document vectors (one per training email)',
               False),
              ('wv.vectors', getattr(model.wv, 'vectors', None), 'word vectors (read only by DM inference)', not dbow),
              ('syn1neg', getattr(model, 'syn1neg', None), 'negative-sampling output weights', negative > 0),
              ('syn1', getattr(model, 'syn1', None), 'hierarchical-softmax weights', hs),
              ('cum_table', getattr(model, 'cum_table', None), 'negative-sampling table', negative > 0)]
    for key, value in sorted(getattr(model.wv, 'expandos', {}).items()):
        arrays.append((f'wv.expandos[{key}]', value, 'per-word vocabulary attribute', key in ('sample_int',)
                       or (hs and key in ('code', 'point'))))
    for owner in ('wv', 'dv'):
        arrays.append((f'{owner}.vectors_lockf', getattr(getattr(model, owner), 'vectors_lockf', None),
                       'training lock factors', False))
    rows, total_arrays = [], 0
    for name, value, description, used in arrays:
        if value is None or not hasattr(value, 'nbytes'):
            continue
        total_arrays += int(value.nbytes)
        rows.append({'Component': f'model_dbow.pkl: {name}', 'Bytes': int(value.nbytes), 'Used_at_inference': used,
                     'Note': f'{description}; shape {tuple(value.shape)} {value.dtype}'})
    used = sum(r['Bytes'] for r in rows if r['Used_at_inference'] is True)
    other = path.stat().st_size - total_arrays
    rows.append({'Component': 'model_dbow.pkl: other (vocabulary dicts, settings, pickle overhead)', 'Bytes': other,
                 'Used_at_inference': 'unknown', 'Note': 'file bytes minus the arrays above; not classified (the '
                 'vocabulary key_to_index inside it is read, the rest is not analysed)'})
    rows.append({'Component': 'model_dbow.pkl: arrays read by DBOW inference (sum)', 'Bytes': used,
                 'Used_at_inference': True, 'Note': f'sum of the arrays marked True above; DBOW={dbow}, '
                 f'negative={negative}, hs={hs}, dbow_words={int(getattr(model, "dbow_words", 0))}; arithmetic share '
                 'only: a model stripped to these arrays was not built, loaded or tested'})
    trained = None
    for event in getattr(model, 'lifecycle_events', None) or []:
        match = re.search(r'took ([0-9.]+)s', str(event.get('msg', '')))
        if event.get('event') == 'train' and match:
            trained = {'seconds': float(match.group(1)), 'message': event.get('msg'),
                       'datetime': event.get('datetime'), 'platform': event.get('platform'),
                       'workers': getattr(model, 'workers', None), 'epochs': getattr(model, 'epochs', None),
                       'corpus_count': getattr(model, 'corpus_count', None)}
    del model
    return rows, trained


def artifacts_table(iap_run, distilbert_run, weights, refit_record, doc2vec_rows):
    """Byte trên đĩa của đúng các file mỗi bộ phát hiện cần khi suy luận; E-PhishGen: kích thước pickle trong bộ nhớ
    (không lưu). Thêm phân rã mảng của Doc2Vec."""
    import pandas as pd
    model_dir = Path(iap_run) / 'dumped_models' / 'classification'
    rows = []

    def add(detector, component, path, size, stored, used=True, note=''):
        rows.append({'Detector': detector, 'Component': component,
                     'Path': None if path is None else Path(path).as_posix(), 'Bytes': int(size), 'MB': mb(size),
                     'Stored': stored, 'Used_at_inference': used, 'Note': note})

    for model in IAP_MODELS:
        files = [model_dir / 'model_dbow.pkl', model_dir / 'feature_scaler.pkl',
                 model_dir / f'{model}.pkl']
        for file in files:
            add(f'IAP {model}', file.name, file, file.stat().st_size, True)
        add(f'IAP {model}', 'TOTAL (inference files)', None, sum(f.stat().st_size for f in files), True)
    sizes = (refit_record or {}).get('pickled_bytes') or {}
    if sizes:
        add('E-PhishGen MLP', 'ColumnTransformer (subject/body TF-IDF + scaler), pickled in memory', None,
            sizes['transformer'], False, note='not stored: refit in this run, passed to the measuring process by pipe')
        add('E-PhishGen MLP', 'MLPClassifier, pickled in memory', None, sizes['model'], False,
            note='not stored')
        add('E-PhishGen MLP', 'TOTAL (transformer + MLP in one pickle)', None, sizes['transformer_and_model'], False,
            note='not stored; pickle protocol HIGHEST_PROTOCOL')
    files = [Path(distilbert_run) / 'selected_model' / 'model.safetensors',
             Path(distilbert_run) / 'selected_model' / 'config.json']
    files += [Path(weights) / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')]
    for file in files:
        note = 'fine-tuned weights (fp32)' if file.name == 'model.safetensors' else \
            ('read by AutoTokenizer to resolve the tokenizer class' if file.parent == Path(weights) and
             file.name == 'config.json' else '')
        add('DistilBERT', f'{file.parent.name}/{file.name}', file, file.stat().st_size, True, note=note)
    add('DistilBERT', 'TOTAL (inference files)', None, sum(f.stat().st_size for f in files), True,
        note='pretrained external/distilbert/model.safetensors is not needed at inference')
    for row in doc2vec_rows:
        add('IAP (Doc2Vec breakdown)', row['Component'], model_dir / 'model_dbow.pkl'
            if '(sum)' not in row['Component'] else None, row['Bytes'],
            '(sum)' not in row['Component'], row['Used_at_inference'], row['Note'])
    return pd.DataFrame(rows)


# Bản ghi thời gian train có sẵn: (detector, giai đoạn, thư mục, file, đường khoá | None, khoá phần cứng | None).
# Không có ghi chú viết tay: mọi thông tin trong bảng đều đọc từ file nguồn.
RECORD_FOLDERS = ('export', 'iap_run', 'block_ablation', 'e3_reference', 'tfidf_run', 'distilbert_run')
TRAINING_RECORDS = (
    ('IAP', 'raw email -> 134 features + cleaned text, all splits (v6 export)', 'export', 'features_manifest.json',
     None, None),
    ('IAP', 'classifier tuning and fitting of the frozen run (9 classifiers)', 'iap_run',
     'dumped_models/classification/run_manifest.json', None, None),
    ('IAP', 'Doc2Vec training + vectorizing train/validation/test (block-ablation re-run)',
     'block_ablation', 'run_config.json', ('vectorize', 'seconds'), None),
    ('IAP MLP', 'grid tuning + fit on train, threshold on validation (block ablation, combined input)',
     'block_ablation', 'cells/combined/mlp/cell.json', ('seconds',), None),
    ('IAP XGBoost', 'grid tuning + fit on train, threshold on validation (block ablation, combined input)',
     'block_ablation', 'cells/combined/xgboost/cell.json', ('seconds',), None),
    ('IAP', 'E3 reference: Doc2Vec training + vectorizing', 'e3_reference', 'experiment.json',
     ('seconds', 'vectorize'), None),
    ('IAP', 'E3 reference: total (vectorizing + 9 classifiers tuned and scored)', 'e3_reference', 'experiment.json',
     ('seconds', 'total'), None),
    ('E-PhishGen', 're-read raw subject/body, train split', 'tfidf_run', 'fields_train.json', ('seconds',), None),
    ('E-PhishGen', 're-read raw subject/body, validation split', 'tfidf_run', 'fields_validation.json',
     ('seconds',), None),
    ('E-PhishGen', 're-read raw subject/body, test split', 'tfidf_run', 'fields_test.json', ('seconds',), None),
    ('E-PhishGen MLP', '1b: TF-IDF transformer fit on train + transform validation/test', 'tfidf_run',
     'scores/MLP.json', ('seconds', 'transform'), None),
    ('E-PhishGen MLP', '1b: MLP fit', 'tfidf_run', 'scores/MLP.json', ('seconds', 'fit'), None),
    ('E-PhishGen MLP', '1b: score validation + test', 'tfidf_run', 'scores/MLP.json', ('seconds', 'score'), None),
    ('DistilBERT', 'tokenize train split', 'distilbert_run', 'run_config.json', ('tokens', 'train', 'seconds'),
     ('config', 'device', 'name')),
    ('DistilBERT', 'tokenize validation split', 'distilbert_run', 'run_config.json',
     ('tokens', 'validation', 'seconds'), ('config', 'device', 'name')),
    ('DistilBERT', 'tokenize test split', 'distilbert_run', 'run_config.json', ('tokens', 'test', 'seconds'),
     ('config', 'device', 'name')),
    ('DistilBERT', 'fine-tune epoch 1', 'distilbert_run', 'run_config.json', ('epochs', 0, 'train_seconds'),
     ('config', 'device', 'name')),
    ('DistilBERT', 'score validation after epoch 1', 'distilbert_run', 'run_config.json',
     ('epochs', 0, 'validation_seconds'), ('config', 'device', 'name')),
    ('DistilBERT', 'fine-tune epoch 2', 'distilbert_run', 'run_config.json', ('epochs', 1, 'train_seconds'),
     ('config', 'device', 'name')),
    ('DistilBERT', 'score validation after epoch 2', 'distilbert_run', 'run_config.json',
     ('epochs', 1, 'validation_seconds'), ('config', 'device', 'name')),
    ('DistilBERT', 'score test once', 'distilbert_run', 'run_config.json', ('test_scores', 'seconds'),
     ('config', 'device', 'name')),
    ('DistilBERT', 'last invocation of the run (seconds_this_invocation)', 'distilbert_run', 'run_config.json',
     ('seconds_this_invocation',), ('config', 'device', 'name')),
)
# Một nguồn chỉ được dùng khi chính nó ghi là đã hoàn tất: {thư mục: (file, {khoá: giá trị bắt buộc})}.
COMPLETION = {
    'iap_run': ('dumped_models/classification/run_manifest.json', {'status': 'complete'}),
    'block_ablation': ('run_config.json', {'status': 'complete', 'reproduces_reference': True}),
    'e3_reference': ('experiment.json', {'status': 'complete'}),
    'tfidf_run': ('manifest.json', {'status': 'complete'}),
    'distilbert_run': ('run_config.json', {'status': 'complete'}),
}
NOT_COMPLETE = 'not recorded (source not complete)'


def source_complete(folders, key):
    """True khi file hoàn tất của thư mục ghi đúng mọi giá trị bắt buộc; thư mục không có điều kiện thì True."""
    if key not in COMPLETION:
        return True
    name, required = COMPLETION[key]
    path = Path(folders[key]) / name
    if not path.exists():
        return False
    data = load_json(path)
    return all(data.get(k) == v for k, v in required.items())


def lookup(data, keys):
    for key in keys:
        if isinstance(data, dict) and key in data:
            data = data[key]
        elif isinstance(data, list) and isinstance(key, int) and -len(data) <= key < len(data):
            data = data[key]
        else:
            return None
    return data


def record_hashes(args, key):
    folder = Path(getattr(args, key))
    files = {record[3] for record in TRAINING_RECORDS if record[2] == key}
    if key in COMPLETION:
        files.add(COMPLETION[key][0])
    files = sorted(files)
    return {name: file_sha256(folder / name) if (folder / name).exists() else None for name in files}


def training_table(folders, doc2vec_trained=None, refit_record=None):
    """Thời gian train chỉ từ bản ghi có sẵn, mỗi số kèm file nguồn; thiếu file/khoá thì 'not recorded', nguồn chưa ghi
    hoàn tất (COMPLETION) thì 'not recorded (source not complete)'."""
    import pandas as pd
    rows = []
    complete = {key: source_complete(folders, key) for key in RECORD_FOLDERS}
    for detector, stage, key, name, path, hardware_path in TRAINING_RECORDS:
        source = Path(folders[key]) / name
        data = load_json(source) if source.exists() and source.suffix == '.json' else None
        value = lookup(data, path) if (data is not None and path) else None
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        if numeric and not complete[key]:
            status, numeric = NOT_COMPLETE, False
        else:
            status = 'recorded' if numeric else 'not recorded'
        hardware = lookup(data, hardware_path) if (data is not None and hardware_path) else None
        rows.append({'Detector': detector, 'Stage': stage, 'Seconds': float(value) if numeric else None,
                     'Hours': round(float(value) / 3600, 3) if numeric else None, 'Status': status,
                     'Source': source.as_posix() + (f' [{"/".join(map(str, path))}]' if path else ''),
                     'Hardware': hardware if hardware else 'not recorded', 'Note': ''})
    model_file = Path(folders['iap_run']) / 'dumped_models' / 'classification' / 'model_dbow.pkl'
    recorded = bool(doc2vec_trained) and complete['iap_run']
    rows.insert(2, {'Detector': 'IAP', 'Stage': 'Doc2Vec training of the frozen run (gensim train call)',
                    'Seconds': doc2vec_trained['seconds'] if recorded else None,
                    'Hours': round(doc2vec_trained['seconds'] / 3600, 3) if recorded else None,
                    'Status': 'recorded' if recorded else (NOT_COMPLETE if doc2vec_trained else 'not recorded'),
                    'Source': f'{model_file.as_posix()} [lifecycle_events train message]',
                    'Hardware': (doc2vec_trained or {}).get('platform') or 'not recorded',
                    'Note': '' if not doc2vec_trained else
                    f'{doc2vec_trained["epochs"]} epochs, {doc2vec_trained["workers"]} worker thread(s), '
                    f'{doc2vec_trained["corpus_count"]} documents (model attributes)'})
    seconds = (refit_record or {}).get('seconds') or {}
    for label, field in (('read 1b fields_train', 'load_fields'), ('build features of train (stemming)',
                                                                   'build_features'),
                         ('TF-IDF transformer fit_transform on train', 'transformer_fit_transform'),
                         ('MLP fit', 'fit')):
        value = seconds.get(field)
        rows.append({'Detector': 'E-PhishGen MLP', 'Stage': f'this run refit: {label}',
                     'Seconds': value, 'Hours': None if value is None else round(value / 3600, 3),
                     'Status': 'measured in this run' if value is not None else 'not recorded',
                     'Source': 'run_config.json [workers/ephishgen_refit/seconds]',
                     'Hardware': 'this machine (run_config.json machine)', 'Note': ''})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Điều phối: toàn bộ
# ---------------------------------------------------------------------------------------------------------------

def update_state(output, **values):
    path = Path(output) / CONFIG
    state = load_json(path)
    state.update(values)
    save_json(path, state)
    return state


def config_record(args, inputs, sample, chosen, raws, pythons):
    return json.loads(json.dumps({
        'kind': KIND, 'version': VERSION,
        'sample': {'split': 'test', 'size': int(len(sample)), 'seed': int(args.seed), 'method':
                   'numpy.random.default_rng(seed).choice(test rows, size, replace=False), sorted',
                   'test_indices_sha256': text_sha256(chosen.tolist()),
                   'record_ids_sha256': text_sha256(sample.RecordId.tolist()),
                   'phishing': int(sample.Class.sum()), 'legitimate': int((sample.Class == 0).sum()),
                   'by_source': {str(k): int(v) for k, v in sample.Source.value_counts().sort_index().items()},
                   'raw_bytes': int(sum(map(len, raws))), 'raw_bytes_median': float(np.median([len(r) for r in raws]))},
        'protocol': {'warmup_emails': int(args.warmup), 'repeats': int(args.repeats), 'clock': 'time.perf_counter',
                     'latency_batch_size': 1, 'throughput': {'IAP': 'whole sample', 'E-PhishGen': 'whole sample',
                                                             'DistilBERT': f'batches of {DISTILBERT_BATCH}'},
                     'stages': {kind: STAGE_DESCRIPTIONS[kind] for kind in ('iap', 'ephishgen', 'distilbert')},
                     'workers': [{k: v for k, v in spec.items()} for spec in WORKERS],
                     'sequential_workers': True,
                     'memory': 'peak working set per worker process (GetProcessMemoryInfo), '
                               'torch.cuda.max_memory_allocated for CUDA'},
        'verification': {'iap_engineered_atol': IAP_ENGINEERED_ATOL, 'ephishgen_atol': EPHISHGEN_ATOL,
                         'gated': ['IAP engineered columns', 'IAP MLP/XGBoost batch-1 labels',
                                   'E-PhishGen batch-1 scores and labels', 'DistilBERT CUDA batch-1 labels'],
                         'recorded_only': ['IAP Doc2Vec columns and score differences',
                                           'DistilBERT tokens vs 4a (html.parser 3.11.2 vs 3.11.16)',
                                           'DistilBERT CPU labels',
                                           'batch-path differences', 'repeat identity']},
        'inputs': inputs,
        'interpreters': {'orchestrator': {'executable': sys.executable, 'python': platform.python_version()},
                         'iap': str(pythons['iap']), 'torch': str(pythons['torch'])},
        'machine': machine_info(),
        'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
        'code_sha256': code_hashes(),
    }, default=_json_default))


def load_references(args, inputs, chosen):
    """Giá trị đã lưu của từng run tại các dòng của mẫu (vector IAP + điểm của MLP/XGBoost trên vector đó, điểm 1b,
    token và margin 4a)."""
    import external_test as et
    from evaluate import positive_scores
    iap_run = Path(args.iap_run)
    X = np.load(iap_run / 'data_X_test.npy', mmap_mode='r', allow_pickle=False)
    X_stored = np.asarray(X[chosen], dtype=np.float32)
    del X
    manifest = load_json(et.iap_manifest_path(iap_run))
    iap_scores = {}
    for model in IAP_MODELS:
        estimator = et.load_iap_model(iap_run, manifest['models'][model])
        iap_scores[model] = positive_scores(estimator, X_stored)
        del estimator
    with np.load(Path(args.tfidf_run) / 'scores' / f'{EPHISHGEN_MODEL}.npz', allow_pickle=False) as archive:
        ephishgen = archive['test_scores'].astype(np.float64)
    if len(ephishgen) != inputs['export']['test_rows']:
        raise Refused('1b test scores do not cover the export test split')
    run = Path(args.distilbert_run)
    with np.load(run / 'tokens' / 'test.npz', allow_pickle=False) as archive:
        ids, offsets = archive['ids'], archive['offsets']
        tokens = [np.asarray(ids[offsets[i]:offsets[i + 1]], dtype=np.int64) for i in chosen]
    with np.load(run / 'scores' / 'test.npz', allow_pickle=False) as archive:
        margins = archive['margin'].astype(np.float64)
    return {'iap_X': X_stored, 'iap_scores': iap_scores, 'ephishgen_scores': ephishgen[chosen],
            'distilbert_tokens': tokens, 'distilbert_margins': margins[chosen]}


def build_verification(specs, results, references, inputs, record_ids):
    import pandas as pd
    rows = []
    for spec in _measured_specs(specs):
        result = results[spec['name']]
        arrays = result['arrays']
        available = bool(result['record'].get('available'))
        if spec['kind'] == 'iap':
            rows += verify_iap(spec['model'], arrays['X'], references['iap_X'], arrays['scores'],
                               arrays['batch_scores'], references['iap_scores'][spec['model']],
                               inputs['iap_run']['thresholds'][spec['model']], record_ids,
                               inputs['iap_run']['doc2vec_dim'])
        elif spec['kind'] == 'ephishgen':
            rows += verify_ephishgen(arrays['scores'], arrays['batch_scores'], references['ephishgen_scores'],
                                     inputs['tfidf_run']['threshold'], record_ids)
        elif spec['kind'] == 'distilbert':
            tokens = split_tokens(arrays['token_ids'], arrays['token_offsets']) if available else []
            rows += verify_distilbert(spec['device'], available, tokens, references['distilbert_tokens'],
                                      arrays['scores'] if available else None,
                                      arrays['batch_scores'] if available else None,
                                      references['distilbert_margins'], inputs['distilbert_run']['threshold'],
                                      record_ids)
        else:
            raise ValueError(f'no verification defined for worker kind {spec["kind"]!r} ({spec["name"]})')
    return pd.DataFrame(rows)


def overall_status(specs, results):
    """complete, hoặc complete_without_cuda khi tiến trình CUDA báo không có thiết bị."""
    for spec in specs:
        record = (results.get(spec['name']) or {}).get('record') or {}
        if spec['device'] == 'cuda' and not record.get('available'):
            return 'complete_without_cuda'
    return 'complete'


def run_measurements(output, specs, jobs, pythons, work, logs, started):
    """Mọi tiến trình con; một tiến trình hỏng thì run_config.json ghi status failed (log stderr đã ở logs/) và trả
    về None."""
    try:
        return run_workers(specs, jobs, pythons, work, logs)
    except WorkerFailed as exc:
        log = Path(exc.log)
        update_state(output, status='failed', failed_worker=exc.name, returncode=exc.returncode,
                     log=(log.relative_to(output) if log.is_relative_to(output) else log).as_posix(),
                     seconds=round(time.time() - started, 1), finished=time.ctime())
        print(f'Failed: {exc}', file=sys.stderr)
        return None


def worker_records(results):
    return {name: result['record'] for name, result in results.items()}


def run(args, specs=WORKERS):
    """Chạy toàn bộ. Trả về mã thoát: 0 xong, 1 tiến trình con hỏng hoặc lỗi bất ngờ, 2 từ chối/kiểm sai."""
    import pandas as pd
    output = Path(args.output).resolve()  # tiến trình con chạy với cwd = BASE_DIR
    started = time.time()
    folders = {key: getattr(args, key) for key in RECORD_FOLDERS}
    try:
        pythons = {'iap': resolve_python(args.iap_python), 'torch': resolve_python(args.torch_python)}
        check_output(output, [args.export, args.iap_run, args.tfidf_run, args.distilbert_run, args.weights,
                              args.block_ablation, args.e3_reference])
        import ephishgen_iap as iap
        metas = iap.load_metadata(args.export)
        inputs = check_inputs(args, metas)
    except (Refused, RuntimeError, OSError, ValueError, KeyError) as exc:  # ConfigMismatch, VerificationError
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    test = metas['test']
    del metas
    chosen = draw_sample(len(test), args.sample_size, args.seed)
    sample = test.iloc[chosen].reset_index(drop=True)
    print(f'Re-reading {len(sample)} sampled test emails from raw (seed {args.seed})', flush=True)
    raws, failures = reread_sample(sample)
    if failures:
        output.mkdir(parents=True, exist_ok=True)
        save_csv(output / REREAD_FAILURES, pd.DataFrame(failures, columns=['RecordId', 'Location', 'reason']))
        print(f'Refused: {len(failures)} sampled row(s) could not be re-read or have a different dedup key '
              f'(listed in {output / REREAD_FAILURES})', file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    config = config_record(args, inputs, sample, chosen, raws, pythons)
    save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime()})
    sample_frame = sample[['RecordId', 'Source', 'Class']].copy()
    sample_frame.insert(0, 'test_index', chosen)
    sample_frame['raw_bytes'] = [len(r) for r in raws]
    sample_frame['raw_sha256'] = [hashlib.sha256(r).hexdigest() for r in raws]
    save_csv(output / 'sample.csv', sample_frame)
    work, logs = output / WORK, output / LOGS
    work.mkdir()
    logs.mkdir()
    try:
        write_emails(work / 'emails.zip', raws)
        del raws
        jobs = {spec['name']: worker_job(spec, args, inputs, work, args.warmup, args.repeats) for spec in specs}
        results = run_measurements(output, specs, jobs, pythons, work, logs, started)
        if results is None:
            return 1
        print('Verifying recomputed scores against the stored run scores', flush=True)
        references = load_references(args, inputs, chosen)
        verification = build_verification(specs, results, references, inputs, sample.RecordId.tolist())
        doc2vec_rows, doc2vec_trained = None, None

        def tables():
            nonlocal doc2vec_rows, doc2vec_trained
            doc2vec_rows, doc2vec_trained = doc2vec_breakdown(
                Path(args.iap_run) / 'dumped_models' / 'classification' / 'model_dbow.pkl')
            refit = (results.get('ephishgen_refit') or {}).get('record')
            return {'latency.csv': latency_table(specs, results), 'throughput.csv': throughput_table(specs, results),
                    'latency_per_email.csv.gz': latency_per_email_table(specs, results, sample_frame),
                    'memory.csv': memory_table(specs, results),
                    'artifacts.csv': artifacts_table(args.iap_run, args.distilbert_run, args.weights, refit,
                                                     doc2vec_rows),
                    'training_time.csv': training_table(folders, doc2vec_trained, refit)}

        code = finish(output, verification, tables)
        common = {'workers': worker_records(results), 'seconds': round(time.time() - started, 1),
                  'finished': time.ctime(),
                  'code_changed_during_run': sorted(f for f, h in code_hashes().items()
                                                    if h != config['code_sha256'].get(f))}
        if code:
            update_state(output, status='verification_failed', gated_failures=gated_failures(verification), **common)
            print(f'Refused: {gated_failures(verification)} gated verification check(s) failed '
                  f'(see {output / VERIFICATION}); no result table written', file=sys.stderr)
            return 2
        status = overall_status(specs, results)
        outputs = ['sample.csv', VERIFICATION, *RESULT_TABLES]
        update_state(output, status=status, doc2vec_training_record=doc2vec_trained,
                     outputs_sha256={name: file_sha256(output / name) for name in outputs}, **common)
        latency = pd.read_csv(output / 'latency.csv')
        shown = latency[latency.Stage == 'end_to_end'][['Detector', 'Model', 'Device', 'Median_ms', 'P95_ms',
                                                        'Mean_ms']]
        print(shown.to_string(index=False), flush=True)
        print(f'Done ({status}): {output}', flush=True)
        return 0
    except Exception as exc:  # lỗi bất ngờ: ghi lại trạng thái thay vì để 'running'
        update_state(output, status='error', error=repr(exc), traceback=traceback.format_exc())
        print(f'Error: {exc!r}', file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)  # email thô của mẫu không ở lại trong thư mục run


def build_parser():
    parser = argparse.ArgumentParser(description='Đo chi phí triển khai của IAP, E-PhishGen và DistilBERT trên mẫu '
                                                 '1.000 email test v6 (xem README).')
    parser.add_argument('--output', type=Path, help='Thư mục mới runs/<YYYY-MM-DD>_cost')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Thư mục train.py --features-only (v6)')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP đã đóng băng')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run 1b ephishgen_iap.py')
    parser.add_argument('--distilbert-run', type=Path, default=DEFAULT_DISTILBERT_RUN, help='Run 4a DistilBERT')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Thư mục của download_distilbert.py')
    parser.add_argument('--block-ablation', type=Path, default=DEFAULT_BLOCK_ABLATION,
                        help='Run block_ablation.py (chỉ đọc thời gian train)')
    parser.add_argument('--e3-reference', type=Path, default=DEFAULT_E3_REFERENCE,
                        help='Thí nghiệm reference của dataset_ablation.py (chỉ đọc thời gian train)')
    parser.add_argument('--iap-python', type=Path, default=BASE_DIR / DEFAULT_IAP_PYTHON,
                        help='Trình thông dịch cho IAP và E-PhishGen (cần getaddresses strict)')
    parser.add_argument('--torch-python', type=Path, default=BASE_DIR / DEFAULT_TORCH_PYTHON,
                        help='Trình thông dịch có torch cho DistilBERT')
    parser.add_argument('--sample-size', type=int, default=SAMPLE_SIZE, help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, default=SAMPLE_SEED, help=argparse.SUPPRESS)
    parser.add_argument('--warmup', type=int, default=WARMUP, help=argparse.SUPPRESS)
    parser.add_argument('--repeats', type=int, default=REPEATS, help=argparse.SUPPRESS)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--job', type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    args = build_parser().parse_args(argv)
    if args.worker:
        return worker_main(args.worker, args.job)
    if args.output is None:
        build_parser().error('--output is required')
    # Như các bước khác của benchmark: chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(SCRIPT), *(argv if argv is not None else sys.argv[1:])],
                              env=environment).returncode
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
