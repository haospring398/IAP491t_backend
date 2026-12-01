"""Fine-tune distilbert-base-uncased trên đúng split train/validation/test v6 của IAP (pha 4a, baseline văn bản).

Spec: _bmad-output/implementation-artifacts/spec-distilbert-baseline.md. Đầu vào văn bản là subject + "\\n\\n" + body
mà bước 1b đã đọc lại từ email thô (runs/2026-11-24_ephishgen_tfidf/fields_<split>.jsonl.gz, ghim hash, thẳng hàng
với RecordId của export), cắt phần đầu còn 512 token. Vòng train là PyTorch thuần (không Trainer/accelerate),
fp16 autocast, seed 42 cho Python, NumPy và torch. Chỉ validation được dùng để chọn: epoch (AP validation cao nhất,
hoà thì epoch sớm hơn) và ngưỡng (evaluate.select_threshold, precision >= train.MIN_VALIDATION_PRECISION, như IAP và
1b). Tập test được chấm đúng một lần bằng checkpoint đã chọn, rồi so sánh trên cùng các dòng test với MLP của IAP
(runs/2026-11-08_baseline_v6_local, chấm lại trên data_X_test ở ngưỡng run_manifest) và MLP E-PhishGen 1b: bootstrap
cặp theo cụm _group (1.000 lần, seed 0) và McNemar chính xác, dùng helper của block_ablation.py.

    .venv/Scripts/python.exe distilbert_baseline.py --output runs/<YYYY-MM-DD>_distilbert \\
        [--export runs/2026-11-08_features_v6] [--tfidf-run runs/2026-11-24_ephishgen_tfidf] \\
        [--iap-run runs/2026-11-08_baseline_v6_local] [--weights external/distilbert]

Cần CUDA (--allow-cpu chỉ cho test). Trọng số phải được tải trước bằng download_distilbert.py; mỗi lần chạy kiểm lại
offline và nạp local_files_only, chỉ safetensors. Chạy tiếp ở mức bước qua sidecar có hash (token, checkpoint từng
epoch, điểm); run_config.json khác cấu hình, sidecar bị sửa hoặc file lock còn sót thì từ chối (exit 2). GPU không
tất định: không tuyên bố tái lập từng bit.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import download_distilbert as dl
import ephishgen_iap as iap
import external_test as et

BASE_DIR = Path(__file__).resolve().parent
KIND = 'distilbert_baseline'
VERSION = 1  # Tăng khi đổi cách dựng văn bản/train/chọn: thư mục cũ không còn cùng cấu hình.
MODEL_LABEL = 'DistilBERT'
ESTIMATOR = 'DistilBertForSequenceClassification'
IAP_MODEL = 'MLP'
EPHISHGEN_MODEL = 'MLP'
PARTNERS = (('IAP MLP', 'iap'), ('E-PhishGen MLP', 'ephishgen'))
SPLITS = iap.SPLITS
CONFIG = 'run_config.json'
DEFAULT_EXPORT = Path('runs/2026-11-08_features_v6')
DEFAULT_TFIDF_RUN = Path('runs/2026-11-24_ephishgen_tfidf')
DEFAULT_IAP_RUN = Path('runs/2026-11-08_baseline_v6_local')
DEFAULT_WEIGHTS = dl.DEFAULT_OUT
CODE_FILES = ('distilbert_baseline.py', 'download_distilbert.py', 'block_ablation.py', 'dataset_ablation.py',
              'ephishgen_iap.py', 'external_test.py', 'replicate_ephishgen.py', 'evaluate.py', 'train.py',
              'preprocess.py', 'pipeline_cache.py')
HYPERPARAMETERS = {
    'pretrained': 'distilbert-base-uncased',
    'text': 'subject + "\\n\\n" + body ("" when both are blank)',
    'max_length': 512, 'truncation': 'head',
    'epochs': 2, 'batch_size': 16, 'eval_batch_size': 64,
    'optimizer': 'torch.optim.AdamW', 'learning_rate': 3e-5, 'weight_decay': 0.01,
    'no_weight_decay': ['bias', 'LayerNorm.weight'],
    'schedule': 'linear warmup, then linear decay to 0 (per optimizer step)', 'warmup_ratio': 0.06,
    'max_grad_norm': 1.0, 'fp16_autocast': True, 'loss': 'cross-entropy (unweighted)',
    'seed': 42, 'epoch_seed': 'seed + epoch (shuffle order and torch RNG)',
    # Chỉ để tăng tốc tokenize: cắt tại khoảng trắng trước ký tự thứ char_window; kết quả giống hệt tokenize cả
    # văn bản (test kiểm), phần đầu không đủ token thì tokenize lại cả văn bản.
    'char_window': 16384,
    'selection': 'epoch with the highest validation average precision (ties -> earlier epoch)',
    'threshold': 'evaluate.select_threshold on the selected epoch\'s validation scores',
    'score': 'softmax probability of class 1 = sigmoid(logit_1 - logit_0)',
}
BOOTSTRAP = {'resamples': ba.BOOTSTRAP_RESAMPLES, 'seed': ba.BOOTSTRAP_SEED, 'unit': 'test _group cluster',
             'metrics': list(ba.PAIRED_METRICS), 'mcnemar': 'exact two-sided binomial'}
SURROGATE = re.compile('[\ud800-\udfff]')
LOG_EVERY = 500
DEVIATIONS = [
    'Text-only baseline: DistilBERT sees subject + "\\n\\n" + body re-read by the 1b run (text/plain plus stripped '
    'text/html, attachments ignored); no headers, URLs as written in the text only, no engineered features.',
    'Head truncation to 512 WordPiece tokens ([CLS] + 510 + [SEP]); longer emails lose their tail '
    '(counts per split in run_config.json "tokens").',
    'Lone surrogates (undecodable 8-bit header bytes kept by the 1b re-read) are replaced by U+FFFD, which the BERT '
    'normalizer deletes.',
    'One fine-tuning seed (42); GPU kernels (cuDNN/cuBLAS, fp16 autocast) are not bit-deterministic, so a rerun gives '
    'close but not bit-identical scores. No seed spread is measured.',
    'Fixed hyper-parameters (no search); only the epoch (validation AP) and the threshold (evaluate.select_threshold, '
    'validation precision floor) are selected, both on validation.',
    'IAP comparison partner: the IAP run\'s MLP rescored on its own data_X_test at its run_manifest threshold; '
    'E-PhishGen partner: the 1b MLP test scores at its 1b validation threshold. Same 78,398 test rows for all.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): đầu vào không khớp hash/thứ tự, cấu hình khác, sidecar bị sửa, lock còn sót."""


REFUSALS = (Refused, iap.ConfigMismatch, dl.VerificationError)


def file_sha256(path):
    return iap.file_sha256(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    iap.save_json(Path(path), value)


def save_csv(path, frame):
    iap.save_csv(Path(path), frame)


def save_csv_gz(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    frame.to_csv(tmp, index=False, compression='gzip')
    os.replace(tmp, path)


def record_ids_sha256(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()


def git_state():
    """Commit đang checkout và code của bước này có khác commit đó không; không có git thì ghi None."""
    def git(*args):
        result = subprocess.run(['git', *args], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit, changed = git('rev-parse', 'HEAD'), git('status', '--porcelain', '--', *CODE_FILES)
    except Exception:  # không có git: chỉ mất thông tin
        commit = changed = None
    return {'git_commit': commit, 'git_code_dirty': None if changed is None else bool(changed)}


# ---------------------------------------------------------------------------------------------------------------
# Môi trường
# ---------------------------------------------------------------------------------------------------------------

def library_versions():
    import safetensors
    import scipy
    import sklearn
    import tokenizers
    import torch
    import transformers
    return {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__,
            'torch_cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__,
            'safetensors': safetensors.__version__}


def pick_device(allow_cpu):
    """CUDA nếu có; không có thì chỉ chạy CPU khi --allow-cpu (dành cho test), ngược lại từ chối."""
    import torch
    if torch.cuda.is_available():
        return {'type': 'cuda', 'name': torch.cuda.get_device_name(0)}
    if allow_cpu:
        return {'type': 'cpu', 'name': platform.processor() or 'cpu'}
    raise Refused('CUDA is not available (torch.cuda.is_available() is false); --allow-cpu is for tests only')


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # cũng seed mọi GPU


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào
# ---------------------------------------------------------------------------------------------------------------

def load_test_groups(export, test_meta):
    """Cột _group của test_metadata.csv (đã kiểm hash qua check_export), thẳng hàng với metadata test."""
    frame = pd.read_csv(Path(export) / 'test_metadata.csv', usecols=['RecordId', '_group'], dtype={'RecordId': str})
    if not frame.RecordId.equals(test_meta.RecordId.reset_index(drop=True)) or frame._group.isna().any():
        raise Refused('test_metadata.csv _group column is missing values or not aligned with the test RecordIds')
    return frame._group.to_numpy()


def load_ephishgen_partner(tfidf_run, test_meta, thresholds):
    """Điểm test của MLP 1b (test_scores.csv.gz, hash đã kiểm), thẳng hàng với RecordId test của export."""
    frame = pd.read_csv(Path(tfidf_run) / 'test_scores.csv.gz', dtype={'RecordId': str})
    if EPHISHGEN_MODEL not in frame.columns:
        raise Refused(f'{tfidf_run}/test_scores.csv.gz has no {EPHISHGEN_MODEL} column')
    if not frame.RecordId.equals(test_meta.RecordId.reset_index(drop=True)):
        raise Refused(f'{tfidf_run}/test_scores.csv.gz RecordIds differ from the export test split (order included)')
    if not np.array_equal(frame.Class.to_numpy(), test_meta.Class.to_numpy()):
        raise Refused(f'{tfidf_run}/test_scores.csv.gz labels differ from the export test labels')
    scores = frame[EPHISHGEN_MODEL].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise Refused(f'{tfidf_run}/test_scores.csv.gz has non-finite {EPHISHGEN_MODEL} scores')
    return {'scores': scores, 'threshold': float(thresholds[EPHISHGEN_MODEL])}


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def config_record(export, export_hashes, tfidf_run, tfidf, iap_run, iap_manifest, weights, pins, hp, device,
                  precision_target):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    record = {
        'kind': KIND, 'version': VERSION,
        'export': {'path': Path(export).as_posix(), 'sha256': export_hashes},
        'tfidf_run': {'path': Path(tfidf_run).as_posix(), 'pins': et.tfidf_pins(tfidf_run),
                      'fields_sha256': tfidf['fields_sha256'], 'partner_model': EPHISHGEN_MODEL,
                      'partner_threshold': tfidf['thresholds'][EPHISHGEN_MODEL]},
        'iap_run': {'path': Path(iap_run).as_posix(), 'pins': et.iap_pins(iap_run),
                    'artifacts_sha256': iap_manifest['artifacts'], 'partner_model': IAP_MODEL,
                    'partner_threshold': et.read_iap_thresholds(iap_manifest)[IAP_MODEL]},
        'weights': {'path': Path(weights).as_posix(), **dl.pins_record(pins)},
        'hyperparameters': hp, 'precision_target': float(precision_target), 'bootstrap': BOOTSTRAP,
        'device': device, 'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
        'code_sha256': code_hashes(), 'libraries': library_versions()}
    return json.loads(json.dumps(record))  # tuple -> list: so sánh được với bản đọc từ JSON


def claim(output, config, inputs):
    """Chỉ ghi vào thư mục mới, hoặc thư mục của chính script này có cùng cấu hình. Mọi phép kiểm chạy trước khi
    ghi bất kỳ file nào. Trả về 'new' hoặc 'resume'."""
    output = Path(output)
    et.refuse_overlapping_output(output, *inputs)
    for parent in output.resolve().parents:
        if any((parent / name).exists() for name in ('manifest.json', 'features_manifest.json', CONFIG,
                                                     'ablation.json', ba.MARKER, 'experiment.json')):
            raise Refused(f'--output must not be inside another run folder ({parent})')
    marker = output / CONFIG
    if marker.exists():
        stored = load_json(marker).get('config') or {}
        if stored.get('kind') != KIND:
            raise Refused(f'{output} is not a DistilBERT baseline folder; use a new --output')
        if stored != config:
            raise Refused(f'{output} was started with a different configuration (differs at: '
                          f'{", ".join(ba._differences(stored, config))}); use a new --output folder')
        return 'resume'
    if output.exists() and any(output.iterdir()):
        raise Refused(f'{output} is not empty and is not a DistilBERT baseline folder; use a new --output')
    output.mkdir(parents=True, exist_ok=True)
    save_json(marker, {'config': config, 'status': 'running', 'created': time.ctime()})
    return 'new'


def acquire_lock(output):
    try:
        return iap.rep.acquire_lock(output)
    except RuntimeError as exc:
        raise Refused(str(exc)) from None


def update_state(output, **values):
    path = Path(output) / CONFIG
    state = load_json(path)
    state.update(values)
    save_json(path, state)
    return state


# ---------------------------------------------------------------------------------------------------------------
# Token
# ---------------------------------------------------------------------------------------------------------------

def compose(subject, text):
    """Văn bản đầu vào; subject và body đều trống thì là chuỗi rỗng ([CLS] [SEP])."""
    if not (subject.strip() or text.strip()):
        return ''
    return subject + '\n\n' + text


def load_tokenizer(weights):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True, use_fast=True)
    backend = tokenizer.backend_tokenizer
    backend.no_truncation()
    backend.no_padding()
    return tokenizer


def _head(text, window):
    """Phần đầu cắt tại khoảng trắng cuối cùng (space/tab/CR/LF, là ranh giới token của BERT) trước window ký tự;
    None nếu văn bản ngắn hơn window hoặc không có chỗ cắt."""
    if len(text) <= window:
        return None
    head = text[:window]
    cut = max(head.rfind(c) for c in ' \t\n\r')
    return head[:cut] if cut > 0 else None


def encode_texts(tokenizer, texts, max_length, window, chunk=1024):
    """Token id của từng văn bản như tokenizer(text, truncation=True, max_length=max_length) (cắt phần đầu).
    Trả về (danh sách mảng id, mảng bool bị cắt)."""
    backend = tokenizer.backend_tokenizer
    budget = max_length - 2
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    encoded, truncated = [], []
    for start in range(0, len(texts), chunk):
        batch = texts[start:start + chunk]
        heads = [_head(t, window) for t in batch]
        results = backend.encode_batch([t if h is None else h for t, h in zip(batch, heads)],
                                       add_special_tokens=False)
        for text, head, result in zip(batch, heads, results):
            ids = result.ids
            if head is not None and len(ids) <= budget:  # phần đầu chưa đủ token: tokenize cả văn bản
                ids = backend.encode(text, add_special_tokens=False).ids
            truncated.append(len(ids) > budget)
            encoded.append(np.asarray([cls] + ids[:budget] + [sep], dtype=np.int64))
    return encoded, np.asarray(truncated, dtype=bool)


def token_paths(output, split):
    folder = Path(output) / 'tokens'
    return folder / f'{split}.npz', folder / f'{split}.json'


def load_tokens(path):
    with np.load(path, allow_pickle=False) as archive:
        return {'ids': archive['ids'], 'offsets': archive['offsets']}


def tokenize_stage(output, tfidf_run, metas, tokenizer, hp, fields_sha256):
    """Token của 3 split (tokens/<split>.npz + sidecar .json có hash); split đã xong thì kiểm hash và đọc lại."""
    records, tokens = {}, {}
    for split in SPLITS:
        path, sidecar = token_paths(output, split)
        ids_hash = record_ids_sha256(metas[split].RecordId)
        key = {'split': split, 'fields_sha256': fields_sha256[split], 'record_ids_sha256': ids_hash,
               'max_length': hp['max_length'], 'char_window': hp['char_window']}
        if sidecar.exists():
            record = load_json(sidecar)
            if {k: record.get(k) for k in key} != key or not path.exists() or \
                    file_sha256(path) != record.get('sha256'):
                raise Refused(f'{path} or its sidecar changed after tokenization; use a new --output folder')
            print(f'{split}: tokens already cached ({record["rows"]} rows)', flush=True)
            records[split], tokens[split] = record, load_tokens(path)
            continue
        started = time.time()
        subjects, texts = iap.load_fields(tfidf_run, split, metas[split])  # thẳng hàng RecordId, sai thì từ chối
        empty_both = sum(not (s.strip() or t.strip()) for s, t in zip(subjects, texts))
        composed = [compose(s, t) for s, t in zip(subjects, texts)]
        del subjects, texts
        surrogates = sum(bool(SURROGATE.search(t)) for t in composed)
        composed = [SURROGATE.sub('�', t) for t in composed]
        encoded, truncated = encode_texts(tokenizer, composed, hp['max_length'], hp['char_window'])
        del composed
        lengths = np.asarray([len(e) for e in encoded], dtype=np.int64)
        dtype = np.uint16 if len(tokenizer) <= np.iinfo(np.uint16).max + 1 else np.uint32
        arrays = {'ids': np.concatenate(encoded).astype(dtype),
                  'offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}
        del encoded
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(path.stem + '.part.npz')
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        record = {**key, 'rows': int(len(lengths)), 'truncated': int(truncated.sum()),
                  'truncated_share': float(truncated.mean()) if len(truncated) else 0.0,
                  'empty_subject_and_body': int(empty_both), 'rows_with_surrogates_replaced': int(surrogates),
                  'mean_tokens': float(lengths.mean()) if len(lengths) else 0.0,
                  'median_tokens': float(np.median(lengths)) if len(lengths) else 0.0,
                  'dtype': np.dtype(dtype).name, 'sha256': file_sha256(path),
                  'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
        save_json(sidecar, record)  # dấu hiệu split đã tokenize xong
        print(f'{split}: {record["rows"]} rows tokenized, {record["truncated"]} truncated, '
              f'{record["empty_subject_and_body"]} empty subject and body, {record["seconds"]} s', flush=True)
        records[split], tokens[split] = record, arrays
    return records, tokens


def make_batch(tokens, indices, pad_id, device):
    import torch
    starts, stops = tokens['offsets'][indices], tokens['offsets'][indices + 1]
    width = int((stops - starts).max())
    ids = np.full((len(indices), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(indices), width), dtype=np.int64)
    for row, (start, stop) in enumerate(zip(starts, stops)):
        ids[row, :stop - start] = tokens['ids'][start:stop]
        mask[row, :stop - start] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)


# ---------------------------------------------------------------------------------------------------------------
# Model, optimizer, checkpoint
# ---------------------------------------------------------------------------------------------------------------

def build_model(weights, device, seed):
    """Trọng số tiền huấn luyện (safetensors, chỉ file local đã kiểm) + đầu phân loại 2 lớp khởi tạo bằng seed."""
    from transformers import AutoModelForSequenceClassification
    seed_everything(seed)
    model = AutoModelForSequenceClassification.from_pretrained(str(weights), num_labels=2, use_safetensors=True,
                                                               local_files_only=True)
    return model.to(device)


def build_optimizer(model, hp):
    import torch
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if any(n in name for n in hp['no_weight_decay']) else decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': hp['weight_decay']},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=hp['learning_rate'])


def learning_rate(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0.0, (total - step) / max(1, total - warmup))


def schedule_steps(n_train, hp):
    per_epoch = math.ceil(n_train / hp['batch_size'])
    total = per_epoch * hp['epochs']
    return per_epoch, total, max(1, int(round(hp['warmup_ratio'] * total)))


def checkpoint_paths(output, epoch):
    folder = Path(output) / 'checkpoints'
    return folder / f'epoch_{epoch}.safetensors', folder / f'epoch_{epoch}.json'


def resume_paths(output):
    folder = Path(output) / 'checkpoints'
    return folder / 'resume_state.safetensors', folder / 'resume_state.json'


def _save_safetensors(path, tensors=None, model=None):
    from safetensors.torch import save_file, save_model
    tmp = path.with_name(path.stem + '.part.safetensors')
    if model is not None:
        save_model(model, str(tmp))
    else:
        save_file(tensors, str(tmp))
    os.replace(tmp, path)


def save_resume_state(output, epoch, global_step, optimizer, scaler, weights_sha256):
    """Trạng thái AdamW (tensor, safetensors) + param_groups và GradScaler (JSON) sau epoch: không dùng pickle."""
    state = optimizer.state_dict()
    tensors, scalar_keys = {}, []
    for index, values in state['state'].items():
        for key, value in values.items():
            name = f'{index}.{key}'
            if value.dim() == 0:
                scalar_keys.append(name)
                value = value.reshape(1)
            tensors[name] = value.detach().cpu().contiguous()
    path, sidecar = resume_paths(output)
    _save_safetensors(path, tensors=tensors)
    groups = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in group.items()} for group in state['param_groups']]
    save_json(sidecar, {'epoch': int(epoch), 'global_step': int(global_step), 'weights_sha256': weights_sha256,
                        'optimizer_sha256': file_sha256(path), 'param_groups': groups, 'scalar_keys': scalar_keys,
                        'tuple_keys': sorted({k for g in state['param_groups'] for k, v in g.items()
                                              if isinstance(v, tuple)}),
                        'scaler': scaler.state_dict(), 'finished': time.ctime()})


def load_resume_state(output, epoch, weights_sha256, optimizer, scaler, device):
    from safetensors.torch import load_file
    path, sidecar = resume_paths(output)
    if not sidecar.exists() or not path.exists():
        raise Refused(f'{path} is missing: epoch {epoch} finished but its optimizer state is gone, so epoch '
                      f'{epoch + 1} cannot continue; use a new --output folder')
    record = load_json(sidecar)
    if record.get('epoch') != epoch or record.get('weights_sha256') != weights_sha256 or \
            file_sha256(path) != record.get('optimizer_sha256'):
        raise Refused(f'{path} does not belong to the finished epoch {epoch} or changed; use a new --output folder')
    tensors = load_file(str(path), device=str(device))
    state = {}
    for name, value in tensors.items():
        index, key = name.split('.', 1)
        state.setdefault(int(index), {})[key] = value.reshape(()) if name in record['scalar_keys'] else value
    groups = [{k: (tuple(v) if k in record['tuple_keys'] else v) for k, v in g.items()}
              for g in record['param_groups']]
    optimizer.load_state_dict({'state': state, 'param_groups': groups})
    if record['scaler']:
        scaler.load_state_dict(record['scaler'])
    return record['global_step']


def load_checkpoint(model, output, epoch):
    """Nạp trọng số epoch đã xong sau khi kiểm hash trong sidecar."""
    from safetensors.torch import load_model
    path, sidecar = checkpoint_paths(output, epoch)
    record = load_json(sidecar)
    if not path.exists() or file_sha256(path) != record.get('sha256'):
        raise Refused(f'{path} changed after epoch {epoch} finished; use a new --output folder')
    load_model(model, str(path), device=str(next(model.parameters()).device))
    return record


def finished_epoch(output, epoch):
    """Sidecar của epoch đã train xong (checkpoint khớp hash), hoặc None."""
    path, sidecar = checkpoint_paths(output, epoch)
    if not sidecar.exists():
        return None
    record = load_json(sidecar)
    if record.get('epoch') != epoch or not path.exists() or file_sha256(path) != record.get('sha256'):
        raise Refused(f'{path} changed after epoch {epoch} finished; use a new --output folder')
    return record


# ---------------------------------------------------------------------------------------------------------------
# Train và chấm
# ---------------------------------------------------------------------------------------------------------------

def train_epoch(model, optimizer, scaler, tokens, labels, epoch, global_step, hp, device, pad_id):
    """Một epoch; thứ tự xáo và RNG torch seed bằng seed + epoch (chạy tiếp được từ đầu epoch)."""
    import torch
    n = len(labels)
    per_epoch, total, warmup = schedule_steps(n, hp)
    order = np.random.default_rng(hp['seed'] + epoch).permutation(n)
    torch.manual_seed(hp['seed'] + epoch)
    use_amp = bool(hp['fp16_autocast']) and device.type == 'cuda'
    labels_tensor = torch.as_tensor(labels, dtype=torch.long)
    model.train()
    started, seen, loss_sum, window_sum, window_rows = time.time(), 0, 0.0, 0.0, 0
    for batch in range(per_epoch):
        indices = order[batch * hp['batch_size']:(batch + 1) * hp['batch_size']]
        input_ids, mask = make_batch(tokens, indices, pad_id, device)
        y = labels_tensor[indices].to(device)
        rate = learning_rate(global_step, total, warmup, hp['learning_rate'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=mask).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp['max_grad_norm'])
        scaler.step(optimizer)
        scaler.update()
        global_step += 1
        value = float(loss.detach()) * len(indices)
        loss_sum += value
        window_sum += value
        window_rows += len(indices)
        seen += len(indices)
        if (batch + 1) % LOG_EVERY == 0 or batch + 1 == per_epoch:
            elapsed = time.time() - started
            remaining = elapsed / (batch + 1) * (per_epoch - batch - 1)
            print(f'  epoch {epoch} step {batch + 1}/{per_epoch}: loss {window_sum / window_rows:.4f}, lr {rate:.2e}, '
                  f'{seen / elapsed:.1f} emails/s, about {remaining / 60:.0f} min left', flush=True)
            window_sum, window_rows = 0.0, 0
    return {'train_loss': loss_sum / max(1, seen), 'steps': per_epoch, 'global_step': global_step,
            'train_seconds': round(time.time() - started, 1)}


def predict_margins(model, tokens, hp, device, pad_id):
    """logit_1 - logit_0 của mọi dòng (float64), theo lô sắp theo độ dài để ít padding; trả về đúng thứ tự dòng."""
    import torch
    lengths = np.diff(tokens['offsets'])
    order = np.argsort(-lengths, kind='stable')
    margins = np.empty(len(lengths), dtype=np.float64)
    use_amp = bool(hp['fp16_autocast']) and device.type == 'cuda'
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), hp['eval_batch_size']):
            indices = order[start:start + hp['eval_batch_size']]
            input_ids, mask = make_batch(tokens, indices, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=mask).logits
            logits = logits.float().cpu().numpy().astype(np.float64)
            margins[indices] = logits[:, 1] - logits[:, 0]
    if not np.isfinite(margins).all():
        raise RuntimeError('non-finite logits')
    return margins


def probabilities(margins):
    from scipy.special import expit
    return expit(np.asarray(margins, dtype=np.float64))


def score_paths(output, name):
    folder = Path(output) / 'scores'
    return folder / f'{name}.npz', folder / f'{name}.json'


def save_scores(output, name, margins, info):
    path, sidecar = score_paths(output, name)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    np.savez(tmp, margin=np.asarray(margins, dtype=np.float64))
    os.replace(tmp, path)
    record = {**info, 'sha256': file_sha256(path), 'finished': time.ctime()}
    save_json(sidecar, record)  # dấu hiệu điểm đã chấm xong
    return record


def load_scores(output, name, rows, checkpoint_sha256):
    """(sidecar, margin) của điểm đã chấm bằng đúng checkpoint, hoặc (None, None); bị sửa thì từ chối."""
    path, sidecar = score_paths(output, name)
    if not sidecar.exists():
        return None, None
    record = load_json(sidecar)
    if not path.exists() or file_sha256(path) != record.get('sha256'):
        raise Refused(f'{path} changed after it was scored; use a new --output folder')
    if record.get('checkpoint_sha256') != checkpoint_sha256:
        raise Refused(f'{path} was scored with a different checkpoint; use a new --output folder')
    with np.load(path, allow_pickle=False) as archive:
        margins = archive['margin']
    if len(margins) != rows:
        raise Refused(f'{path} has {len(margins)} scores, expected {rows}')
    return record, margins


def validation_metrics(y, margins, min_precision):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from evaluate import select_threshold
    scores = probabilities(margins)
    signs = np.where(np.asarray(y) == 1, 1.0, -1.0)
    decision = select_threshold(y, scores, min_precision)
    return {'validation_average_precision': float(average_precision_score(y, scores)),
            'validation_roc_auc': float(roc_auc_score(y, scores)),
            'validation_loss': float(np.mean(np.logaddexp(0.0, -signs * margins))),
            **{f'validation_{k}': v for k, v in decision.items()}}


def select_epoch(epoch_rows):
    """AP validation cao nhất; hoà thì epoch sớm hơn. Không bao giờ nhìn test."""
    return max(epoch_rows, key=lambda r: (r['validation_average_precision'], -r['epoch']))['epoch']


def training_stage(output, weights, tokens, labels, hp, device, pad_id, min_precision):
    """Train từng epoch còn thiếu, lưu checkpoint safetensors và điểm validation của từng epoch. Trả về các dòng
    epochs.csv."""
    import torch
    n_train = len(labels['train'])
    rows = []
    model = optimizer = scaler = None
    model_epoch = None  # epoch mà trọng số của model trong bộ nhớ thuộc về
    torch_device = torch.device(device['type'])
    for epoch in range(1, hp['epochs'] + 1):
        record = finished_epoch(output, epoch)
        if record is None:
            if model is None:
                model = build_model(weights, torch_device, hp['seed'])
                optimizer = build_optimizer(model, hp)
                scaler = torch.amp.GradScaler(device['type'],
                                              enabled=bool(hp['fp16_autocast']) and device['type'] == 'cuda')
                global_step = 0
                if epoch > 1:
                    previous = finished_epoch(output, epoch - 1)
                    load_checkpoint(model, output, epoch - 1)
                    global_step = load_resume_state(output, epoch - 1, previous['sha256'], optimizer, scaler,
                                                    torch_device)
                    print(f'Resuming after epoch {epoch - 1} (step {global_step})', flush=True)
            print(f'Epoch {epoch}/{hp["epochs"]}: training on {n_train} emails', flush=True)
            info = train_epoch(model, optimizer, scaler, tokens['train'], labels['train'], epoch, global_step, hp,
                               torch_device, pad_id)
            global_step = info['global_step']
            path, sidecar = checkpoint_paths(output, epoch)
            path.parent.mkdir(exist_ok=True)
            _save_safetensors(path, model=model)
            record = {'epoch': epoch, **info, 'sha256': file_sha256(path), 'finished': time.ctime()}
            if epoch < hp['epochs']:
                save_resume_state(output, epoch, global_step, optimizer, scaler, record['sha256'])
            save_json(sidecar, record)  # dấu hiệu epoch đã train xong
            model_epoch = epoch
        score_record, margins = load_scores(output, f'validation_epoch_{epoch}', len(labels['validation']),
                                            record['sha256'])
        if score_record is None:
            if model_epoch == epoch:
                scoring = model
            else:
                scoring = build_model(weights, torch_device, hp['seed'])
                load_checkpoint(scoring, output, epoch)
            started = time.time()
            if device['type'] == 'cuda':
                torch.cuda.empty_cache()
            margins = predict_margins(scoring, tokens['validation'], hp, torch_device, pad_id)
            metrics = validation_metrics(labels['validation'], margins, min_precision)
            score_record = save_scores(output, f'validation_epoch_{epoch}', margins,
                                       {'split': 'validation', 'epoch': epoch, 'checkpoint_sha256': record['sha256'],
                                        'metrics': metrics, 'seconds': round(time.time() - started, 1)})
            del scoring
            print(f'Epoch {epoch}: validation AP {metrics["validation_average_precision"]:.5f}, ROC-AUC '
                  f'{metrics["validation_roc_auc"]:.5f}', flush=True)
        else:
            print(f'Epoch {epoch}: already trained and scored on validation', flush=True)
        rows.append({'epoch': epoch, 'train_loss': record['train_loss'], 'steps': record['steps'],
                     'train_seconds': record['train_seconds'], **score_record['metrics'],
                     'validation_seconds': score_record['seconds'], 'checkpoint_sha256': record['sha256']})
    del model, optimizer, scaler
    if device['type'] == 'cuda':
        torch.cuda.empty_cache()
    for path in resume_paths(output):  # mọi epoch đã xong: trạng thái optimizer không còn cần
        path.unlink(missing_ok=True)
    return rows


def test_stage(output, weights, tokens, rows, epoch, hp, device, pad_id, checkpoint_sha256):
    """Chấm test đúng một lần bằng checkpoint đã chọn trên validation (sidecar khớp thì đọc lại)."""
    import torch
    record, margins = load_scores(output, 'test', rows, checkpoint_sha256)
    if record is not None:
        if record.get('epoch') != epoch:
            raise Refused('scores/test.npz was scored with another epoch; use a new --output folder')
        print('Test: already scored with the selected checkpoint', flush=True)
        return record, margins
    torch_device = torch.device(device['type'])
    model = build_model(weights, torch_device, hp['seed'])
    load_checkpoint(model, output, epoch)
    started = time.time()
    margins = predict_margins(model, tokens['test'], hp, torch_device, pad_id)
    del model
    record = save_scores(output, 'test', margins, {'split': 'test', 'epoch': epoch,
                                                   'checkpoint_sha256': checkpoint_sha256,
                                                   'seconds': round(time.time() - started, 1)})
    print(f'Test: scored {rows} emails once with the epoch-{epoch} checkpoint', flush=True)
    return record, margins


def export_selected(output, weights, epoch, checkpoint_sha256):
    """selected_model/: model.safetensors (checkpoint đã chọn) + config.json của model 2 lớp."""
    from transformers import AutoConfig
    folder = Path(output) / 'selected_model'
    folder.mkdir(exist_ok=True)
    source, _ = checkpoint_paths(output, epoch)
    target = folder / 'model.safetensors'
    if not target.exists() or file_sha256(target) != checkpoint_sha256:
        tmp = folder / 'model.part.safetensors'
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    if file_sha256(target) != checkpoint_sha256:
        raise Refused(f'{source} changed while it was copied')
    config = AutoConfig.from_pretrained(str(weights), num_labels=2, local_files_only=True)
    config.architectures = [ESTIMATOR]
    config.to_json_file(str(folder / 'config.json'))
    return {'epoch': epoch, 'model.safetensors': checkpoint_sha256,
            'config.json': file_sha256(folder / 'config.json')}


# ---------------------------------------------------------------------------------------------------------------
# Báo cáo, so sánh, kiểm cặp
# ---------------------------------------------------------------------------------------------------------------

def score_frame(meta, margins):
    frame = meta[['RecordId', 'Source', 'Class']].copy().reset_index(drop=True)
    frame[MODEL_LABEL] = probabilities(margins)
    frame[f'{MODEL_LABEL}_margin'] = margins
    return frame


def report_tables(metas, labels, val_margins, test_margins, decision, epoch, epoch_row):
    """validation_results.csv, evaluation_results.csv, evaluation_by_source.csv theo layout của 1b."""
    from evaluate import classification_metrics
    val_scores, test_scores = probabilities(val_margins), probabilities(test_margins)
    threshold = decision['threshold']
    validation = pd.DataFrame([{'Model': MODEL_LABEL, 'Estimator': ESTIMATOR, 'Score': 'positive_class_probability',
                                **decision, 'average_precision': epoch_row['validation_average_precision'],
                                **iap.predict_metrics(labels['validation'], (val_margins > 0).astype(int)),
                                'Epoch': epoch}])
    evaluation = pd.DataFrame([{'Model': MODEL_LABEL, 'Estimator': ESTIMATOR,
                                **classification_metrics(labels['test'], test_scores, threshold),
                                'Threshold': threshold,
                                'Precision-target-met-on-validation': decision['precision_target_met'],
                                **iap.predict_metrics(labels['test'], (test_margins > 0).astype(int)),
                                'Epoch': epoch}])
    rows = []
    test_meta = metas['test'].reset_index(drop=True)
    for source, indices in test_meta.groupby('Source', dropna=False).groups.items():
        idx = np.asarray(list(indices), dtype=int)
        rows.append({'Model': MODEL_LABEL, 'Source': source, 'Count': int(len(idx)),
                     **classification_metrics(labels['test'][idx], test_scores[idx], threshold)})
    return validation, evaluation, pd.DataFrame(rows), val_scores, test_scores


def iap_partner(iap_run, manifest, test_meta):
    """MLP của IAP chấm lại trên data_X_test ở ngưỡng run_manifest. Trả về (partner | None, lý do từ chối)."""
    from evaluate import classification_metrics, positive_scores
    iap_run = Path(iap_run)
    meta = pd.read_csv(iap_run / 'test_metadata.csv', usecols=['RecordId', 'Class'], dtype={'RecordId': str})
    y = np.load(iap_run / 'data_y_test.npy', allow_pickle=False)
    expected = test_meta.reset_index(drop=True)
    if len(meta) != len(expected) or not meta.RecordId.equals(expected.RecordId):
        return None, 'IAP test_metadata.csv RecordIds differ from the export test split (order included)'
    if not np.array_equal(meta.Class.to_numpy(), expected.Class.to_numpy()) or \
            not np.array_equal(y, expected.Class.to_numpy()):
        return None, 'IAP test labels (test_metadata.csv Class or data_y_test.npy) differ from the export test labels'
    if IAP_MODEL not in manifest['models']:
        return None, f'IAP run has no {IAP_MODEL} model'
    X = np.load(iap_run / 'data_X_test.npy', allow_pickle=False)
    if len(X) != len(meta):
        return None, 'IAP data_X_test.npy is not aligned with its test_metadata.csv'
    threshold = et.read_iap_thresholds(manifest)[IAP_MODEL]
    model = et.load_iap_model(iap_run, manifest['models'][IAP_MODEL])  # hash đã khớp run_manifest
    scores = positive_scores(model, X)
    del model, X
    metrics = classification_metrics(y, scores, threshold)
    stored = pd.read_csv(iap_run / 'evaluation_results.csv')
    stored = stored[stored.Model == IAP_MODEL]
    confusion = {k: int(metrics[k]) for k in ('TN', 'FP', 'FN', 'TP')}
    if len(stored) != 1 or {k: int(stored[k].iat[0]) for k in confusion} != confusion:
        return None, (f'IAP {IAP_MODEL} rescored on data_X_test gives TN/FP/FN/TP {confusion}, which differs from its '
                      'evaluation_results.csv')
    return {'scores': scores, 'threshold': threshold, 'confusion': confusion}, None


def compare_to_iap(test_meta, test_scores, threshold, partner):
    """Layout comparison_to_iap.csv của 1b: tổng (Source = ALL) rồi theo nguồn, DistilBERT cạnh MLP IAP."""
    from evaluate import classification_metrics
    test_meta = test_meta.reset_index(drop=True)
    y = test_meta.Class.to_numpy()
    scopes = [('ALL', np.arange(len(y)))]
    scopes += [(s, np.asarray(list(i), dtype=int)) for s, i in test_meta.groupby('Source', dropna=False).groups.items()]
    rows = []
    for source, idx in sorted(scopes, key=lambda item: (item[0] != 'ALL', str(item[0]))):
        mine = classification_metrics(y[idx], test_scores[idx], threshold)
        theirs = classification_metrics(y[idx], partner['scores'][idx], partner['threshold'])
        row = {'Source': source, 'Count': int(len(idx)), 'IAP_Count': int(len(idx)), 'Model': MODEL_LABEL,
               'Threshold': float(threshold)}
        row.update({m: iap._metric(mine[m]) for m in iap.COMPARED})
        row.update({'IAP_Model': IAP_MODEL, 'IAP_Threshold': float(partner['threshold'])})
        row.update({f'IAP_{m}': iap._metric(theirs[m]) for m in iap.COMPARED})
        for m in iap.COMPARED:
            a, b = row[m], row[f'IAP_{m}']
            row[f'Delta_{m}'] = None if a is None or b is None else a - b
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(y, groups, arms, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """DistilBERT − đối tác cho ROC-AUC, AP, recall, FPR (mỗi arm ở ngưỡng validation của nó), khoảng 95% từ bootstrap
    cặp theo cụm _group (cùng các lần bốc cho mọi arm, block_ablation.cluster_weights/WeightedArm) và McNemar chính
    xác (block_ablation.mcnemar_exact). arms: {tên: (điểm, ngưỡng)}, tên MODEL_LABEL là arm chính."""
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
    scores, threshold = arms[MODEL_LABEL]
    full = classification_metrics(y, scores, threshold)
    correct = (np.asarray(scores) >= threshold) == (y == 1)
    rows = []
    for partner in (name for name in arms if name != MODEL_LABEL):
        partner_scores, partner_threshold = arms[partner]
        full_p = classification_metrics(y, partner_scores, partner_threshold)
        correct_p = (np.asarray(partner_scores) >= partner_threshold) == (y == 1)
        model_only = int(np.sum(correct & ~correct_p))
        partner_only = int(np.sum(~correct & correct_p))
        p_value = ba.mcnemar_exact(model_only, partner_only)
        for metric in ba.PAIRED_METRICS:
            deltas = draws[MODEL_LABEL][metric] - draws[partner][metric]
            low, high = np.nanpercentile(deltas, [2.5, 97.5])
            rows.append({'Comparison': f'{MODEL_LABEL} - {partner}', 'Model': MODEL_LABEL, 'Partner': partner,
                         'Metric': metric, 'Model-value': full[metric], 'Partner-value': full_p[metric],
                         'Delta': full[metric] - full_p[metric], 'CI-low': float(low), 'CI-high': float(high),
                         'Model-threshold': float(threshold), 'Partner-threshold': float(partner_threshold),
                         'Bootstrap-resamples': resamples, 'Bootstrap-seed': seed, 'Clusters': clusters,
                         'Disagreements': model_only + partner_only, 'Model-only-correct': model_only,
                         'Partner-only-correct': partner_only, 'McNemar-p': p_value})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def check_inputs(export, tfidf_run, iap_run, weights, pins):
    """Mọi phép kiểm đầu vào trước khi ghi bất kỳ file nào (exit 2 nếu sai)."""
    export_hashes = iap.check_export(export)
    metas = iap.load_metadata(export)
    groups = load_test_groups(export, metas['test'])
    tfidf = et.check_tfidf_static(tfidf_run, export_hashes)
    ephishgen = load_ephishgen_partner(tfidf_run, metas['test'], tfidf['thresholds'])
    iap_manifest = et.check_iap_static(iap_run)
    if IAP_MODEL not in iap_manifest['models']:
        raise Refused(f'{iap_run} has no {IAP_MODEL} model in its run manifest')
    weight_hashes = dl.verify_folder(weights, pins)
    return export_hashes, metas, groups, tfidf, ephishgen, iap_manifest, weight_hashes


def run(output, export=DEFAULT_EXPORT, tfidf_run=DEFAULT_TFIDF_RUN, iap_run=DEFAULT_IAP_RUN, weights=DEFAULT_WEIGHTS,
        allow_cpu=False, hparams=None, pins=None):
    """Chạy toàn bộ (hoặc tiếp tục). Trả về mã thoát: 0 xong, 2 từ chối. hparams/pins chỉ để test ghi đè."""
    import train as train_module
    started = time.time()
    hp = json.loads(json.dumps({**HYPERPARAMETERS, **(hparams or {})}))
    pins = dl.FILES if pins is None else pins
    output = Path(output)
    lock = None
    try:
        device = pick_device(allow_cpu)
        export_hashes, metas, groups, tfidf, ephishgen, iap_manifest, _ = check_inputs(export, tfidf_run, iap_run,
                                                                                       weights, pins)
        precision = train_module.MIN_VALIDATION_PRECISION
        config = config_record(export, export_hashes, tfidf_run, tfidf, iap_run, iap_manifest, weights, pins, hp,
                               device, precision)
        state = claim(output, config, (export, tfidf_run, iap_run, weights))
        lock = acquire_lock(output)
        print(f'{"New run" if state == "new" else "Resuming"} in {output} on {device["type"]} ({device["name"]})',
              flush=True)
        update_state(output, status='running', environment={**git_state(), 'cpu_count': os.cpu_count()},
                     deviations=DEVIATIONS, test_used_for_selection=False)
        labels = {split: metas[split].Class.to_numpy(dtype=np.int64) for split in SPLITS}
        tokenizer = load_tokenizer(weights)
        pad_id = tokenizer.pad_token_id
        print('Stage 1: tokenize the 1b subject + body fields', flush=True)
        token_records, tokens = tokenize_stage(output, tfidf_run, metas, tokenizer, hp, tfidf['fields_sha256'])
        update_state(output, tokens=token_records)
        print('Stage 2: fine-tune, one checkpoint and validation scores per epoch', flush=True)
        epoch_rows = training_stage(output, weights, tokens, labels, hp, device, pad_id, precision)
        epoch = select_epoch(epoch_rows)
        epoch_row = next(r for r in epoch_rows if r['epoch'] == epoch)
        _, val_margins = load_scores(output, f'validation_epoch_{epoch}', len(labels['validation']),
                                     epoch_row['checkpoint_sha256'])
        from evaluate import select_threshold
        decision = select_threshold(labels['validation'], probabilities(val_margins), precision)
        print(f'Selected on validation: epoch {epoch} (AP {epoch_row["validation_average_precision"]:.5f}), '
              f'threshold {decision["threshold"]:.6g}', flush=True)
        update_state(output, epochs=epoch_rows, selected_epoch=epoch, threshold=decision)
        print('Stage 3: score test once with the selected checkpoint', flush=True)
        test_record, test_margins = test_stage(output, weights, tokens, len(labels['test']), epoch, hp, device,
                                               pad_id, epoch_row['checkpoint_sha256'])
        del tokens
        selected = export_selected(output, weights, epoch, epoch_row['checkpoint_sha256'])
        validation, evaluation, by_source, val_scores, test_scores = report_tables(
            metas, labels, val_margins, test_margins, decision, epoch, epoch_row)
        save_csv(output / 'epochs.csv', pd.DataFrame(epoch_rows))
        save_csv(output / 'validation_results.csv', validation)
        save_csv(output / 'evaluation_results.csv', evaluation)
        save_csv(output / 'evaluation_by_source.csv', by_source)
        save_csv_gz(output / 'validation_scores.csv.gz', score_frame(metas['validation'], val_margins))
        save_csv_gz(output / 'test_scores.csv.gz', score_frame(metas['test'], test_margins))
        written = ['epochs.csv', 'validation_results.csv', 'evaluation_results.csv', 'evaluation_by_source.csv',
                   'validation_scores.csv.gz', 'test_scores.csv.gz']
        print(evaluation[['Model', 'Precision', 'Recall', 'F1-score', 'FPR', 'ROC-AUC', 'Threshold']].to_string(
            index=False), flush=True)
        print('Stage 4: comparison with IAP MLP and E-PhishGen MLP on the same test rows', flush=True)
        partner, reason = iap_partner(iap_run, iap_manifest, metas['test'])
        common = {'selected_model': selected, 'test_scores': test_record, 'test_rows': int(len(labels['test'])),
                  'finished': time.ctime(), 'seconds_this_invocation': round(time.time() - started, 1)}
        if partner is None:
            for name in ('comparison_to_iap.csv', 'paired_tests.csv'):
                (output / name).unlink(missing_ok=True)
            update_state(output, status='comparison_refused', comparison={'written': False, 'reason': reason},
                         outputs_sha256={n: file_sha256(output / n) for n in written}, **common)
            print(f'Refused: IAP comparison not written: {reason} (DistilBERT scores kept)', file=sys.stderr)
            return 2
        comparison = compare_to_iap(metas['test'], test_scores, decision['threshold'], partner)
        tests = paired_tests(labels['test'], groups, {MODEL_LABEL: (test_scores, decision['threshold']),
                                                      'IAP MLP': (partner['scores'], partner['threshold']),
                                                      'E-PhishGen MLP': (ephishgen['scores'],
                                                                         ephishgen['threshold'])})
        save_csv(output / 'comparison_to_iap.csv', comparison)
        save_csv(output / 'paired_tests.csv', tests)
        written += ['comparison_to_iap.csv', 'paired_tests.csv']
        code_now = code_hashes()
        update_state(output, status='complete',
                     comparison={'written': True, 'iap_model': IAP_MODEL, 'iap_threshold': partner['threshold'],
                                 'iap_confusion': partner['confusion'], 'ephishgen_model': EPHISHGEN_MODEL,
                                 'ephishgen_threshold': ephishgen['threshold']},
                     outputs_sha256={n: file_sha256(output / n) for n in written},
                     code_changed_during_run=sorted(f for f, h in code_now.items() if h != config['code_sha256'][f]),
                     **common)
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(tests[['Partner', 'Metric', 'Model-value', 'Partner-value', 'Delta', 'CI-low', 'CI-high',
                         'McNemar-p']].to_string(index=False), flush=True)
        print(f'Done: {output}', flush=True)
        return 0
    except REFUSALS as exc:
        if lock is not None:  # thư mục đã là của script này (cấu hình khớp): ghi lý do từ chối
            update_state(output, status='refused', refusal=str(exc))
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        return 2
    except BaseException as exc:
        if lock is not None:
            try:
                update_state(output, status='failed', error=repr(exc), traceback=traceback.format_exc())
            except Exception:
                pass
        raise
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Fine-tune DistilBERT trên split v6 của IAP và so sánh với MLP của '
                                                 'IAP và E-PhishGen (pha 4a, xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_distilbert')
    parser.add_argument('--export', type=Path, default=DEFAULT_EXPORT, help='Thư mục train.py --features-only (v6)')
    parser.add_argument('--tfidf-run', type=Path, default=DEFAULT_TFIDF_RUN, help='Run E-PhishGen 1b (fields, MLP)')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP cùng split (MLP để so sánh)')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Thư mục của download_distilbert.py')
    parser.add_argument('--allow-cpu', action='store_true', help='Cho phép chạy CPU khi không có CUDA (chỉ cho test)')
    args = parser.parse_args(argv)
    # Như các bước khác của benchmark: chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()  # cảnh báo "newly initialized classifier" là dự kiến
    return run(args.output, args.export, args.tfidf_run, args.iap_run, args.weights, allow_cpu=args.allow_cpu)


if __name__ == '__main__':
    sys.exit(main())
