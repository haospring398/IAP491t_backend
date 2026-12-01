"""Chấm DistilBERT đã đóng băng của pha 4a trên hai tập ngoài E-PhishLLM (3a) và PhishFuzzer (3b).

Spec: _bmad-output/implementation-artifacts/spec-distilbert-external-test.md. Model là selected_model/ của
runs/2026-12-01_distilbert ở ngưỡng validation trong run_config.json của run đó; dữ liệu ngoài không bao giờ dùng để
chọn ngưỡng, epoch hay model. Đầu vào là đúng các .eml trong emails.zip của run 3a/3b (chỉ các dòng giữ lại), đọc
subject + "\\n\\n" + body bằng ephishgen_iap.extract_fields như E-PhishGen đã đọc. DistilBERT không thấy header, nên
mỗi biến thể placeholder (3a) hoặc URL (3b) được chấm một lần rồi chép sang các biến thể header; field phải giống hệt
giữa các biến thể header, khác thì từ chối. Số liệu đặt cạnh MLP của IAP và MLP E-PhishGen chép từ results.csv và
scores.csv.gz của chính run 3a/3b.

    .venv/Scripts/python.exe distilbert_external.py --output runs/<YYYY-MM-DD>_distilbert_external \\
        [--distilbert-run runs/2026-12-01_distilbert] [--ephishllm-run runs/2026-11-25_external_test/ephishllm] \\
        [--phishfuzzer-run runs/2026-12-01_external_test/phishfuzzer] [--weights external/distilbert] [--workers 4]

Trước khi chấm dữ liệu ngoài, test v6 được chấm lại từ tokens/test.npz (đã kiểm hash) của run 4a bằng cùng
predict_margins: phải 0 nhãn đổi ở ngưỡng so với scores/test.npz, ghi lại |Δmargin| lớn nhất. Cần CUDA (--allow-cpu
chỉ cho test). Chạy tiếp theo thư mục con của từng tập qua sidecar có hash; run_config.json khác cấu hình, sidecar bị
sửa hoặc file lock còn sót thì exit 2. Chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình) với .venv ở gốc.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import distilbert_baseline as db
import download_distilbert as dl
import ephishgen_iap as iap
import external_test as et
import phishfuzzer_test as pf

BASE_DIR = Path(__file__).resolve().parent
KIND = 'distilbert_external'
VERSION = 1  # Tăng khi đổi cách đọc văn bản/chấm/so sánh: thư mục cũ không còn cùng cấu hình.
CONFIG = 'run_config.json'
MODEL_LABEL = db.MODEL_LABEL
DEFAULT_DISTILBERT_RUN = Path('runs/2026-12-01_distilbert')
DEFAULT_EPHISHLLM_RUN = Path('runs/2026-11-25_external_test/ephishllm')
DEFAULT_PHISHFUZZER_RUN = Path('runs/2026-12-01_external_test/phishfuzzer')
DEFAULT_WEIGHTS = db.DEFAULT_WEIGHTS
# Script này và mọi module của dự án mà nó import (trực tiếp hoặc gián tiếp).
CODE_FILES = ('distilbert_external.py', 'distilbert_baseline.py', 'download_distilbert.py', 'external_test.py',
              'phishfuzzer_test.py', 'download_ephishllm.py', 'download_phishfuzzer.py', 'ephishgen_iap.py',
              'ephishgen_baseline.py', 'replicate_ephishgen.py', 'block_ablation.py', 'dataset_ablation.py',
              'evaluate.py', 'train.py', 'preprocess.py', 'pipeline_cache.py', 'load_data.py')
INFERENCE_KEYS = ('max_length', 'char_window', 'eval_batch_size', 'fp16_autocast')
PARTNER_MODEL = 'MLP'
# (nhãn trong paired_tests.csv như 4a, Detector trong results.csv của 3a/3b, tiền tố cột trong comparison.csv)
PARTNERS = (('IAP MLP', 'IAP', 'IAP_MLP'), ('E-PhishGen MLP', 'EPhishGen', 'EPhishGen_MLP'))
PAIRED_METRICS = ('ROC-AUC', 'Recall', 'FPR')
DELTA_METRICS = ('FPR', 'recall', 'ROC-AUC')
COUNT_COLUMNS = ('n', 'n_legitimate', 'n_phishing', 'n_valid', 'n_spam', 'n_seed_pairs')
CHECKED_OUTPUTS = ('emails.zip', 'rows.csv', 'scores.csv.gz', 'results.csv')
DATASET_FILES = ('scores.csv.gz', 'results.csv', 'results_primary.csv', 'comparison.csv', 'paired_tests.csv')
DATASET_RECORD = 'dataset.json'
REPRODUCTION = 'reproduction_test.npz'
REPRODUCTION_RECORD = 'reproduction_test.json'
MISMATCH_FILE = 'reproduction_mismatch.csv'
BOOTSTRAP = {'resamples': ba.BOOTSTRAP_RESAMPLES, 'seed': ba.BOOTSTRAP_SEED, 'metrics': list(PAIRED_METRICS),
             'comparisons': [f'{MODEL_LABEL} - {label}' for label, _, _ in PARTNERS],
             'ephishllm': {'variant': list(et.PRIMARY_VARIANT), 'slices': ['all', 'en', 'non_en'], 'unit': 'row'},
             'phishfuzzer': {'variant': list(pf.PRIMARY_VARIANT), 'slices': ['manual_seed', 'rephrased'],
                             'language': 'all', 'unit': 'Original_ID cluster (a seed is its own cluster)',
                             'rows': 'Phishing and Valid only (spam excluded)'},
             'mcnemar': 'exact two-sided binomial on labels at each arm\'s own threshold'}
DEVIATIONS = [
    'Frozen model: runs/2026-12-01_distilbert selected_model/ (epoch selected on validation AP) at its validation '
    'threshold from run_config.json. External data never selects a threshold, an epoch or a model; rows, slices and '
    'variants are exactly those of the 3a/3b runs.',
    'Input text: subject + "\\n\\n" + body re-read from each kept .eml of the 3a/3b emails.zip with '
    'ephishgen_iap.extract_fields (text/plain plus stripped text/html), exactly the fields E-PhishGen read; head '
    'truncation to 512 WordPiece tokens. DistilBERT never sees From/To/Date, so each placeholder (3a) or URL (3b) '
    'variant is scored once and copied to both header variants; the fields are verified identical across header '
    'variants. URLs appended by the 3b urls variant reach the model as body text.',
    'Fields are extracted with the root .venv (Python 3.11.2, no strict email.utils.getaddresses) while 3a/3b ran '
    'with .venv311; extract_fields reads only Subject and the body, and the cross-header identity check (3b sender '
    'variants carry real From addresses) would expose any address-parsing influence. One SHA-256 over every '
    'extracted subject/body of all kept rows and axis variants of both datasets is identical under .venv (3.11.2) '
    'and .venv311 (3.11.16): 96218862...2cf8.',
    'Partner rows (IAP MLP, E-PhishGen MLP) are copied from the 3a/3b results.csv and their scores from scores.csv.gz, '
    'not recomputed; the caveats of those runs (IAP hash-seed dependence, header-less emails, E-PhishGen refit) apply.',
    'GPU inference with fp16 autocast is not bit-deterministic. A reproduction gate rescored the v6 test split from '
    'the 4a run\'s tokens and required 0 label flips at the threshold; max |delta margin| is recorded.',
    'Paired tests only on the primary variants (3a strip+bare, 3b urls+sender). 3a resamples rows; 3b resamples seed '
    'clusters (Original_ID) on Phishing and Valid rows only. McNemar treats rows as independent, which is optimistic '
    'for the rephrased slice (6 variants per seed). No multiple-comparison correction.',
    'Do not put these numbers in a table with numbers copied from a paper.',
]

Refused = db.Refused
REFUSALS = db.REFUSALS
file_sha256 = db.file_sha256
load_json = db.load_json
save_json = db.save_json
save_csv = db.save_csv


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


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
# Hai tập ngoài: cùng giao diện, layout của chính run 3a/3b
# ---------------------------------------------------------------------------------------------------------------

class EphishllmData:
    """Pha 3a: biến thể placeholder × header, lát ngôn ngữ (et.SLICES), mỗi email là một cụm khi bootstrap."""
    name = 'ephishllm'
    axis = 'placeholder'
    axis_values = et.PLACEHOLDERS
    headers = et.HEADERS
    variants = et.VARIANTS
    primary = et.PRIMARY_VARIANT
    row_column = 'row'
    label_column = 'type'
    result_keys = ['placeholder', 'header', 'Slice']
    primary_columns = et.PRIMARY_COLUMNS
    unit = 'row'

    @staticmethod
    def read_kept(run):
        frame = pd.read_csv(Path(run) / 'rows.csv', dtype={'Language': str, 'Slice': str}, keep_default_na=False)
        kept = frame[frame.kept.astype(str) == 'True'].reset_index(drop=True)
        return kept, [int(r) for r in kept.row]

    @staticmethod
    def read_emails(path, rows):
        return et.read_emails(path, rows)

    @staticmethod
    def external_fields(emails, rows, workers):
        return et.external_fields(emails, rows, workers)

    @staticmethod
    def score_frame(kept, margins):
        """Như et.score_table: mỗi dòng giữ lại × biến thể, cùng thứ tự với scores.csv.gz của 3a."""
        parts = []
        for placeholder, header in et.VARIANTS:
            part = pd.DataFrame({'row': kept.row.to_numpy(dtype=np.int64), 'type': kept.type.to_numpy(dtype=int),
                                 'Language': kept.Language, 'Slice': kept.Slice, 'placeholder': placeholder,
                                 'header': header})
            part[MODEL_LABEL] = db.probabilities(margins[placeholder])
            part[f'{MODEL_LABEL}_margin'] = np.asarray(margins[placeholder], dtype=np.float64)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    @staticmethod
    def results(scores, threshold):
        """Như et.results_table cho một cột: placeholder × header × Slice qua et.rate_metrics."""
        out = []
        for placeholder, header in et.VARIANTS:
            part = scores[(scores.placeholder == placeholder) & (scores.header == header)]
            for name in et.SLICES:
                subset = part[et.slice_mask(part.Slice.to_numpy(), name)]
                out.append({'Detector': MODEL_LABEL, 'Model': MODEL_LABEL, 'placeholder': placeholder,
                            'header': header, 'Slice': name,
                            **et.rate_metrics(subset.type.to_numpy(), subset[MODEL_LABEL].to_numpy(), threshold),
                            'primary': bool((placeholder, header) == et.PRIMARY_VARIANT)})
        return pd.DataFrame(out)

    @staticmethod
    def paired_slices(part):
        """[(lát, mask, y, cụm)] trên các dòng của biến thể chính; mỗi email là cụm của chính nó."""
        out = []
        for name in BOOTSTRAP['ephishllm']['slices']:
            mask = et.slice_mask(part.Slice.to_numpy(), name)
            out.append((name, mask, part.type.to_numpy(dtype=int)[mask], part.row.to_numpy()[mask]))
        return out

    @staticmethod
    def primary_cell(name):
        return {'placeholder': et.PRIMARY_VARIANT[0], 'header': et.PRIMARY_VARIANT[1], 'Slice': name}


class PhishfuzzerData:
    """Pha 3b: biến thể URL × header, lát pf.SLICES × pf.LANGUAGES, cụm bootstrap là seed (Original_ID)."""
    name = 'phishfuzzer'
    axis = 'url'
    axis_values = pf.URL_AXIS
    headers = pf.HEADER_AXIS
    variants = pf.VARIANTS
    primary = pf.PRIMARY_VARIANT
    row_column = 'No.'
    label_column = 'Type'
    result_keys = ['url', 'header', 'Slice', 'Subslice', 'Language']
    primary_columns = pf.PRIMARY_COLUMNS
    unit = 'Original_ID cluster'

    @staticmethod
    def read_kept(run):
        frame = pf.read_rows(run)
        kept = frame[frame.kept].reset_index(drop=True)
        return kept, [int(r) for r in kept['No.']]

    @staticmethod
    def read_emails(path, rows):
        return pf.read_emails(path, rows)

    @staticmethod
    def external_fields(emails, rows, workers):
        return pf.external_fields(emails, rows, workers)

    @staticmethod
    def score_frame(kept, margins):
        """Như pf.score_table: mỗi dòng giữ lại × biến thể, cùng thứ tự với scores.csv.gz của 3b."""
        parts = []
        for u, h in pf.VARIANTS:
            part = kept[pf.ROW_COLUMNS].copy()
            part['url'], part['header'] = u, h
            part[MODEL_LABEL] = db.probabilities(margins[u])
            part[f'{MODEL_LABEL}_margin'] = np.asarray(margins[u], dtype=np.float64)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    @staticmethod
    def results(scores, threshold):
        """Như pf.results_table cho một cột; seed_agreement so với điểm seed của chính DistilBERT (Original_ID)."""
        out = []
        for u, h in pf.VARIANTS:
            part = scores[(scores.url == u) & (scores.header == h)]
            seed_score = part[part.kind == 'seed'].set_index('No.')[MODEL_LABEL]
            origin = part.Original_ID.map(seed_score).to_numpy(dtype=float)
            for slice_name, subslice in pf.SLICES:
                mask = pf.slice_mask(part, slice_name, subslice)
                for language in pf.LANGUAGES:
                    chosen = mask & ((part.Lang == 'en').to_numpy() if language == 'en' else True)
                    subset = part[chosen]
                    metrics = pf.slice_metrics(subset.Type.to_numpy(), subset[MODEL_LABEL].to_numpy(), threshold,
                                               origin[chosen] if slice_name == 'rephrased' else None)
                    out.append({'Detector': MODEL_LABEL, 'Model': MODEL_LABEL, 'url': u, 'header': h,
                                'Slice': slice_name, 'Subslice': subslice, 'Language': language, **metrics,
                                'primary': bool((u, h) == pf.PRIMARY_VARIANT)})
        return pd.DataFrame(out)

    @staticmethod
    def paired_slices(part):
        """[(lát, mask, y, cụm)]: chỉ dòng Phishing và Valid (spam ngoài phạm vi nhãn), cụm = Original_ID."""
        out = []
        labelled = part.Type.to_numpy() != 'Spam'
        for name in BOOTSTRAP['phishfuzzer']['slices']:
            mask = pf.slice_mask(part, name, 'all') & labelled
            out.append((name, mask, (part.Type.to_numpy()[mask] == 'Phishing').astype(int),
                        part.Original_ID.to_numpy()[mask]))
        return out

    @staticmethod
    def primary_cell(name):
        return {'url': pf.PRIMARY_VARIANT[0], 'header': pf.PRIMARY_VARIANT[1], 'Slice': name, 'Subslice': 'all',
                'Language': 'all'}


DATASETS = (EphishllmData, PhishfuzzerData)


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào (trước khi ghi bất kỳ file nào)
# ---------------------------------------------------------------------------------------------------------------

def installed_libraries():
    import tokenizers
    import torch
    import transformers
    return {'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__, 'torch': torch.__version__}


def check_distilbert_run(run, pins):
    """Run 4a hoàn tất, selected_model/ khớp hash đã ghi, token và điểm test khớp hash, cùng ghim trọng số."""
    run = Path(run)
    path = run / CONFIG
    if not path.exists():
        raise Refused(f'{path} is missing: not a DistilBERT baseline run')
    state = load_json(path)
    config = state.get('config') or {}
    if state.get('status') != 'complete' or config.get('kind') != db.KIND or \
            state.get('test_used_for_selection') is not False:
        raise Refused(f'{path} is not a complete DistilBERT baseline run selected without test data')
    selected = state.get('selected_model') or {}
    for name in ('model.safetensors', 'config.json'):
        file = run / 'selected_model' / name
        if selected.get(name) is None or not file.exists() or file_sha256(file) != selected[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    test_scores = state.get('test_scores') or {}
    if test_scores.get('checkpoint_sha256') != selected['model.safetensors'] or \
            test_scores.get('epoch') != state.get('selected_epoch') or selected.get('epoch') != state.get('selected_epoch'):
        raise Refused(f'{path}: test scores, selected epoch and selected_model do not belong together')
    tokens_record = (state.get('tokens') or {}).get('test') or {}
    checks = ((run / 'tokens' / 'test.npz', tokens_record.get('sha256')),
              (run / 'scores' / 'test.npz', test_scores.get('sha256')),
              (run / 'test_scores.csv.gz', (state.get('outputs_sha256') or {}).get('test_scores.csv.gz')))
    for file, expected in checks:
        if expected is None or not file.exists() or file_sha256(file) != expected:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    threshold = float((state.get('threshold') or {}).get('threshold', float('nan')))
    if not 0.0 <= threshold <= 1.0:
        raise Refused(f'{path} has no validation threshold in [0, 1]')
    hyperparameters = config.get('hyperparameters') or {}
    missing = [k for k in INFERENCE_KEYS if k not in hyperparameters]
    if missing:
        raise Refused(f'{path} lacks hyper-parameters {missing}')
    # Token của dữ liệu ngoài được tạo lại bằng thư viện đang cài: phải đúng phiên bản đã train 4a.
    recorded = config.get('libraries') or {}
    installed = installed_libraries()
    for name in ('transformers', 'tokenizers', 'torch'):
        if name == 'torch' and name not in recorded:
            continue
        if recorded.get(name) != installed[name]:
            raise Refused(f'{path}: {name} {recorded.get(name)!r} was recorded, {installed[name]!r} is installed; '
                          'external texts would not be tokenized/scored like the 4a run')
    weights = {k: v for k, v in (config.get('weights') or {}).items() if k != 'path'}
    if weights != json.loads(json.dumps(dl.pins_record(pins))):
        raise Refused(f'{path} was trained from other pretrained files than the pinned tokenizer/weights')
    rows = int(state.get('test_rows', -1))
    if tokens_record.get('rows') != rows:
        raise Refused(f'{path}: tokens/test.npz has {tokens_record.get("rows")} rows, test_rows is {rows}')
    return {'path': run.as_posix(), 'run_config_sha256': file_sha256(path), 'selected_epoch': state['selected_epoch'],
            'threshold': threshold, 'selected_model': selected, 'checkpoint_sha256': selected['model.safetensors'],
            'tokens_test_sha256': tokens_record['sha256'], 'test_scores_npz_sha256': test_scores['sha256'],
            'test_scores_csv_sha256': state['outputs_sha256']['test_scores.csv.gz'], 'test_rows': rows,
            'inference': {k: hyperparameters[k] for k in INFERENCE_KEYS}}


def check_external_run(run, dataset):
    """Run 3a/3b hoàn tất, đúng tập, MLP là model chính của cả hai detector, và emails.zip, rows.csv, scores.csv.gz,
    results.csv khớp outputs_sha256 của manifest (sai thì nêu tên file)."""
    run = Path(run)
    path = run / 'manifest.json'
    if not path.exists():
        raise Refused(f'{path} is missing: not a {dataset.name} external-test run')
    manifest = load_json(path)
    if manifest.get('status') != 'complete':
        raise Refused(f'{path} does not say status complete')
    if (manifest.get('config') or {}).get('dataset') != dataset.name:
        raise Refused(f'{path} belongs to dataset {(manifest.get("config") or {}).get("dataset")!r}, '
                      f'expected {dataset.name!r}')
    outputs = manifest.get('outputs_sha256') or {}
    for name in CHECKED_OUTPUTS:
        file = run / name
        if outputs.get(name) is None or not file.exists() or file_sha256(file) != outputs[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    primary = manifest.get('primary_models') or {}
    if any(primary.get(detector) != PARTNER_MODEL for _, detector, _ in PARTNERS):
        raise Refused(f'{path}: primary models {primary} are not MLP for both detectors')
    thresholds = {label: float(manifest['thresholds'][detector][PARTNER_MODEL]) for label, detector, _ in PARTNERS}
    return {'path': run.as_posix(), 'manifest_sha256': file_sha256(path),
            'outputs_sha256': {name: outputs[name] for name in CHECKED_OUTPUTS},
            'kept_rows': int((manifest.get('overlap') or {}).get('kept', -1)),
            'partner_thresholds': thresholds, 'primary_variant': list(dataset.primary)}


def check_inputs(distilbert_run, external_runs, weights, pins):
    distil = check_distilbert_run(distilbert_run, pins)
    datasets = {dataset.name: check_external_run(external_runs[dataset.name], dataset) for dataset in DATASETS}
    weight_hashes = dl.verify_folder(weights, pins)
    return distil, datasets, weight_hashes


def config_record(distil, datasets, weights, pins, device):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    record = {'kind': KIND, 'version': VERSION, 'model': MODEL_LABEL, 'distilbert_run': distil,
              'weights': {'path': Path(weights).as_posix(), **dl.pins_record(pins)},
              'datasets': datasets, 'paired_tests': BOOTSTRAP, 'partner_model': PARTNER_MODEL,
              'device': device, 'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
              'code_sha256': code_hashes(), 'libraries': db.library_versions()}
    return json.loads(json.dumps(record))  # tuple -> list: so sánh được với bản đọc từ JSON


def claim(output, config, inputs):
    """Chỉ ghi vào thư mục mới, hoặc thư mục của chính script này có cùng cấu hình. Trả về 'new' hoặc 'resume'."""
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
            raise Refused(f'{output} is not a DistilBERT external-test folder; use a new --output')
        if stored != config:
            raise Refused(f'{output} was started with a different configuration (differs at: '
                          f'{", ".join(ba._differences(stored, config))}); use a new --output folder')
        return 'resume'
    if output.exists() and any(output.iterdir()):
        raise Refused(f'{output} is not empty and is not a DistilBERT external-test folder; use a new --output')
    output.mkdir(parents=True, exist_ok=True)
    save_json(marker, {'config': config, 'status': 'running', 'created': time.ctime()})
    return 'new'


# ---------------------------------------------------------------------------------------------------------------
# Model đóng băng
# ---------------------------------------------------------------------------------------------------------------

class Scorer:
    """Tokenizer của thư mục trọng số đã ghim; model selected_model/ nạp khi cần lần đầu (safetensors, local)."""

    def __init__(self, distilbert_run, weights, hp, device):
        import torch
        self.folder = Path(distilbert_run) / 'selected_model'
        self.tokenizer = db.load_tokenizer(weights)
        self.pad_id = self.tokenizer.pad_token_id
        self.hp = hp
        self.device = torch.device(device['type'])
        self.model = None

    def load(self):
        if self.model is None:
            from transformers import AutoModelForSequenceClassification
            model, info = AutoModelForSequenceClassification.from_pretrained(
                str(self.folder), local_files_only=True, use_safetensors=True, output_loading_info=True)
            problems = {k: v for k, v in info.items() if k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')
                        and v}
            if problems or model.config.num_labels != 2:
                raise Refused(f'{self.folder} does not load as a complete 2-class model: {problems}')
            self.model = model.to(self.device)
        return self.model

    def margins(self, tokens):
        margins = db.predict_margins(self.load(), tokens, self.hp, self.device, self.pad_id)
        if self.device.type == 'cuda':
            import torch
            torch.cuda.empty_cache()
        return margins


def reproduction_gate(output, distilbert_run, distil, scorer):
    """Chấm lại test v6 từ tokens/test.npz của 4a: 0 nhãn đổi ở ngưỡng so với scores/test.npz, ghi |Δmargin| lớn nhất.
    Đạt thì lưu điểm (reproduction_test.npz + sidecar) để chạy tiếp; sai thì ghi dòng lệch và từ chối."""
    output, run = Path(output), Path(distilbert_run)
    path, sidecar = output / REPRODUCTION, output / REPRODUCTION_RECORD
    if sidecar.exists():
        record = load_json(sidecar)
        if not path.exists() or file_sha256(path) != record.get('sha256') or \
                record.get('checkpoint_sha256') != distil['checkpoint_sha256'] or not record.get('passed'):
            raise Refused(f'{path} or its sidecar changed after the reproduction check; use a new --output folder')
        print(f'Reproduction: already passed ({record["label_flips"]} flips, max |delta margin| '
              f'{record["max_abs_margin_diff"]:.3g})', flush=True)
        return record
    tokens = db.load_tokens(run / 'tokens' / 'test.npz')  # hash đã kiểm (check_distilbert_run)
    with np.load(run / 'scores' / 'test.npz', allow_pickle=False) as archive:
        stored = archive['margin'].astype(np.float64)
    if len(stored) != distil['test_rows'] or len(tokens['offsets']) - 1 != distil['test_rows']:
        raise Refused(f'{run}: tokens/test.npz and scores/test.npz do not hold {distil["test_rows"]} rows')
    started = time.time()
    margins = scorer.margins(tokens)
    threshold = distil['threshold']
    ours, theirs = db.probabilities(margins), db.probabilities(stored)
    flips = (ours >= threshold) != (theirs >= threshold)
    diff = np.abs(margins - stored)
    record = {'rows': int(len(margins)), 'threshold': threshold, 'label_flips': int(flips.sum()),
              'max_abs_margin_diff': float(diff.max()) if len(diff) else 0.0,
              'max_abs_score_diff': float(np.abs(ours - theirs).max()) if len(diff) else 0.0,
              'checkpoint_sha256': distil['checkpoint_sha256'], 'device': str(scorer.device),
              'seconds': round(time.time() - started, 1), 'passed': not bool(flips.any())}
    print(f'Reproduction on the v6 test split: {record["label_flips"]} label flips, max |delta margin| '
          f'{record["max_abs_margin_diff"]:.3g}, {record["seconds"]} s', flush=True)
    if flips.any():
        ids = pd.read_csv(run / 'test_scores.csv.gz', usecols=['RecordId'], dtype={'RecordId': str}).RecordId
        index = np.flatnonzero(flips)
        save_csv(output / MISMATCH_FILE, pd.DataFrame({
            'test_index': index, 'RecordId': ids.to_numpy()[index] if len(ids) == len(flips) else None,
            'stored_margin': stored[index], 'rescored_margin': margins[index], 'stored_score': theirs[index],
            'rescored_score': ours[index], 'stored_label': (theirs[index] >= threshold).astype(int),
            'rescored_label': (ours[index] >= threshold).astype(int)}))
        db.update_state(output, reproduction=record)
        raise Refused(f'reproduction failed: {record["label_flips"]} test label flip(s) at the threshold (listed in '
                      f'{output / MISMATCH_FILE}); no external score written')
    (output / MISMATCH_FILE).unlink(missing_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    np.savez(tmp, margin=margins)
    os.replace(tmp, path)
    record['sha256'] = file_sha256(path)
    record['finished'] = time.ctime()
    save_json(sidecar, record)  # dấu hiệu phép kiểm đã đạt
    return record


# ---------------------------------------------------------------------------------------------------------------
# Token và điểm của một tập
# ---------------------------------------------------------------------------------------------------------------

def load_token_record(sub, variant, key):
    """(sidecar, token) của biến thể đã tokenize, hoặc (None, None); bị sửa hoặc khác khoá thì từ chối."""
    path, sidecar = db.token_paths(sub, variant)
    if not sidecar.exists():
        return None, None
    record = load_json(sidecar)
    if {k: record.get(k) for k in key} != key or not path.exists() or file_sha256(path) != record.get('sha256'):
        raise Refused(f'{path} or its sidecar changed after tokenization; use a new --output folder')
    return record, db.load_tokens(path)


def tokenize_variant(sub, variant, subjects, texts, tokenizer, hp, key):
    """compose + thay surrogate lẻ + encode_texts như 4a; lưu tokens/<biến thể>.npz và sidecar có hash."""
    path, sidecar = db.token_paths(sub, variant)
    started = time.time()
    empty_both = sum(not (s.strip() or t.strip()) for s, t in zip(subjects, texts))
    composed = [db.compose(s, t) for s, t in zip(subjects, texts)]
    surrogates = sum(bool(db.SURROGATE.search(t)) for t in composed)
    composed = [db.SURROGATE.sub('�', t) for t in composed]
    if not composed:
        raise Refused(f'{sub.name}: no kept rows to score')
    encoded, truncated = db.encode_texts(tokenizer, composed, hp['max_length'], hp['char_window'])
    lengths = np.asarray([len(e) for e in encoded], dtype=np.int64)
    dtype = np.uint16 if len(tokenizer) <= np.iinfo(np.uint16).max + 1 else np.uint32
    arrays = {'ids': np.concatenate(encoded).astype(dtype),
              'offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    record = {**key, 'rows': int(len(lengths)), 'truncated': int(truncated.sum()),
              'truncated_share': float(truncated.mean()), 'empty_subject_and_body': int(empty_both),
              'rows_with_surrogates_replaced': int(surrogates), 'mean_tokens': float(lengths.mean()),
              'median_tokens': float(np.median(lengths)), 'dtype': np.dtype(dtype).name, 'sha256': file_sha256(path),
              'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
    save_json(sidecar, record)  # dấu hiệu biến thể đã tokenize xong
    print(f'  {variant}: {record["rows"]} emails tokenized, {record["truncated"]} truncated, '
          f'{record["empty_subject_and_body"]} empty subject and body', flush=True)
    return record, arrays


def load_dataset_record(sub):
    """Bản ghi của tập đã xong (mọi file của nó khớp hash), hoặc None; file bị sửa thì từ chối."""
    path = Path(sub) / DATASET_RECORD
    if not path.exists():
        return None
    record = load_json(path)
    if record.get('status') != 'complete':
        raise Refused(f'{path} does not say status complete; use a new --output folder')
    for name, expected in (record.get('outputs_sha256') or {}).items():
        file = Path(sub) / name
        if not file.exists() or file_sha256(file) != expected:
            raise Refused(f'{file} changed after {Path(sub).name} finished; use a new --output folder')
    return record


# ---------------------------------------------------------------------------------------------------------------
# Bảng so sánh và kiểm cặp
# ---------------------------------------------------------------------------------------------------------------

def read_partner_results(run):
    return pd.read_csv(Path(run) / 'results.csv', float_precision='round_trip')


def partner_frame(results, detector, keys):
    return results[(results.Detector == detector) & (results.Model == PARTNER_MODEL)].set_index(keys)


def _same(a, b):
    """Hai giá trị bằng nhau, coi trống/NaN/None là bằng nhau."""
    a_missing = a is None or (isinstance(a, float) and np.isnan(a))
    b_missing = b is None or (isinstance(b, float) and np.isnan(b))
    return a_missing and b_missing or (not a_missing and not b_missing and a == b)


def comparison_table(dataset, results, partner_results, thresholds):
    """DistilBERT, MLP IAP và MLP E-PhishGen cạnh nhau cho mỗi biến thể × lát: mọi cột số liệu của results.csv
    (giá trị đối tác chép nguyên từ results.csv của run 3a/3b), rồi Delta = DistilBERT − đối tác cho FPR, recall,
    ROC-AUC."""
    keys = dataset.result_keys
    metrics = [c for c in partner_results.columns if c not in ('Detector', 'Model', 'primary', *keys)]
    missing = [m for m in metrics if m not in results.columns]
    if missing:
        raise Refused(f'{dataset.name} results.csv has metric columns {missing} that DistilBERT results lack')
    index = pd.MultiIndex.from_frame(results[keys])
    arms = {MODEL_LABEL: results.set_index(keys)}
    for label, detector, _ in PARTNERS:
        part = partner_frame(partner_results, detector, keys)
        if not part.index.is_unique or len(part) != len(results) or set(part.index) != set(index):
            raise Refused(f'{dataset.name} results.csv {detector} {PARTNER_MODEL} rows do not match the '
                          'variant × slice cells of this run')
        if not (part.threshold.to_numpy(dtype=float) == thresholds[label]).all():
            raise Refused(f'{dataset.name} results.csv {detector} {PARTNER_MODEL} threshold differs from its manifest')
        arms[label] = part.reindex(index)
    prefix = {MODEL_LABEL: MODEL_LABEL, **{label: p for label, _, p in PARTNERS}}
    columns = {key: results[key].to_numpy() for key in keys}
    columns['primary'] = results.primary.to_numpy()
    for metric in metrics:
        for label, arm in arms.items():
            columns[f'{prefix[label]}_{metric}'] = arm[metric].to_numpy()
    out = pd.DataFrame(columns)
    for metric in COUNT_COLUMNS:
        if metric not in metrics:
            continue
        mine = out[f'{MODEL_LABEL}_{metric}'].tolist()
        for label, _, p in PARTNERS:
            if not all(_same(float(a) if a is not None else None, float(b) if b is not None else None)
                       for a, b in zip(mine, out[f'{p}_{metric}'].tolist())):
                raise Refused(f'{dataset.name}: {metric} of DistilBERT differs from {label} in results.csv; the kept '
                              'rows are not aligned')
    for metric in DELTA_METRICS:
        mine = pd.to_numeric(out[f'{MODEL_LABEL}_{metric}'], errors='coerce')
        for _, _, p in PARTNERS:
            out[f'Delta_{p}_{metric}'] = mine - pd.to_numeric(out[f'{p}_{metric}'], errors='coerce')
    return out, metrics


def verify_comparison(path, results_path, keys, metrics):
    """Đọc lại comparison.csv đã ghi: mỗi giá trị đối tác phải bằng đúng ô tương ứng của results.csv 3a/3b (so
    chuỗi, hoặc cùng giá trị số khi cách ghi khác). Trả về số ô đã so."""
    comparison = pd.read_csv(path, dtype=str, keep_default_na=False)
    stored = pd.read_csv(results_path, dtype=str, keep_default_na=False)
    index = pd.MultiIndex.from_frame(comparison[keys])
    compared, mismatches = 0, []
    for _, detector, p in PARTNERS:
        part = partner_frame(stored, detector, keys).reindex(index)
        for metric in metrics:
            for ours, theirs, cell in zip(comparison[f'{p}_{metric}'], part[metric], index):
                compared += 1
                if ours == theirs:
                    continue
                try:
                    if float(ours) == float(theirs):
                        continue
                except ValueError:
                    pass
                mismatches.append((detector, metric, cell, ours, theirs))
    if mismatches:
        raise RuntimeError(f'{path}: {len(mismatches)} partner value(s) differ from {results_path}; first: '
                           f'{mismatches[:3]}')
    return compared


def read_partner_scores(run, dataset, scores):
    """Cột IAP:MLP và EPhishGen:MLP của scores.csv.gz 3a/3b, ghép theo dòng và biến thể vào khung điểm DistilBERT
    (phải khớp một-một, cùng nhãn). Trả về khung điểm có thêm hai cột đối tác."""
    keys = [dataset.row_column, dataset.axis, 'header']
    columns = [f'{detector}:{PARTNER_MODEL}' for _, detector, _ in PARTNERS]
    partner = pd.read_csv(Path(run) / 'scores.csv.gz', usecols=keys + [dataset.label_column] + columns,
                          dtype={dataset.label_column: str, dataset.axis: str, 'header': str},
                          float_precision='round_trip')
    mine = scores[keys + [dataset.label_column]].copy()
    mine[dataset.label_column] = mine[dataset.label_column].astype(str)
    try:
        merged = mine.merge(partner, on=keys, how='left', validate='one_to_one', suffixes=('', '_partner'),
                            indicator=True)
    except pd.errors.MergeError as exc:
        raise Refused(f'{run}/scores.csv.gz has duplicate row × variant keys: {exc}') from None
    label = dataset.label_column
    if len(partner) != len(mine) or (merged['_merge'] != 'both').any() or \
            (merged[label] != merged[f'{label}_partner']).any():
        raise Refused(f'{run}/scores.csv.gz is not aligned with the kept rows × variants of its rows.csv')
    out = scores.copy()
    for column in columns:
        values = merged[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise Refused(f'{run}/scores.csv.gz has non-finite {column} scores')
        out[column] = values
    return out


def check_cell(frame, detector, model, cell, y, scores, threshold, source):
    """Số liệu tính lại từ điểm ở ngưỡng phải bằng ô (biến thể chính, lát) của bảng kết quả tương ứng."""
    mask = (frame.Detector == detector) & (frame.Model == model)
    for key, value in cell.items():
        mask &= frame[key] == value
    if int(mask.sum()) != 1:
        raise Refused(f'{source} has no single {detector} {model} row for {cell}')
    row = frame[mask].iloc[0]
    metrics = et.rate_metrics(y, scores, threshold)
    for key in ('FPR', 'recall', 'ROC-AUC'):
        a, b = metrics[key], row[key]
        if (a is None) != pd.isna(b) or (a is not None and not np.isclose(a, float(b), rtol=0.0, atol=1e-12)):
            raise Refused(f'{detector} {model} scores at its threshold give {key} {a} for {cell}, but {source} '
                          f'records {b}: scores and results are not aligned')


def paired_table(dataset, scored, threshold, thresholds, results, partner_results, run):
    """DistilBERT − MLP IAP và DistilBERT − MLP E-PhishGen trên biến thể chính: ROC-AUC, Recall, FPR với khoảng 95%
    từ bootstrap cặp (db.paired_tests: cùng các lần bốc cho mọi arm, mỗi arm ở ngưỡng của nó) và McNemar chính xác."""
    primary = scored[(scored[dataset.axis] == dataset.primary[0]) &
                     (scored.header == dataset.primary[1])].reset_index(drop=True)
    frames = []
    for name, mask, y, groups in dataset.paired_slices(primary):
        cell = dataset.primary_cell(name)
        arms = {MODEL_LABEL: (primary[MODEL_LABEL].to_numpy(dtype=float)[mask], threshold)}
        check_cell(results, MODEL_LABEL, MODEL_LABEL, cell, y, arms[MODEL_LABEL][0], threshold,
                   f'{dataset.name}/results.csv (DistilBERT)')
        for label, detector, _ in PARTNERS:
            arms[label] = (primary[f'{detector}:{PARTNER_MODEL}'].to_numpy(dtype=float)[mask], thresholds[label])
            check_cell(partner_results, detector, PARTNER_MODEL, cell, y, arms[label][0], thresholds[label],
                       f'{run}/results.csv')
        tests = db.paired_tests(y, groups, arms)
        tests = tests[tests.Metric.isin(PAIRED_METRICS)].reset_index(drop=True)
        head = {'Dataset': dataset.name, dataset.axis: dataset.primary[0], 'header': dataset.primary[1],
                'Slice': name, 'Unit': dataset.unit, 'n': int(mask.sum()), 'n_legitimate': int((y == 0).sum()),
                'n_phishing': int((y == 1).sum())}
        frames.append(pd.concat([pd.DataFrame([head] * len(tests)), tests], axis=1))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# Một tập
# ---------------------------------------------------------------------------------------------------------------

def run_dataset(output, dataset, run, info, distil, scorer, workers):
    """Field (giống hệt giữa header), token, điểm của từng biến thể placeholder/URL, rồi các bảng. Tập đã xong thì
    kiểm hash và bỏ qua."""
    sub = Path(output) / dataset.name
    record = load_dataset_record(sub)
    if record is not None:
        print(f'{dataset.name}: already complete', flush=True)
        return record
    started = time.time()
    sub.mkdir(exist_ok=True)
    kept, rows = dataset.read_kept(run)
    if len(rows) != info['kept_rows'] or len(set(rows)) != len(rows):
        raise Refused(f'{run}/rows.csv keeps {len(rows)} rows, its manifest says {info["kept_rows"]}')
    hp = distil['inference']
    base_key = {'dataset': dataset.name, 'emails_zip_sha256': info['outputs_sha256']['emails.zip'],
                'rows_sha256': db.record_ids_sha256(rows), 'max_length': hp['max_length'],
                'char_window': hp['char_window']}
    token_records, tokens = {}, {}
    for variant in dataset.axis_values:
        token_records[variant], tokens[variant] = load_token_record(sub, variant, {**base_key, 'variant': variant})
    pending = [v for v in dataset.axis_values if token_records[v] is None]
    if pending:
        print(f'{dataset.name}: extracting subject/body of {len(rows)} kept rows x {len(dataset.variants)} variants',
              flush=True)
        emails = dataset.read_emails(Path(run) / 'emails.zip', rows)
        fields = dataset.external_fields(emails, rows, workers)  # khác giữa header thì ConfigMismatch
        del emails
        for variant in pending:
            token_records[variant], tokens[variant] = tokenize_variant(
                sub, variant, *fields[variant], scorer.tokenizer, hp, {**base_key, 'variant': variant})
        del fields
    margins, score_records = {}, {}
    for variant in dataset.axis_values:
        stored, values = db.load_scores(sub, variant, len(rows), distil['checkpoint_sha256'])
        if stored is not None and stored.get('tokens_sha256') != token_records[variant]['sha256']:
            raise Refused(f'{sub}/scores/{variant}.npz was scored from other tokens; use a new --output folder')
        if stored is None:
            began = time.time()
            values = scorer.margins(tokens[variant])
            stored = db.save_scores(sub, variant, values, {
                'dataset': dataset.name, 'variant': variant, 'rows': len(rows),
                'checkpoint_sha256': distil['checkpoint_sha256'], 'tokens_sha256': token_records[variant]['sha256'],
                'seconds': round(time.time() - began, 1)})
            print(f'  {variant}: scored {len(rows)} emails in {stored["seconds"]} s', flush=True)
        margins[variant], score_records[variant] = values, stored
    threshold = distil['threshold']
    scores = dataset.score_frame(kept, margins)
    results = dataset.results(scores, threshold)
    primary = results[results.primary][dataset.primary_columns]
    partner_results = read_partner_results(run)
    thresholds = info['partner_thresholds']
    comparison, metrics = comparison_table(dataset, results, partner_results, thresholds)
    scored = read_partner_scores(run, dataset, scores)
    paired = paired_table(dataset, scored, threshold, thresholds, results, partner_results, run)
    db.save_csv_gz(sub / 'scores.csv.gz', scores)
    save_csv(sub / 'results.csv', results)
    save_csv(sub / 'results_primary.csv', primary)
    save_csv(sub / 'comparison.csv', comparison)
    save_csv(sub / 'paired_tests.csv', paired)
    cells = verify_comparison(sub / 'comparison.csv', Path(run) / 'results.csv', dataset.result_keys, metrics)
    files = list(DATASET_FILES)
    for variant in dataset.axis_values:
        files += [f'tokens/{variant}.npz', f'tokens/{variant}.json', f'scores/{variant}.npz', f'scores/{variant}.json']
    record = {'dataset': dataset.name, 'status': 'complete', 'rows': len(rows),
              'scored_rows_x_variants': int(len(scores)), 'tokens': token_records, 'scores': score_records,
              'partner_cells_equal_to_results_csv': cells,
              'primary': primary.to_dict('records'),
              'paired_tests': paired[['Slice', 'Partner', 'Metric', 'Model-value', 'Partner-value', 'Delta', 'CI-low',
                                      'CI-high', 'McNemar-p']].to_dict('records'),
              'outputs_sha256': {name: file_sha256(sub / name) for name in files},
              'seconds': round(time.time() - started, 1), 'finished': time.ctime()}
    save_json(sub / DATASET_RECORD, json.loads(json.dumps(record, default=float)))  # dấu hiệu tập đã xong
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(paired[['Slice', 'Partner', 'Metric', 'Model-value', 'Partner-value', 'Delta', 'CI-low', 'CI-high',
                      'McNemar-p']].to_string(index=False), flush=True)
    return load_json(sub / DATASET_RECORD)


# ---------------------------------------------------------------------------------------------------------------
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def run(output, distilbert_run=DEFAULT_DISTILBERT_RUN, ephishllm_run=DEFAULT_EPHISHLLM_RUN,
        phishfuzzer_run=DEFAULT_PHISHFUZZER_RUN, weights=DEFAULT_WEIGHTS, workers=1, allow_cpu=False, pins=None):
    """Chạy toàn bộ (hoặc tiếp tục). Trả về mã thoát: 0 xong, 2 từ chối. pins chỉ để test ghi đè."""
    started = time.time()
    pins = dl.FILES if pins is None else pins
    output = Path(output)
    external_runs = {EphishllmData.name: Path(ephishllm_run), PhishfuzzerData.name: Path(phishfuzzer_run)}
    lock = None
    try:
        device = db.pick_device(allow_cpu)
        distil, datasets, _ = check_inputs(distilbert_run, external_runs, weights, pins)
        config = config_record(distil, datasets, weights, pins, device)
        state = claim(output, config, (distilbert_run, *external_runs.values(), weights))
        lock = db.acquire_lock(output)
        print(f'{"New run" if state == "new" else "Resuming"} in {output} on {device["type"]} ({device["name"]})',
              flush=True)
        db.update_state(output, status='running', environment={**git_state(), 'cpu_count': os.cpu_count(),
                                                                'workers': workers},
                        deviations=DEVIATIONS, threshold_selected_on_external_data=False)
        scorer = Scorer(distilbert_run, weights, distil['inference'], device)
        print('Reproduction gate: rescore the v6 test split from the 4a tokens', flush=True)
        reproduction = reproduction_gate(output, distilbert_run, distil, scorer)
        db.update_state(output, reproduction=reproduction)
        summaries = {}
        for dataset in DATASETS:
            print(f'Dataset {dataset.name}: {external_runs[dataset.name]}', flush=True)
            summaries[dataset.name] = run_dataset(output, dataset, external_runs[dataset.name],
                                                  datasets[dataset.name], distil, scorer, workers)
        outputs = {f'{name}/{file}': summary['outputs_sha256'][file] for name, summary in summaries.items()
                   for file in DATASET_FILES}
        code_now = code_hashes()
        db.update_state(output, status='complete',
                        datasets={name: {k: summary[k] for k in ('rows', 'scored_rows_x_variants',
                                                                 'partner_cells_equal_to_results_csv', 'primary',
                                                                 'paired_tests')}
                                  for name, summary in summaries.items()},
                        outputs_sha256=outputs,
                        code_changed_during_run=sorted(f for f, h in code_now.items() if h != config['code_sha256'][f]),
                        finished=time.ctime(), seconds_this_invocation=round(time.time() - started, 1))
        print(f'Done: {output}', flush=True)
        return 0
    except REFUSALS as exc:
        if lock is not None:  # thư mục đã là của script này (cấu hình khớp): ghi lý do từ chối
            db.update_state(output, status='refused', refusal=str(exc))
        print(f'Refused: {exc}', file=sys.stderr, flush=True)
        return 2
    except BaseException as exc:
        if lock is not None:
            try:
                db.update_state(output, status='failed', error=repr(exc), traceback=traceback.format_exc())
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
    parser = argparse.ArgumentParser(description='Chấm DistilBERT đã đóng băng (4a) trên E-PhishLLM và PhishFuzzer, '
                                                 'cạnh MLP của IAP và E-PhishGen (xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_distilbert_external')
    parser.add_argument('--distilbert-run', type=Path, default=DEFAULT_DISTILBERT_RUN, help='Run 4a (chỉ đọc)')
    parser.add_argument('--ephishllm-run', type=Path, default=DEFAULT_EPHISHLLM_RUN, help='Run 3a (chỉ đọc)')
    parser.add_argument('--phishfuzzer-run', type=Path, default=DEFAULT_PHISHFUZZER_RUN, help='Run 3b (chỉ đọc)')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Thư mục của download_distilbert.py')
    parser.add_argument('--workers', type=iap.positive_int, default=iap.default_workers(),
                        help='Số tiến trình đọc field từ .eml (không đổi kết quả)')
    parser.add_argument('--allow-cpu', action='store_true', help='Cho phép chạy CPU khi không có CUDA (chỉ cho test)')
    args = parser.parse_args(argv)
    # Như các bước khác của benchmark: chạy dưới PYTHONHASHSEED=0 (tự chạy lại tiến trình).
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = {**os.environ, 'PYTHONHASHSEED': '0'}
        return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               *(argv if argv is not None else sys.argv[1:])], env=environment).returncode
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()
    return run(args.output, args.distilbert_run, args.ephishllm_run, args.phishfuzzer_run, args.weights,
               workers=args.workers, allow_cpu=args.allow_cpu)


if __name__ == '__main__':
    sys.exit(main())
