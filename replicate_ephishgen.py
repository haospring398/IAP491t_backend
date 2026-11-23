"""Tái lập thí nghiệm 1 (cross-evaluation, bảng 2) của E-PhishGen trên chính dataset của tác giả.

8 dataset × 5 seed × 5 model TF-IDF (ephishgen_baseline.py). Mỗi job (dataset train, seed) train 5 model
trên 70% của dataset đó rồi chấm trên phần test 30% cùng seed của MỌI dataset (ma trận 8×8). Notebook
ML_5seed công bố chỉ chấm trên test cùng dataset; phần chấm chéo là cách hiểu của chúng tôi về bảng 2
(notebook DistilBERT chấm trên tập val của dataset khác). Đây KHÔNG phải so sánh với IAP và không đọc dữ
liệu IAP.

    .venv/Scripts/python.exe replicate_ephishgen.py --data external/ephishgen/datasets_ML \
        --output runs/2026-11-23_ephishgen_replication [--jobs 4] [--datasets TREC CEAS] [--seeds 7 28]

Mỗi job ghi jobs/<dataset>__seed<k>.csv (+ .json) nguyên tử; chạy lại cùng --output thì bỏ qua job đã
xong. run_config.json khoá cấu hình, hash code, hash dữ liệu và phiên bản thư viện: khác thì từ chối.
Không lưu model, chỉ lưu điểm.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import ephishgen_baseline as eb

BASE_DIR = Path(__file__).resolve().parent
CODE_FILES = ('replicate_ephishgen.py', 'ephishgen_baseline.py')
DEFINITION_VERSION = 1  # Tăng khi đổi cách chia/chấm: thư mục cũ không còn được coi là cùng cấu hình.
MARKER = 'run_config.json'
PAPER_TABLE = BASE_DIR / 'benchmarks' / 'ephishgen_paper_table2.csv'
PAPER_AVG_DROP = BASE_DIR / 'benchmarks' / 'ephishgen_paper_table2_avg_drop.csv'
FLAG_TOLERANCE = 0.02  # bài báo in 2 chữ số thập phân
# Tên file CSV của archive -> tên dataset trong bài báo, theo thứ tự cột của bảng 2.
DATASET_NAMES = {
    'Al-Subaiey_CEAS': 'CEAS', 'Al-Subaiey_Enron': 'Enron-v1', 'Al-Subaiey_Ling': 'Ling-v1',
    'Al-Subaiey_SpamAssassin': 'SpamAssassin', 'Champa_Trec': 'TREC',
    'Chatuat_Enhancing_Phishing_Detection': 'Chataut',  # bảng 2 in nhầm "Chatuat"
    'Giri_EnronSpamSubset': 'Enron-v2', 'Giri_LingSpam': 'Ling-v2'}
PAPER_ORDER = tuple(DATASET_NAMES.values())
# Bảng 1 của bài báo: (số dòng, phishing, benign).
PAPER_TABLE1 = {'CEAS': (39126, 21829, 17297), 'Enron-v1': (29569, 13778, 15791), 'Ling-v1': (2797, 445, 2352),
                'SpamAssassin': (5791, 1704, 4087), 'TREC': (123232, 55291, 67941),
                'Chataut': (24583, 19681, 4902), 'Enron-v2': (9601, 4687, 4914), 'Ling-v2': (2590, 423, 2167)}
# F1 trung bình trên đường chéo (40 lần chấm) mà bài báo nêu trong mục thảo luận, và cột "Single" của bảng 3.
PAPER_DIAGONAL_TEXT = {'MLP': 0.977, 'RF': 0.978}
PAPER_SINGLE = {'LR': 0.95, 'NB': 0.94, 'MLP': 0.98, 'RF': 0.98, 'SVM': 0.97}
RAW_COLUMNS = ['trained_on', 'tested_on', 'model', 'seed', 'n_train', 'n_test', 'accuracy', 'precision', 'recall',
               'f1', 'tn', 'fp', 'fn', 'tp']
DEVIATIONS = [
    'Cross-evaluation (scoring each model on the same-seed 30% test split of every other dataset) is our '
    'interpretation of Table 2; the published ML_5seed notebook only scores the same-dataset test split.',
    'Library versions differ from the authors\' Colab environment (see environment); nltk PorterStemmer is used as '
    'in the notebook.',
    'Clean text and the 6 numeric features are recomputed from raw subject/text; disagreements with the archive\'s '
    'precomputed columns are counted per dataset (datasets.<name>.precomputed_disagreements).',
    'Random Forest n_jobs is set per worker (notebook: -2); results do not depend on it.',
    'precision/recall use zero_division=0, the value sklearn returns by default after warning.',
]


class ConfigMismatch(RuntimeError):
    """--output đã thuộc về cấu hình/code/dữ liệu khác."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def save_csv(path, frame, index=False):
    path = Path(path)
    tmp = path.with_name(path.name + '.part')
    frame.to_csv(tmp, index=index)
    os.replace(tmp, path)


def dataset_name(stem):
    return DATASET_NAMES.get(stem, stem)


def discover(data_dir, selected=None):
    """[(tên, đường dẫn)] theo thứ tự bảng 2, dataset lạ xếp sau theo tên. selected nhận tên file hoặc tên bài báo."""
    data_dir = Path(data_dir)
    found = {dataset_name(p.stem): p for p in sorted(data_dir.glob('*.csv'))}
    if not found:
        raise FileNotFoundError(f'no CSV files in {data_dir}')
    if selected:
        wanted = {dataset_name(s) for s in selected}
        unknown = sorted(wanted - set(found))
        if unknown:
            raise ValueError(f'unknown dataset(s) {unknown}; available: {", ".join(found)}')
        found = {n: p for n, p in found.items() if n in wanted}
    order = {n: i for i, n in enumerate(PAPER_ORDER)}
    return sorted(found.items(), key=lambda item: (order.get(item[0], len(order)), item[0]))


def library_versions():
    import scipy
    import sklearn
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                'pandas': pd.__version__, 'sklearn': sklearn.__version__}
    try:
        import nltk
        versions['nltk'] = nltk.__version__
    except ImportError:
        versions['nltk'] = None
    return versions


def git_state():
    def git(*args):
        result = subprocess.run(['git', *args], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit, changed = git('rev-parse', 'HEAD'), git('status', '--porcelain', '--', *CODE_FILES)
    except Exception:  # không có git: chỉ mất thông tin
        commit = changed = None
    return {'git_commit': commit, 'git_code_dirty': None if changed is None else bool(changed)}


def config_record(datasets, seeds):
    """Mọi thứ quyết định kết quả. Thư mục output chỉ được chạy tiếp khi bản ghi này khớp hoàn toàn."""
    return {'kind': 'ephishgen_replication', 'definition_version': DEFINITION_VERSION,
            'seeds': [int(s) for s in seeds], 'test_size': eb.TEST_SIZE, 'models': list(eb.MODELS),
            'datasets': [{'name': n, 'file': p.name, 'sha256': file_sha256(p)} for n, p in datasets],
            'code_sha256': {name: file_sha256(BASE_DIR / name) for name in CODE_FILES},
            'versions': library_versions(),
            'upstream': {'repo': eb.UPSTREAM_REPO, 'commit': eb.UPSTREAM_COMMIT, 'paper': eb.PAPER}}


def claim_output(output, config):
    """Chỉ ghi vào thư mục mới, hoặc thư mục tái lập có run_config.json khớp cấu hình hiện tại."""
    output = Path(output)
    for parent in output.resolve().parents:
        if any((parent / name).exists() for name in ('manifest.json', 'features_manifest.json', MARKER,
                                                     'ablation.json')):
            raise ConfigMismatch(f'--output must not be inside another run folder ({parent})')
    marker = output / MARKER
    if marker.exists():
        stored = json.loads(marker.read_text(encoding='utf-8'))
        if stored != config:
            changed = sorted(k for k in set(stored) | set(config) if stored.get(k) != config.get(k))
            raise ConfigMismatch(f'{output} was started with a different configuration ({", ".join(changed)} '
                                 'differ: code, data, seeds, datasets or library versions); use a new --output folder')
        return 'resume'
    if output.exists() and any(output.iterdir()):
        raise ConfigMismatch(f'{output} is not empty and is not an E-PhishGen replication folder')
    output.mkdir(parents=True, exist_ok=True)
    save_json(marker, config)
    return 'new'


def _rename_precomputed(frame):
    """Giữ cột tính sẵn của archive dưới tên archive_<cột> để đếm chỗ khác với bản tính lại."""
    return frame.rename(columns={c: f'archive_{c}' for c in eb.FEATURE_COLUMNS if c in frame.columns})


def precomputed_disagreements(frame):
    """Số dòng (sau lọc) mà cột tính lại khác cột tính sẵn của archive; None nếu archive không có cột đó."""
    result = {}
    for column in eb.FEATURE_COLUMNS:
        stored = f'archive_{column}'
        if stored not in frame.columns:
            result[column] = None
            continue
        if column in eb.TEXT_COLUMNS:
            # read_csv đọc chuỗi rỗng thành NaN.
            other = frame[stored].where(frame[stored].notna(), '').astype(str).to_numpy()
            result[column] = int((frame[column].to_numpy() != other).sum())
        else:
            other = pd.to_numeric(frame[stored], errors='coerce').to_numpy(dtype=float)
            result[column] = int((frame[column].to_numpy(dtype=float) != other).sum())
    return result


def prepare_one(name, path):
    """Đọc CSV như notebook (read_csv mặc định), lọc và tính lại feature. Trả về (tên, frame tối thiểu, info)."""
    eb.require_nltk()
    started = time.time()
    frame, info = eb.prepare_dataset(_rename_precomputed(pd.read_csv(path)))
    info['precomputed_disagreements'] = precomputed_disagreements(frame)
    paper = PAPER_TABLE1.get(name)
    if paper:
        counts = info['label_counts']
        info['paper_table1'] = {'rows': paper[0], 'phishing': paper[1], 'benign': paper[2]}
        info['matches_paper_table1'] = (info['rows'], counts.get('1', 0), counts.get('0', 0)) == paper
    info['seconds'] = round(time.time() - started, 1)
    return name, frame[list(eb.FEATURE_COLUMNS) + ['label']].copy(), info


def split(frame, seed):
    from sklearn.model_selection import train_test_split
    return train_test_split(frame[list(eb.FEATURE_COLUMNS)], frame['label'], test_size=eb.TEST_SIZE,
                            random_state=seed, stratify=frame['label'])


def score(y_true, y_pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y_true, y_pred), 'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0), 'f1': f1_score(y_true, y_pred, zero_division=0),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def run_job(train_name, seed, prepared, rf_n_jobs=-2):
    """Train 5 model trên phần train (seed) của train_name, chấm trên phần test cùng seed của mọi dataset."""
    warnings.filterwarnings('ignore', category=FutureWarning)  # 'penalty' của LogisticRegression (giữ như notebook)
    tests = {}
    for name, frame in prepared.items():
        X_train, X_test, y_train, y_test = split(frame, seed)
        tests[name] = (X_test, y_test.to_numpy())
        if name == train_name:
            train = (X_train, y_train)
    rows, seconds = [], {}
    for model_name, model in eb.load_models(seed, rf_n_jobs=rf_n_jobs).items():
        started = time.time()
        pipeline = eb.build_pipeline(model)
        pipeline.fit(*train)
        fitted = time.time()
        for test_name, (X_test, y_test) in tests.items():
            rows.append({'trained_on': train_name, 'tested_on': test_name, 'model': model_name, 'seed': int(seed),
                         'n_train': int(len(train[1])), 'n_test': int(len(y_test)),
                         **score(y_test, pipeline.predict(X_test))})
        seconds[model_name] = {'fit': round(fitted - started, 1), 'predict': round(time.time() - fitted, 1)}
    return pd.DataFrame(rows, columns=RAW_COLUMNS), seconds


_PREPARED = {}


def _init_worker(prepared):
    _PREPARED.clear()
    _PREPARED.update(prepared)


def _job_worker(train_name, seed, rf_n_jobs):
    return run_job(train_name, seed, _PREPARED, rf_n_jobs)


def job_id(name, seed):
    return f'{name}__seed{seed}'


def job_complete(output, name, seed, expected_rows):
    path = Path(output) / 'jobs' / f'{job_id(name, seed)}.csv'
    if not path.exists():
        return False
    try:
        return len(pd.read_csv(path)) == expected_rows
    except Exception:
        return False


def save_job(output, name, seed, frame, seconds):
    folder = Path(output) / 'jobs'
    folder.mkdir(exist_ok=True)
    save_json(folder / f'{job_id(name, seed)}.json', {'trained_on': name, 'seed': int(seed), 'seconds': seconds,
                                                      'finished': time.ctime()})
    save_csv(folder / f'{job_id(name, seed)}.csv', frame)  # file CSV là dấu hiệu job đã xong


def f1_matrix(raw, model, order):
    """F1 trung bình qua các seed: hàng = train, cột = test, thêm cột average_drop = đường chéo - TB ngoài chéo."""
    sub = raw[raw.model == model]
    matrix = sub.groupby(['trained_on', 'tested_on']).f1.mean().unstack().reindex(index=order, columns=order)
    drops = []
    for row in order:
        others = [c for c in order if c != row]
        drops.append(matrix.loc[row, row] - matrix.loc[row, others].mean() if others else np.nan)
    matrix['average_drop'] = drops
    matrix.index.name = 'trained_on'
    return matrix


def compare_to_paper(raw, paper, tolerance=FLAG_TOLERANCE):
    """Mỗi ô của bảng 2 (5 model ML) kèm mean/std F1 qua seed của chúng tôi, delta = ours - paper, cờ |delta| > tol."""
    paper = paper[paper.model.isin(eb.MODELS)].copy()
    stats = raw.groupby(['model', 'trained_on', 'tested_on']).f1.agg(['mean', 'std', 'count']).reset_index()
    merged = paper.merge(stats, on=['model', 'trained_on', 'tested_on'], how='left')
    merged = merged.rename(columns={'f1': 'paper_f1', 'mean': 'our_mean_f1', 'std': 'our_std_f1', 'count': 'n_seeds'})
    merged['n_seeds'] = merged['n_seeds'].fillna(0).astype(int)
    merged['delta'] = merged['our_mean_f1'] - merged['paper_f1']
    merged['flag'] = merged['delta'].abs() > tolerance
    return merged[['model', 'trained_on', 'tested_on', 'paper_f1', 'our_mean_f1', 'our_std_f1', 'n_seeds', 'delta',
                   'flag']]


def compare_avg_drop(matrices, paper_drop):
    rows = []
    for record in paper_drop.itertuples(index=False):
        if record.model not in matrices:
            continue
        matrix = matrices[record.model]
        ours = matrix.loc[record.trained_on, 'average_drop'] if record.trained_on in matrix.index else np.nan
        rows.append({'model': record.model, 'trained_on': record.trained_on, 'paper_average_drop': record.average_drop,
                     'our_average_drop': ours, 'delta': ours - record.average_drop})
    return pd.DataFrame(rows)


def diagonal_summary(raw):
    """F1 trên test cùng dataset, gộp mọi (dataset, seed): mean và std (ddof=1) như mục thảo luận của bài báo."""
    diagonal = raw[raw.trained_on == raw.tested_on]
    rows = []
    for model in eb.MODELS:
        values = diagonal[diagonal.model == model].f1
        rows.append({'model': model, 'our_mean_f1': values.mean(), 'our_std_f1': values.std(),
                     'n_evaluations': int(len(values)), 'paper_single_table3': PAPER_SINGLE.get(model),
                     'paper_mean_text': PAPER_DIAGONAL_TEXT.get(model)})
    return pd.DataFrame(rows)


def write_outputs(output, raw, order, paper_table=PAPER_TABLE, paper_drop=PAPER_AVG_DROP):
    output = Path(output)
    raw = raw.sort_values(['trained_on', 'seed', 'model', 'tested_on'],
                          key=lambda s: s.map({n: i for i, n in enumerate(order)}) if s.name in
                          ('trained_on', 'tested_on') else s).reset_index(drop=True)
    save_csv(output / 'results_raw.csv', raw)
    matrices = {}
    for model in eb.MODELS:
        matrices[model] = f1_matrix(raw, model, order)
        save_csv(output / f'f1_matrix_{model}.csv', matrices[model].round(4), index=True)
    comparison = compare_to_paper(raw, pd.read_csv(paper_table))
    save_csv(output / 'comparison_to_paper.csv', comparison.round(4))
    drop = compare_avg_drop(matrices, pd.read_csv(paper_drop))
    save_csv(output / 'comparison_avg_drop.csv', drop.round(4))
    diagonal = diagonal_summary(raw)
    save_csv(output / 'diagonal_summary.csv', diagonal.round(4))
    compared = comparison[comparison.n_seeds > 0]
    return {'cells_compared': int(len(compared)), 'cells_flagged': int(compared.flag.sum()),
            'max_abs_delta': None if compared.empty else round(float(compared.delta.abs().max()), 4),
            'mean_abs_delta': None if compared.empty else round(float(compared.delta.abs().mean()), 4),
            'diagonal': {r.model: {'ours_mean': round(float(r.our_mean_f1), 4),
                                   'ours_std': round(float(r.our_std_f1), 4) if pd.notna(r.our_std_f1) else None,
                                   'n': r.n_evaluations, 'paper_text': r.paper_mean_text,
                                   'paper_table3': r.paper_single_table3} for r in diagonal.itertuples()}}


def acquire_lock(output):
    path = Path(output) / 'lock'
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'{path} exists: another process may be running on this folder; delete it if not')
    os.write(fd, f'pid={os.getpid()} started={time.ctime()}\n'.encode())
    os.close(fd)
    return path


def prepare_all(datasets, jobs):
    if jobs == 1:
        return [prepare_one(n, p) for n, p in datasets]
    with ProcessPoolExecutor(max_workers=min(jobs, len(datasets))) as pool:
        futures = [pool.submit(prepare_one, n, p) for n, p in datasets]
        return [f.result() for f in futures]


def run_jobs(output, pending, prepared, jobs, rf_n_jobs, expected_rows):
    """Chạy các job chưa xong; job lỗi được ghi lại, các job khác vẫn chạy. Trả về danh sách lỗi."""
    failed = []

    def finish(name, seed, result):
        frame, seconds = result
        if len(frame) != expected_rows:
            raise RuntimeError(f'{job_id(name, seed)} produced {len(frame)} rows, expected {expected_rows}')
        save_job(output, name, seed, frame, seconds)
        total = sum(v['fit'] + v['predict'] for v in seconds.values())
        print(f'{job_id(name, seed)}: done in {total / 60:.1f} min', flush=True)

    if jobs == 1:
        for name, seed in pending:
            try:
                finish(name, seed, run_job(name, seed, prepared, rf_n_jobs))
            except Exception as exc:
                failed.append({'job': job_id(name, seed), 'error': repr(exc)})
                print(f'{job_id(name, seed)}: FAILED ({exc!r})', flush=True)
        return failed
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker, initargs=(prepared,)) as pool:
        futures = {pool.submit(_job_worker, name, seed, rf_n_jobs): (name, seed) for name, seed in pending}
        for future in as_completed(futures):
            name, seed = futures[future]
            try:
                finish(name, seed, future.result())
            except Exception as exc:  # gồm BrokenProcessPool (ví dụ hết RAM): job đã xong vẫn giữ
                failed.append({'job': job_id(name, seed), 'error': repr(exc)})
                print(f'{job_id(name, seed)}: FAILED ({exc!r})', flush=True)
    return failed


def default_jobs():
    # Tối đa 2: mỗi worker giữ toàn bộ dataset đã làm sạch (~2,2 GB), 4 worker làm cạn RAM máy 15,7 GB.
    return max(1, min(2, (os.cpu_count() or 1) // 4))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return number


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):  # console Windows mặc định cp1252
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tái lập bảng 2 của E-PhishGen (TF-IDF ML) trên dataset của tác giả')
    parser.add_argument('--data', type=Path, required=True, help='Thư mục 8 CSV datasets_ML (download_ephishgen.py)')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD_name>/')
    parser.add_argument('--jobs', type=positive_int, default=default_jobs(), help='Số job (dataset, seed) chạy song song')
    parser.add_argument('--datasets', nargs='+', metavar='NAME', help='Tên file hoặc tên bài báo (mặc định: tất cả)')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(eb.SEEDS))
    args = parser.parse_args(argv)
    try:
        eb.require_nltk()
    except RuntimeError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 3
    try:
        datasets = discover(args.data, args.datasets)
        config = config_record(datasets, args.seeds)
        state = claim_output(args.output, config)
        lock = acquire_lock(args.output)
    except (ConfigMismatch, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        return 2
    started = time.time()
    try:
        print(f'{state} run in {args.output}: {len(datasets)} datasets, seeds {args.seeds}, {args.jobs} job(s)',
              flush=True)
        infos, prepared = {}, {}
        for name, frame, info in prepare_all(datasets, args.jobs):
            infos[name] = info
            if info['accepted']:
                prepared[name] = frame
            print(f'{name}: {info["rows"]} rows {info["label_counts"]}, '
                  f'{"accepted" if info["accepted"] else "SKIPPED (" + ", ".join(info["skip_reasons"]) + ")"}, '
                  f'precomputed disagreements {info["precomputed_disagreements"]}', flush=True)
        skipped = {n: i['skip_reasons'] for n, i in infos.items() if not i['accepted']}
        order = list(prepared)
        expected_rows = len(eb.MODELS) * len(order)
        # Dataset train lớn nhất trước (TREC: SVC tuyến tính chậm nhất) để job dài không bị dồn về cuối.
        all_jobs = [(n, s) for n in sorted(order, key=lambda n: -len(prepared[n])) for s in args.seeds]
        pending = [(n, s) for n, s in all_jobs if not job_complete(args.output, n, s, expected_rows)]
        print(f'{len(all_jobs) - len(pending)} of {len(all_jobs)} jobs already complete', flush=True)
        rf_n_jobs = max(1, (os.cpu_count() or 1) // args.jobs)
        failed = run_jobs(args.output, pending, prepared, args.jobs, rf_n_jobs, expected_rows) if pending else []
        missing = [job_id(n, s) for n, s in all_jobs if not job_complete(args.output, n, s, expected_rows)]
        manifest = {'status': 'complete' if not missing else 'incomplete', 'config': config,
                    'environment': {**library_versions(), **git_state(), 'cpu_count': os.cpu_count(),
                                    'jobs': args.jobs, 'rf_n_jobs': rf_n_jobs},
                    'data_archive': _archive_manifest(args.data, config), 'datasets': infos, 'skipped_datasets': skipped,
                    'interpretation': DEVIATIONS[0], 'deviations': DEVIATIONS[1:], 'failed_jobs': failed,
                    'missing_jobs': missing, 'jobs': {job_id(n, s): _job_meta(args.output, n, s) for n, s in all_jobs},
                    'last_invocation': {'started': time.ctime(started), 'finished': time.ctime(),
                                        'seconds': round(time.time() - started, 1)}}
        if not missing:
            raw = pd.concat([pd.read_csv(Path(args.output) / 'jobs' / f'{job_id(n, s)}.csv') for n, s in all_jobs],
                            ignore_index=True)
            manifest['summary'] = write_outputs(args.output, raw, order)
            outputs = ['results_raw.csv', 'comparison_to_paper.csv', 'comparison_avg_drop.csv', 'diagonal_summary.csv']
            outputs += [f'f1_matrix_{m}.csv' for m in eb.MODELS]
            manifest['outputs_sha256'] = {name: file_sha256(Path(args.output) / name) for name in outputs}
            manifest['paper_reference_sha256'] = {p.name: file_sha256(p) for p in (PAPER_TABLE, PAPER_AVG_DROP)}
        save_json(Path(args.output) / 'manifest.json', manifest)
        if missing:
            print(f'Incomplete: {len(missing)} job(s) missing; run the same command again to resume', flush=True)
            return 1
        summary = manifest['summary']
        print(f'Complete: {summary["cells_compared"]} paper cells compared, {summary["cells_flagged"]} with '
              f'|delta| > {FLAG_TOLERANCE}, max |delta| {summary["max_abs_delta"]}', flush=True)
        for model in ('MLP', 'RF'):
            d = summary['diagonal'][model]
            print(f'{model} diagonal mean F1 {d["ours_mean"]} (std {d["ours_std"]}, n={d["n"]}) vs paper '
                  f'{d["paper_text"]}', flush=True)
        return 0
    finally:
        lock.unlink(missing_ok=True)


def _archive_manifest(data_dir, config):
    """manifest.json của download_ephishgen.py (thư mục cha của datasets_ML), nếu có, kèm việc hash từng CSV
    đang dùng có khớp hash lúc giải nén từ zip đã kiểm hay không."""
    path = Path(data_dir).resolve().parent / 'manifest.json'
    if not path.exists():
        return None
    try:
        stored = json.loads(path.read_text(encoding='utf-8'))
    except ValueError:
        return None
    extracted = stored.get('datasets_ML') or {}
    record = {k: stored.get(k) for k in ('source_link', 'zip', 'zip_bytes', 'zip_sha256')}
    record['csv_matches_extracted'] = {d['file']: extracted.get(d['file']) == d['sha256'] for d in config['datasets']}
    return record


def _job_meta(output, name, seed):
    path = Path(output) / 'jobs' / f'{job_id(name, seed)}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


if __name__ == '__main__':
    sys.exit(main())
