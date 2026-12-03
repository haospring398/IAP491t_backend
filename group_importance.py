"""Độ quan trọng hoán vị theo nhóm feature của IAP trên test v6 và tương phản cặp giữa các biến thể đầu vào 3a/3b.

Spec: _bmad-output/implementation-artifacts/spec-group-importance.md. Không train hay fit lại model nào:

(a) Với MLP (model chọn trên validation) và XGBoost của runs/2026-11-08_baseline_v6_local ở ngưỡng trong
    run_manifest, hoán vị đồng thời các cột của một nhóm feature (doc2vec, content, url, header, html, attachment,
    engineered_all) trên mọi dòng test bằng một hoán vị dòng duy nhất, 5 seed (0–4). Δ = có hoán vị − gốc cho
    ROC-AUC, AP, recall, FPR, trung bình qua các seed; khoảng 95% từ 1.000 lần bootstrap cụm theo _group (seed 0,
    block_ablation.cluster_weights/WeightedArm), mỗi lần bốc lấy trung bình qua cùng 5 seed. Theo nguồn: Δrecall cho
    nguồn phishing, ΔFPR cho nguồn hợp lệ, cùng trọng số bốc lại giới hạn trong nguồn (theo nhóm dataset của
    dataset_ablation.py và theo Source gốc).
(b) Với MLP của IAP và MLP E-PhishGen, mỗi biến thể không chính trừ biến thể chính trên điểm đã lưu của run 3a/3b
    (scores.csv.gz): ΔROC-AUC, Δrecall, ΔFPR ở ngưỡng manifest, 1.000 lần bốc seed 0, cùng các lần bốc cho mọi biến
    thể (3a: đơn vị là dòng; 3b: cụm Original_ID, chỉ dòng Phishing và Valid).

    .venv/Scripts/python.exe group_importance.py --output runs/<YYYY-MM-DD>_group_importance \\
        [--iap-run runs/2026-11-08_baseline_v6_local] [--ephishllm-run runs/2026-11-25_external_test/ephishllm] \\
        [--phishfuzzer-run runs/2026-12-01_external_test/phishfuzzer] [--seeds 5] [--resamples 1000]

Mọi phép kiểm (hash artifact IAP, danh sách feature, bản đồ nhóm, ma trận nhầm lẫn chưa hoán vị so với
evaluation_results.csv, hash scores.csv.gz/results.csv của 3a/3b, mỗi arm biến thể so với ô results.csv) chạy trước
khi ghi bất kỳ file nào (exit 2). Chỉ ghi vào thư mục --output mới hoặc rỗng, không chạy tiếp.

Hoán vị đo mức một model cố định dựa vào thông tin của nhóm, không phải giá trị của nhóm khi train lại (drop-group)
và không phải quan hệ nhân quả; các nhóm tương quan (ví dụ url và html) có thể che nhau.
"""
import argparse
import hashlib
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import block_ablation as ba
import dataset_ablation as da
import distilbert_external as dx
import ephishgen_iap as iap
import external_test as et
import phishfuzzer_test as pf

BASE_DIR = Path(__file__).resolve().parent
KIND = 'group_importance'
VERSION = 1
CONFIG = 'run_config.json'
DEFAULT_IAP_RUN = et.DEFAULT_IAP_RUN
DEFAULT_EPHISHLLM_RUN = dx.DEFAULT_EPHISHLLM_RUN
DEFAULT_PHISHFUZZER_RUN = dx.DEFAULT_PHISHFUZZER_RUN
# Script này và mọi module của dự án mà nó import (distilbert_external.CODE_FILES đã gồm các import gián tiếp).
CODE_FILES = ('group_importance.py',) + tuple(dx.CODE_FILES)
CLASSIFIERS = ('MLP', 'XGBoost')
DEFAULT_SEEDS = 5  # seed hoán vị 0..4
METRICS = ba.PAIRED_METRICS  # ROC-AUC, Average-Precision, Recall, FPR
VARIANT_METRICS = ('ROC-AUC', 'Recall', 'FPR')
CHECKED_OUTPUTS = ('scores.csv.gz', 'results.csv')
EXTERNAL_MODEL = 'MLP'
DETECTORS = (('IAP', 'IAP MLP'), ('EPhishGen', 'E-PhishGen MLP'))
OUTPUT_FILES = ('groups.csv', 'permutation_overall.csv', 'permutation_by_source.csv', 'variant_contrasts.csv')
SOURCE_LEVELS = ('dataset_group', 'source')

DOC2VEC = 'doc2vec'
ENGINEERED_ALL = 'engineered_all'
ENGINEERED_GROUPS = ('content', 'url', 'header', 'html', 'attachment')
GROUP_ORDER = (DOC2VEC,) + ENGINEERED_GROUPS + (ENGINEERED_ALL,)
EXPECTED_SIZES = {'content': 13, 'url': 24, 'header': 26, 'html': 41, 'attachment': 30}
# 52 cột của preprocess.FEATURE_NAMES theo Design Notes của spec.
FEATURE_GROUPS = {
    'content': ('char_length', 'word_count', 'uppercase_word_ratio', 'exclamation_count', 'exclamation_in_subject',
                'money_symbol_count', 'digit_ratio', 'subject_is_reply_or_fwd', 'urgency_keyword_count',
                'sensitive_info_keyword_count', 'brand_keyword_count', 'generic_greeting',
                'reward_scam_keyword_count'),
    'url': ('num_urls', 'num_unique_domains', 'num_ip_urls', 'num_shortened_urls', 'num_at_symbol_urls',
            'num_https_urls', 'num_http_urls', 'num_suspicious_tld_urls', 'avg_url_length', 'max_url_length'),
    'header': ('from_domain_is_freemail', 'reply_to_differs_from_sender', 'display_name_brand_freemail_mismatch',
               'num_recipients', 'from_display_name_length'),
    'html': ('num_anchor_href_mismatch', 'has_form_tag', 'has_script_tag', 'has_hidden_elements', 'is_image_only'),
    'attachment': ('num_attachments', 'has_executable_attachment', 'has_macro_attachment', 'has_archive_attachment',
                   'has_double_extension_attachment', 'attachment_suspicious_count',
                   'attachment_incomplete_scan_count', 'attachment_type_mismatch_count',
                   'attachment_disguised_executable_count', 'attachment_bidi_filename_count',
                   'attachment_embedded_executable_count', 'attachment_office_active_content_count',
                   'attachment_office_external_target_count', 'attachment_pdf_active_content_count',
                   'attachment_script_content_count', 'attachment_encrypted_archive_count',
                   'attachment_archive_limit_count', 'attachment_scan_error_count',
                   'attachment_disguised_active_count'),
}
# Các nhóm BASELINE_EXTRA_FEATURES của preprocess vào nguyên khối (header gồm cả các cột mime_* của nó).
EXTRA_GROUPS = {'_link_features': 'url', '_message_security': 'header', '_html_features': 'html',
                '_attachment_payload': 'attachment'}
CONSTANT_NOTE = ('group constant on the test split: the permutation leaves every value unchanged, so delta is '
                 'exactly 0')
CAVEATS = [
    'Permutation importance measures how much the fixed, frozen classifier relies on the joint information of a '
    'feature group on the v6 test split. It is not the value of the group under retraining (drop-group ablation) '
    'and not a causal effect.',
    'Columns are permuted in the scaled matrix data_X_test.npy, so each column keeps its marginal distribution; '
    'a group\'s columns are shuffled jointly with one row permutation per seed (np.random.default_rng(seed)'
    '.permutation, shared by every group and classifier). Correlated groups (e.g. url and html, or doc2vec and '
    'content) can mask each other: permuting one leaves the other\'s copy of the information intact.',
    'Thresholds are the run_manifest validation thresholds; no threshold is re-selected after permutation.',
    'The permutation draws donor rows from the whole test split (65,350 legitimate vs 13,048 phishing rows in v6), '
    'so a phishing row mostly receives the group values of a legitimate row and a legitimate row mostly those of '
    'another legitimate row; this asymmetry shapes delta recall versus delta FPR.',
    'Cluster bootstrap over test _group with the same resample weights for the original and every permuted arm; '
    'each resample averages the delta over the same seeds. Per-source intervals restrict the same weights to the '
    'source rows; resamples without any row of a source are skipped (Valid-resamples).',
    'Variant contrasts reuse the stored 3a/3b scores (no rescoring); each arm is checked against its results.csv '
    'cell. 3a resamples rows; 3b resamples Original_ID clusters on Phishing and Valid rows only. No '
    'multiple-comparison correction.',
    'In-distribution evidence for part (a); the 3a/3b caveats (header-less or synthetic emails, IAP hash-seed '
    'dependence, E-PhishGen refit) apply to part (b). Do not put these numbers in a table with numbers copied '
    'from a paper.',
]


class Refused(RuntimeError):
    """Từ chối chạy (exit 2): đầu vào không khớp hash, danh sách feature/bản đồ nhóm sai, baseline không khớp,
    thư mục output không rỗng. Không file nào được ghi."""


REFUSALS = (Refused, iap.ConfigMismatch, dx.Refused)
file_sha256 = dx.file_sha256
load_json = dx.load_json
save_json = dx.save_json
save_csv = dx.save_csv


def code_hashes():
    return {name: file_sha256(BASE_DIR / name) for name in CODE_FILES}


def library_versions():
    import scipy
    import sklearn
    import xgboost
    return {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'xgboost': xgboost.__version__}


def git_commit():
    """Chỉ commit đang checkout (git status trên repo này mất vài giây; hash code đã ghi đủ)."""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE_DIR, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:  # không có git: chỉ mất thông tin
        return None


# ---------------------------------------------------------------------------------------------------------------
# Bản đồ nhóm
# ---------------------------------------------------------------------------------------------------------------

def group_map(feature_names, doc2vec_dim, feature_groups=None, extra_features=None):
    """(groups.csv, {nhóm: chỉ số cột}) cho X = Doc2Vec ⊕ feature kỹ thuật. Mỗi cột kỹ thuật thuộc đúng một nhóm;
    cột chưa gán, gán hai lần, tên trùng trong danh sách, tên đã gán mà run không có hoặc kích thước nhóm khác spec
    thì từ chối."""
    if feature_groups is None:
        feature_groups = FEATURE_GROUPS
    if extra_features is None:
        import preprocess
        extra_features = preprocess.BASELINE_EXTRA_FEATURES
    assigned = {}

    def assign(name, group):
        if name in assigned:
            raise Refused(f'feature {name!r} is assigned to both {assigned[name]!r} and {group!r}')
        assigned[name] = group

    for group, names in feature_groups.items():
        if group not in ENGINEERED_GROUPS:
            raise Refused(f'unknown feature group {group!r}')
        for name in names:
            assign(name, group)
    for extra, names in extra_features:
        if extra not in EXTRA_GROUPS:
            raise Refused(f'preprocess extra feature group {extra!r} has no group assignment')
        for name in names:
            assign(name, EXTRA_GROUPS[extra])
    names = list(feature_names)
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise Refused(f'feature_names lists {duplicated} more than once')
    unmapped = [n for n in names if n not in assigned]
    if unmapped:
        raise Refused(f'feature column(s) {unmapped} belong to no group')
    absent = sorted(set(assigned) - set(names))
    if absent:
        raise Refused(f'grouped feature(s) {absent} are not columns of the run')
    sizes = {g: sum(1 for n in names if assigned[n] == g) for g in ENGINEERED_GROUPS}
    if sizes != EXPECTED_SIZES:
        raise Refused(f'feature group sizes {sizes} differ from the spec {EXPECTED_SIZES}')
    dim = int(doc2vec_dim)
    rows = [{'Column': i, 'Feature': f'doc2vec_{i}', 'Group': DOC2VEC, 'Union': None} for i in range(dim)]
    rows += [{'Column': dim + j, 'Feature': name, 'Group': assigned[name], 'Union': ENGINEERED_ALL}
             for j, name in enumerate(names)]
    frame = pd.DataFrame(rows)
    groups = {DOC2VEC: np.arange(dim)}
    for group in ENGINEERED_GROUPS:
        groups[group] = frame.Column[frame.Group == group].to_numpy()
    groups[ENGINEERED_ALL] = np.arange(dim, dim + len(names))
    return frame, groups


# ---------------------------------------------------------------------------------------------------------------
# Hoán vị
# ---------------------------------------------------------------------------------------------------------------

def permutation_indices(n, seed):
    """Một hoán vị dòng cho mỗi seed, dùng chung cho mọi nhóm và mọi classifier."""
    return np.random.default_rng(seed).permutation(n)


def permute_columns(X, columns, order):
    """Bản sao của X trong đó các cột của nhóm được xáo đồng thời: dòng i nhận khối cột của dòng order[i]."""
    out = np.array(X, copy=True)
    out[:, columns] = X[np.ix_(order, columns)]
    return out


def is_constant(X, columns):
    block = np.asarray(X[:, columns])
    return bool(block.size == 0 or (block == block[:1]).all())


def score_permutations(model, X, groups, seeds, scorer=None, base=None):
    """{'base': điểm gốc, 'permuted': {(nhóm, seed): điểm}, 'constant': {nhóm: bool}}. base: điểm gốc đã tính
    (đã kiểm ma trận nhầm lẫn), None thì chấm X. Nhóm hằng trên test dùng lại đúng mảng điểm gốc (hoán vị không đổi
    giá trị nào)."""
    if scorer is None:
        from evaluate import positive_scores as scorer
    if base is None:
        base = scorer(model, X)
    orders = {seed: permutation_indices(len(X), seed) for seed in seeds}
    permuted, constant = {}, {}
    for group, columns in groups.items():
        constant[group] = is_constant(X, columns)
        for seed in seeds:
            permuted[(group, seed)] = base if constant[group] else scorer(model, permute_columns(X, columns,
                                                                                                orders[seed]))
    return {'base': base, 'permuted': permuted, 'constant': constant}


def _interval(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float('nan'), float('nan'), 0
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(len(finite))


def _excludes_zero(low, high):
    return bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0))


def _spread(deltas):
    deltas = np.asarray(deltas, dtype=float)
    return {'Delta-seed-min': float(deltas.min()), 'Delta-seed-max': float(deltas.max()),
            'Delta-seed-sd': float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0}


def source_cells(levels, y):
    """Mỗi mức nguồn: (mã ô của từng dòng, danh sách (nguồn, lớp)). Ô = nguồn × lớp: lớp 1 cho recall, lớp 0 cho
    FPR (mỗi nguồn của v6 chỉ có một lớp)."""
    out = {}
    y = np.asarray(y, dtype=int)
    for level, values in levels.items():
        keys = pd.Series([f'{v}\x00{c}' for v, c in zip(values, y)])
        codes, uniques = pd.factorize(keys, sort=True)
        cells = [(u.split('\x00')[0], int(u.split('\x00')[1])) for u in uniques]
        out[level] = (codes, cells)
    return out


def permutation_tables(y, units, levels, arms, groups, seeds, resamples=ba.BOOTSTRAP_RESAMPLES,
                       seed=ba.BOOTSTRAP_SEED):
    """(permutation_overall, permutation_by_source). arms: {classifier: (ngưỡng, kết quả score_permutations)};
    groups: {nhóm: cột}; levels: {mức: nhãn nguồn từng dòng}. Điểm ước lượng tính trên toàn test (sklearn qua
    evaluate.classification_metrics); khoảng 95% từ bootstrap cụm theo units, cùng trọng số cho arm gốc và mọi arm
    hoán vị, mỗi lần bốc lấy trung bình Δ qua các seed."""
    from evaluate import classification_metrics
    y = np.asarray(y, dtype=int)
    seeds = list(seeds)
    codes, uniques = pd.factorize(pd.Series(units))
    clusters = len(uniques)
    cells = source_cells(levels, y)
    cell_counts = {level: np.bincount(c, minlength=len(names)) for level, (c, names) in cells.items()}
    cell_clusters = {level: pd.Series(codes).groupby(c).nunique().reindex(range(len(names))).to_numpy()
                     for level, (c, names) in cells.items()}

    def cell_rates(level, flagged, weights):
        c, names = cells[level]
        numerator = np.bincount(c, weights=weights * flagged, minlength=len(names))
        denominator = np.bincount(c, weights=weights, minlength=len(names))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1), np.nan)

    prepared = {}
    for classifier, (threshold, result) in arms.items():
        base = result['base']
        entry = {'threshold': float(threshold), 'base_arm': ba.WeightedArm(y, base, threshold),
                 'base_flag': (base >= threshold).astype(np.float64), 'arms': {}, 'flags': {}}
        for group in groups:
            for s in seeds:
                scores = result['permuted'][(group, s)]
                if scores is base:  # nhóm hằng: Δ đúng bằng 0, không cần tính lại
                    continue
                entry['arms'][(group, s)] = ba.WeightedArm(y, scores, threshold)
                entry['flags'][(group, s)] = (scores >= threshold).astype(np.float64)
        prepared[classifier] = entry

    rng = np.random.default_rng(seed)
    overall_draws = {(c, g): {m: np.zeros(resamples) for m in METRICS} for c in arms for g in groups}
    source_draws = {(c, g, level): np.zeros((resamples, len(cells[level][1])))
                    for c in arms for g in groups for level in levels}
    for index in range(resamples):
        weights = ba.cluster_weights(codes, clusters, rng).astype(np.float64)
        for classifier, entry in prepared.items():
            base_metrics = entry['base_arm'].metrics(weights)
            base_rates = {level: cell_rates(level, entry['base_flag'], weights) for level in levels}
            for group in groups:
                sums = {m: 0.0 for m in METRICS}
                rate_sums = {level: np.zeros(len(cells[level][1])) for level in levels}
                for s in seeds:
                    if (group, s) not in entry['arms']:  # nhóm hằng: Δ = 0
                        continue
                    values = entry['arms'][(group, s)].metrics(weights)
                    for m in METRICS:
                        sums[m] += values[m] - base_metrics[m]
                    for level in levels:
                        rate_sums[level] += cell_rates(level, entry['flags'][(group, s)], weights) - base_rates[level]
                for m in METRICS:
                    overall_draws[(classifier, group)][m][index] = sums[m] / len(seeds)
                for level in levels:
                    value = rate_sums[level] / len(seeds)
                    value[~np.isfinite(base_rates[level])] = np.nan  # lần bốc không có dòng nào của nguồn
                    source_draws[(classifier, group, level)][index] = value

    overall, by_source = [], []
    for classifier, (threshold, result) in arms.items():
        base = result['base']
        full_base = classification_metrics(y, base, threshold)
        full_perm = {(g, s): classification_metrics(y, result['permuted'][(g, s)], threshold)
                     for g in groups for s in seeds}
        flags_base = (base >= threshold).astype(np.float64)
        for group, columns in groups.items():
            constant = bool(result['constant'][group])
            note = CONSTANT_NOTE if constant else None
            for metric in METRICS:
                deltas = [full_perm[(group, s)][metric] - full_base[metric] for s in seeds]
                low, high, valid = _interval(overall_draws[(classifier, group)][metric])
                overall.append({'Classifier': classifier, 'Group': group, 'Columns': int(len(columns)),
                                'Metric': metric, 'Original': full_base[metric],
                                'Permuted': float(np.mean([full_perm[(group, s)][metric] for s in seeds])),
                                'Delta': float(np.mean(deltas)), 'CI-low': low, 'CI-high': high,
                                'CI_excludes_0': _excludes_zero(low, high), **_spread(deltas),
                                'Seeds': ' '.join(str(s) for s in seeds), 'Threshold': float(threshold),
                                'Bootstrap-resamples': resamples, 'Bootstrap-seed': seed, 'Clusters': clusters,
                                'Valid-resamples': valid, 'Constant_on_test': constant, 'Note': note})
            for level in levels:
                c, names = cells[level]
                base_rates = cell_rates(level, flags_base, ones_like(y))
                per_seed = np.stack([cell_rates(level, (result['permuted'][(group, s)] >= threshold)
                                                .astype(np.float64), ones_like(y)) for s in seeds])
                deltas = per_seed - base_rates
                draws = source_draws[(classifier, group, level)]
                for j, (name, cls) in enumerate(names):
                    low, high, valid = _interval(draws[:, j])
                    by_source.append({'Classifier': classifier, 'Group': group, 'Level': level, 'Source': name,
                                      'Class': cls, 'Metric': 'Recall' if cls == 1 else 'FPR',
                                      'n': int(cell_counts[level][j]), 'Clusters': int(cell_clusters[level][j]),
                                      'Original': float(base_rates[j]), 'Permuted': float(per_seed[:, j].mean()),
                                      'Delta': float(deltas[:, j].mean()), 'CI-low': low, 'CI-high': high,
                                      'CI_excludes_0': _excludes_zero(low, high), **_spread(deltas[:, j]),
                                      'Seeds': ' '.join(str(s) for s in seeds), 'Threshold': float(threshold),
                                      'Bootstrap-resamples': resamples, 'Bootstrap-seed': seed,
                                      'Valid-resamples': valid, 'Constant_on_test': constant, 'Note': note})
    return pd.DataFrame(overall), pd.DataFrame(by_source)


def ones_like(y):
    return np.ones(len(y), dtype=np.float64)


# ---------------------------------------------------------------------------------------------------------------
# Tương phản biến thể 3a/3b
# ---------------------------------------------------------------------------------------------------------------

class EphishllmSpec:
    name = 'ephishllm'
    data = dx.EphishllmData
    axis = 'placeholder'
    variants = et.VARIANTS
    primary = et.PRIMARY_VARIANT
    row_column = 'row'
    label_column = 'type'
    columns = ['row', 'type', 'Language', 'Slice', 'placeholder', 'header']
    dtypes = {'Language': str, 'Slice': str, 'placeholder': str, 'header': str}

    @staticmethod
    def cell(variant, name):
        return {'placeholder': variant[0], 'header': variant[1], 'Slice': name}


class PhishfuzzerSpec:
    name = 'phishfuzzer'
    data = dx.PhishfuzzerData
    axis = 'url'
    variants = pf.VARIANTS
    primary = pf.PRIMARY_VARIANT
    row_column = 'No.'
    label_column = 'Type'
    columns = ['No.', 'kind', 'Original_ID', 'Type', 'seed_family', 'Lang', 'Entity_Type', 'Length_Type', 'url',
               'header']
    dtypes = {'kind': str, 'Type': str, 'seed_family': str, 'Lang': str, 'Entity_Type': str, 'Length_Type': str,
              'url': str, 'header': str}

    @staticmethod
    def cell(variant, name):
        return {'url': variant[0], 'header': variant[1], 'Slice': name, 'Subslice': 'all', 'Language': 'all'}


DATASETS = (EphishllmSpec, PhishfuzzerSpec)


# Gần như chép từ distilbert_external.check_external_run; khác ở chỗ chỉ kiểm hash scores.csv.gz/results.csv (không
# emails.zip/rows.csv) và trả về ngưỡng theo detector.
def check_external_run(run, spec):
    """Run 3a/3b hoàn tất, đúng tập, MLP là model chính của cả hai detector, scores.csv.gz và results.csv khớp
    outputs_sha256 của manifest (sai thì nêu tên file). Trả về bản ghi cho run_config."""
    run = Path(run)
    path = run / 'manifest.json'
    if not path.exists():
        raise Refused(f'{path} is missing: not a {spec.name} external-test run')
    manifest = load_json(path)
    if manifest.get('status') != 'complete':
        raise Refused(f'{path} does not say status complete')
    if (manifest.get('config') or {}).get('dataset') != spec.name:
        raise Refused(f'{path} belongs to dataset {(manifest.get("config") or {}).get("dataset")!r}, '
                      f'expected {spec.name!r}')
    outputs = manifest.get('outputs_sha256') or {}
    for name in CHECKED_OUTPUTS:
        file = run / name
        if outputs.get(name) is None or not file.exists() or file_sha256(file) != outputs[name]:
            raise Refused(f'{file} does not match the hash recorded in {path}')
    primary = manifest.get('primary_models') or {}
    if any(primary.get(detector) != EXTERNAL_MODEL for detector, _ in DETECTORS):
        raise Refused(f'{path}: primary models {primary} are not MLP for both detectors')
    try:
        thresholds = {detector: float(manifest['thresholds'][detector][EXTERNAL_MODEL]) for detector, _ in DETECTORS}
    except (KeyError, TypeError, ValueError):
        raise Refused(f'{path} lacks MLP thresholds for both detectors') from None
    return {'path': run.as_posix(), 'manifest_sha256': file_sha256(path),
            'outputs_sha256': {name: outputs[name] for name in CHECKED_OUTPUTS},
            'thresholds': thresholds, 'primary_models': {d: primary[d] for d, _ in DETECTORS},
            'primary_variant': list(spec.primary)}


def load_variant_arms(run, spec, thresholds):
    """Đọc scores.csv.gz, tách theo biến thể (cùng thứ tự dòng), tạo các lát bằng distilbert_external.paired_slices
    và kiểm mỗi arm (detector × biến thể × lát) bằng distilbert_external.check_cell so với ô results.csv. Trả về
    [{slice, mask-applied y, units, arms {(detector, variant): điểm}}]."""
    run = Path(run)
    score_columns = [f'{d}:{EXTERNAL_MODEL}' for d, _ in DETECTORS]
    scores = pd.read_csv(run / 'scores.csv.gz', usecols=spec.columns + score_columns, dtype=spec.dtypes,
                         keep_default_na=False, float_precision='round_trip')
    results = pd.read_csv(run / 'results.csv', float_precision='round_trip')
    for detector, _ in DETECTORS:
        rows = results[(results.Detector == detector) & (results.Model == EXTERNAL_MODEL)]
        if not len(rows) or not (rows.threshold.to_numpy(dtype=float) == thresholds[detector]).all():
            raise Refused(f'{run}/results.csv {detector} {EXTERNAL_MODEL} threshold differs from its manifest')
    parts = {}
    for variant in spec.variants:
        part = scores[(scores[spec.axis] == variant[0]) & (scores.header == variant[1])]
        part = part.sort_values(spec.row_column, kind='mergesort').reset_index(drop=True)
        if not len(part) or part[spec.row_column].duplicated().any():
            raise Refused(f'{run}/scores.csv.gz has no rows or duplicate rows for variant {variant}')
        for column in score_columns:
            values = pd.to_numeric(part[column], errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise Refused(f'{run}/scores.csv.gz has non-finite {column} scores for variant {variant}')
            part[column] = values
        parts[variant] = part
    primary = parts[spec.primary]
    slices = spec.data.paired_slices(primary)
    for variant, part in parts.items():
        if not np.array_equal(part[spec.row_column].to_numpy(), primary[spec.row_column].to_numpy()) or \
                not (part[spec.label_column].astype(str).to_numpy() ==
                     primary[spec.label_column].astype(str).to_numpy()).all():
            raise Refused(f'{run}/scores.csv.gz: rows or labels of variant {variant} are not aligned with the '
                          f'primary variant {spec.primary}')
        for (name, mask, y, units), (_, mask_v, y_v, units_v) in zip(slices, spec.data.paired_slices(part)):
            if not (np.array_equal(mask, mask_v) and np.array_equal(y, y_v) and np.array_equal(units, units_v)):
                raise Refused(f'{run}/scores.csv.gz: slice {name} of variant {variant} differs from the primary')
    out = []
    for name, mask, y, units in slices:
        arms = {}
        for detector, _ in DETECTORS:
            for variant, part in parts.items():
                values = part[f'{detector}:{EXTERNAL_MODEL}'].to_numpy(dtype=float)[mask]
                dx.check_cell(results, detector, EXTERNAL_MODEL, spec.cell(variant, name), y, values,
                              thresholds[detector], f'{run}/results.csv')
                arms[(detector, variant)] = values
        out.append({'slice': name, 'y': np.asarray(y, dtype=int), 'units': np.asarray(units), 'arms': arms})
    return out


def variant_contrasts(spec, slices, thresholds, resamples=ba.BOOTSTRAP_RESAMPLES, seed=ba.BOOTSTRAP_SEED):
    """Mỗi biến thể không chính − biến thể chính cho ROC-AUC, recall, FPR ở ngưỡng manifest; khoảng 95% từ bootstrap
    cặp theo đơn vị của lát (cùng các lần bốc cho mọi detector và biến thể của lát, rng mới seed cho mỗi lát)."""
    from evaluate import classification_metrics
    rows = []
    for item in slices:
        y, arms = item['y'], item['arms']
        codes, uniques = pd.factorize(pd.Series(item['units']))
        clusters = len(uniques)
        weighted = {key: ba.WeightedArm(y, scores, thresholds[key[0]]) for key, scores in arms.items()}
        draws = {key: {m: np.empty(resamples) for m in VARIANT_METRICS} for key in arms}
        rng = np.random.default_rng(seed)
        for index in range(resamples):
            weights = ba.cluster_weights(codes, clusters, rng)
            for key, arm in weighted.items():
                values = arm.metrics(weights)
                for m in VARIANT_METRICS:
                    draws[key][m][index] = values[m]
        full = {key: classification_metrics(y, scores, thresholds[key[0]]) for key, scores in arms.items()}
        for detector, label in DETECTORS:
            primary_key = (detector, spec.primary)
            for variant in spec.variants:
                if variant == spec.primary:
                    continue
                key = (detector, variant)
                for metric in VARIANT_METRICS:
                    low, high, valid = _interval(draws[key][metric] - draws[primary_key][metric])
                    rows.append({'Dataset': spec.name, 'Detector': label, 'Model': EXTERNAL_MODEL,
                                 'Variant': f'{variant[0]}+{variant[1]}', spec.axis: variant[0],
                                 'header': variant[1], 'Primary': f'{spec.primary[0]}+{spec.primary[1]}',
                                 'Slice': item['slice'], 'Unit': spec.data.unit, 'n': int(len(y)),
                                 'n_legitimate': int((y == 0).sum()), 'n_phishing': int((y == 1).sum()),
                                 'Clusters': clusters, 'Metric': metric,
                                 'Primary-value': full[primary_key][metric], 'Variant-value': full[key][metric],
                                 'Delta': full[key][metric] - full[primary_key][metric], 'CI-low': low,
                                 'CI-high': high, 'CI_excludes_0': _excludes_zero(low, high),
                                 'Scores_identical': bool(np.array_equal(arms[key], arms[primary_key])),
                                 'Threshold': thresholds[detector], 'Bootstrap-resamples': resamples,
                                 'Bootstrap-seed': seed, 'Valid-resamples': valid})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Kiểm đầu vào IAP
# ---------------------------------------------------------------------------------------------------------------

def load_iap(iap_run):
    """et.check_iap_static (hash artifact, chữ ký tiền xử lý, feature_names = BASELINE_FEATURE_NAMES), bản đồ nhóm,
    X/y/metadata test thẳng hàng, mọi Source có nhóm dataset. Trả về (manifest, groups.csv, nhóm, X, y, meta)."""
    iap_run = Path(iap_run)
    manifest = et.check_iap_static(iap_run)
    missing = [c for c in CLASSIFIERS if c not in manifest['models']]
    if missing:
        raise Refused(f'{et.iap_manifest_path(iap_run)} has no model(s) {missing}')
    if not (iap_run / 'evaluation_results.csv').exists():
        raise Refused(f'{iap_run / "evaluation_results.csv"} is missing')
    settings = manifest['settings']
    frame, groups = group_map(settings['feature_names'], settings['doc2vec_dim'])
    X = np.load(iap_run / 'data_X_test.npy', allow_pickle=False)
    y = np.load(iap_run / 'data_y_test.npy', allow_pickle=False)
    meta = pd.read_csv(iap_run / 'test_metadata.csv', usecols=['RecordId', 'Source', 'Class', '_group'],
                       dtype={'Source': str, 'RecordId': str}, keep_default_na=False)
    if len(X) != len(y) or len(meta) != len(y):
        raise Refused(f'{iap_run}: data_X_test ({len(X)}), data_y_test ({len(y)}) and test_metadata.csv '
                      f'({len(meta)}) differ in length')
    if not np.array_equal(meta.Class.to_numpy(dtype=int), np.asarray(y, dtype=int)):
        raise Refused(f'{iap_run}/test_metadata.csv Class differs from data_y_test.npy')
    if not set(np.unique(y)) <= {0, 1} or len(np.unique(y)) != 2:
        raise Refused(f'{iap_run}/data_y_test.npy does not hold both labels 0 and 1')
    try:
        meta['DatasetGroup'] = [da.dataset_group(s) for s in meta.Source]
    except ValueError as exc:
        raise Refused(f'{iap_run}/test_metadata.csv: {exc}') from None
    return manifest, frame, groups, X, y, meta


def check_confusion(iap_run, manifest, X, y):
    """Điểm chưa hoán vị của MLP và XGBoost ở ngưỡng manifest phải cho đúng TN/FP/FN/TP của evaluation_results.csv.
    Trả về {classifier: (model, ngưỡng, điểm gốc, ma trận)}."""
    from evaluate import classification_metrics, positive_scores
    stored = pd.read_csv(Path(iap_run) / 'evaluation_results.csv')
    thresholds = et.read_iap_thresholds(manifest)
    out = {}
    for name in CLASSIFIERS:
        model = et.load_iap_model(iap_run, manifest['models'][name])
        scores = positive_scores(model, X)
        metrics = classification_metrics(y, scores, thresholds[name])
        confusion = {k: int(metrics[k]) for k in ('TN', 'FP', 'FN', 'TP')}
        expected = stored[stored.Model == name]
        if len(expected) != 1:
            raise Refused(f'{iap_run}/evaluation_results.csv has no single {name} row')
        expected = {k: int(expected[k].iat[0]) for k in ('TN', 'FP', 'FN', 'TP')}
        if confusion != expected:
            raise Refused(f'{name} on data_X_test at its manifest threshold gives {confusion}, but '
                          f'{iap_run}/evaluation_results.csv records {expected}')
        print(f'  {name}: TN/FP/FN/TP {list(confusion.values())} match evaluation_results.csv', flush=True)
        out[name] = (model, thresholds[name], scores, confusion)
    return out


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
# Điều phối
# ---------------------------------------------------------------------------------------------------------------

def run(output, iap_run=DEFAULT_IAP_RUN, ephishllm_run=DEFAULT_EPHISHLLM_RUN, phishfuzzer_run=DEFAULT_PHISHFUZZER_RUN,
        seeds=DEFAULT_SEEDS, resamples=ba.BOOTSTRAP_RESAMPLES, bootstrap_seed=ba.BOOTSTRAP_SEED):
    """Chạy toàn bộ. Trả về mã thoát: 0 xong, 2 từ chối (không ghi gì)."""
    started = time.time()
    output = Path(output)
    external_runs = {EphishllmSpec.name: Path(ephishllm_run), PhishfuzzerSpec.name: Path(phishfuzzer_run)}
    seed_list = list(range(int(seeds)))
    claimed = False
    try:
        if not seed_list or int(resamples) < 1:
            raise Refused('--seeds and --resamples must be >= 1')
        check_output(output, (iap_run, *external_runs.values()))
        print(f'Checking IAP run {iap_run}', flush=True)
        manifest, groups_frame, groups, X, y, meta = load_iap(iap_run)
        externals = {spec.name: check_external_run(external_runs[spec.name], spec) for spec in DATASETS}
        print('Unpermuted confusion check', flush=True)
        models = check_confusion(iap_run, manifest, X, y)
        print('Variant arms against results.csv', flush=True)
        variant_slices = {spec.name: load_variant_arms(external_runs[spec.name], spec,
                                                       externals[spec.name]['thresholds']) for spec in DATASETS}
        constant = {g: is_constant(X, cols) for g, cols in groups.items()}
        config = {
            'kind': KIND, 'version': VERSION,
            'iap_run': {'path': Path(iap_run).as_posix(), **et.iap_pins(iap_run),
                        'selected_model': manifest['selected_model'],
                        'classifiers': {c: {'file': manifest['models'][c]['file'], 'threshold': models[c][1],
                                            'confusion': models[c][3]} for c in CLASSIFIERS},
                        'test_rows': int(len(y)), 'test_clusters': int(meta._group.nunique())},
            'groups': {g: {'columns': [int(c) for c in cols], 'constant_on_test': constant[g]}
                       for g, cols in groups.items()},
            'feature_groups_sha256': file_sha256_text(groups_frame.to_csv(index=False)),
            'permutation': {'seeds': seed_list, 'rule': 'np.random.default_rng(seed).permutation(n_test), one row '
                            'permutation per seed shared by every group and classifier; a group\'s columns are '
                            'shuffled jointly in the scaled data_X_test matrix'},
            'bootstrap': {'resamples': int(resamples), 'seed': int(bootstrap_seed),
                          'permutation_unit': 'test _group cluster',
                          'permutation_metrics': list(METRICS), 'variant_metrics': list(VARIANT_METRICS),
                          'ephishllm': {'slices': [s['slice'] for s in variant_slices['ephishllm']], 'unit': 'row'},
                          'phishfuzzer': {'slices': [s['slice'] for s in variant_slices['phishfuzzer']],
                                          'unit': 'Original_ID cluster', 'rows': 'Phishing and Valid only'}},
            'external_runs': externals,
            'code_sha256': code_hashes(), 'libraries': library_versions(),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED')}
        output.mkdir(parents=True, exist_ok=True)
        claimed = True
        save_json(output / CONFIG, {'config': config, 'status': 'running', 'created': time.ctime(),
                                    'git_commit': git_commit(), 'caveats': CAVEATS})
        save_csv(output / 'groups.csv', groups_frame)

        print(f'Part (a): {len(groups)} groups x {len(seed_list)} seeds x {len(CLASSIFIERS)} classifiers', flush=True)
        arms = {}
        for name in CLASSIFIERS:
            model, threshold, base, _ = models[name]
            t0 = time.time()
            result = score_permutations(model, X, groups, seed_list, base=base)
            arms[name] = (threshold, result)
            print(f'  {name}: permuted scoring {time.time() - t0:.1f} s', flush=True)
        t0 = time.time()
        levels = {'dataset_group': meta.DatasetGroup.to_numpy(), 'source': meta.Source.to_numpy()}
        overall, by_source = permutation_tables(y, meta._group.to_numpy(), levels, arms, groups, seed_list,
                                                int(resamples), int(bootstrap_seed))
        print(f'  bootstrap {time.time() - t0:.1f} s', flush=True)
        save_csv(output / 'permutation_overall.csv', overall)
        save_csv(output / 'permutation_by_source.csv', by_source)

        print('Part (b): variant contrasts', flush=True)
        contrasts = pd.concat([variant_contrasts(spec, variant_slices[spec.name], externals[spec.name]['thresholds'],
                                                 int(resamples), int(bootstrap_seed)) for spec in DATASETS],
                              ignore_index=True)
        save_csv(output / 'variant_contrasts.csv', contrasts)
        code_now = code_hashes()
        state = load_json(output / CONFIG)
        state.update({'status': 'complete', 'finished': time.ctime(),
                      'seconds': round(time.time() - started, 1),
                      'outputs_sha256': {name: file_sha256(output / name) for name in OUTPUT_FILES},
                      'code_changed_during_run': sorted(f for f, h in code_now.items()
                                                        if h != config['code_sha256'][f])})
        save_json(output / CONFIG, state)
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


def file_sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):  # console/pipe Windows mặc định cp1252, log có tiếng Việt
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Độ quan trọng hoán vị theo nhóm feature của IAP trên test v6 và '
                                                 'tương phản cặp giữa các biến thể 3a/3b (xem README).')
    parser.add_argument('--output', type=Path, required=True, help='Thư mục mới runs/<YYYY-MM-DD>_group_importance')
    parser.add_argument('--iap-run', type=Path, default=DEFAULT_IAP_RUN, help='Run IAP (chỉ đọc)')
    parser.add_argument('--ephishllm-run', type=Path, default=DEFAULT_EPHISHLLM_RUN, help='Run 3a (chỉ đọc)')
    parser.add_argument('--phishfuzzer-run', type=Path, default=DEFAULT_PHISHFUZZER_RUN, help='Run 3b (chỉ đọc)')
    parser.add_argument('--seeds', type=iap.positive_int, default=DEFAULT_SEEDS,
                        help='Số seed hoán vị (seed 0..N-1), mặc định 5')
    parser.add_argument('--resamples', type=iap.positive_int, default=ba.BOOTSTRAP_RESAMPLES,
                        help='Số lần bốc lại bootstrap, mặc định 1000')
    args = parser.parse_args(argv)
    return run(args.output, args.iap_run, args.ephishllm_run, args.phishfuzzer_run, seeds=args.seeds,
               resamples=args.resamples)


if __name__ == '__main__':
    sys.exit(main())
