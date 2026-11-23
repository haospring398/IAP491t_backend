---
title: 'Replicate the E-PhishGen TF-IDF ML detectors on their own datasets'
type: 'feature'
created: '2026-11-23'
status: 'done'
route: 'dispatch'
review_loop_iteration: 0
baseline_commit: '4c0b15a09851c95ebc304733222f556f4cf5cc5a'
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The benchmark plan uses the E-PhishGen (Pajola et al., ACM AISec '25) TF-IDF × {LR, NB, RF, SVM, MLP} detectors as the main published baseline, but no weights are published and nobody has run the notebooks; before porting them to the IAP split we must show our reimplementation reproduces the paper.

**Approach:** Fetch the authors' preprocessed datasets (mega.nz archive linked in the repo's `Models/readme.md`), reimplement `Models/ML_5seed.ipynb` faithfully as a reusable module, run all 8 datasets × 5 seeds × 5 models with full 8×8 cross-evaluation, and compare mean F1 per cell with the paper's Table 2 (arXiv 2509.01791v2).

**Decisions (human, 2026-11-23):** do 1a before 1b (IAP-split port is deferred in deferred-work.md); use nltk PorterStemmer for now; GPU is available but not needed here; work on branch `feat/benchmark-ephishgen`.

## Boundaries & Constraints

**Always:**
- Follow the notebook exactly: `clean_text` (lowercase, strip `http\S+|www\S+`, keep `[a-z\s]`, drop sklearn ENGLISH_STOP_WORDS, Porter stem), the 6 numeric features, row filters (non-empty str subject and text, drop duplicates on subject+text, keep datasets with both labels, ≥100 rows, ≥20 per class), stratified 70/30 `train_test_split` with seeds [7, 28, 42, 95, 450], the two ColumnTransformer variants (NB: TF-IDF only, norm=None; others: TF-IDF norm l2 + StandardScaler on numerics), the exact `load_models(seed)` hyperparameters including `SVC(kernel="linear")`, and `predict()` (threshold 0.5).
- Recompute clean text and numerics from raw `subject`/`text`; count disagreements with the archive's precomputed columns and record them (do not silently use the precomputed ones).
- Write each run to a new `runs/<YYYY-MM-DD_name>/` (required `--output`); no model pickles, only metrics.
- Verify the archive (mega meta-MAC and pinned SHA-256) before use; extract only `datasets/datasets_ML/*.csv` with sanitized names.
- Vietnamese comments/README; record versions (python, sklearn, numpy, nltk), code and data hashes in the run manifest.

**Never:**
- Copy notebook source verbatim (the repo has no LICENSE): reimplement and cite.
- Touch Dataset/, model/, existing runs, or requirements.txt (byte-identical to upstream; nltk stays an undeclared temporary dependency with a clear error if missing).
- Commit the downloaded data (git-ignored `external/`).
- Treat this as an IAP comparison or mix in IAP data.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Fresh download | no `external/ephishgen/` | zip downloaded, MAC + SHA-256 verified, 8 CSVs extracted | network/API error → exit non-zero, nothing partial left |
| Re-run download | verified zip present | no request sent, extraction idempotent | wrong hash → refuse, ask to delete |
| Full run | 8 CSVs | raw results (trained_on, tested_on, model, seed, acc/prec/rec/F1, TN/FP/FN/TP), mean-F1 8×8 per model, avg drop, paper comparison | dataset failing filters → recorded as skipped, run continues |
| Interrupted run | some (dataset, seed) jobs done | resumes, skipping finished jobs | config/code/data hash mismatch → refuse |
| nltk missing | — | clear message naming the temporary dependency | exit non-zero |

</frozen-after-approval>

## Code Map

- `C:/Users/PC/AppData/Local/Temp/claude/39ecaf5a4f4ad051/cdf77a0c-ba47-4f2e-baeb-2f1d91d8ef99/scratchpad/tools/mega_dl.py` (session scratchpad, not in repo; the already-downloaded verified zip is in the sibling `ephish_data/` folder and may be copied instead of re-downloading) -- working mega public-link downloader (AES-CTR + meta-MAC) already verified on this archive; port its logic.
- Archive facts: `https://mega.nz/file/xQlDBJiJ#iOMXeSlvp5vm4kJYPbEPMs4FSKmRLZUh63jHvcfdPVQ` → `ephishgen_datasets.zip`, 313,890,079 bytes, sha256 `e1c1727fbe5740c68230bb7c379bff3dc53dff02e24f3828f773e565d85a85a1`. `datasets_ML/` holds 8 CSVs with columns index, subject, text, label, 6 numerics, subject_clean, text_clean; row/label counts equal paper Table 1; 0 duplicates; reimplemented clean_text matched precomputed columns on 1,500-row samples of every file. Ignore `datasets_BERT/` and `Caripoti (not processed)/`.
- Name map (file → paper): Al-Subaiey_CEAS→CEAS, Al-Subaiey_Enron→Enron-v1, Al-Subaiey_Ling→Ling-v1, Al-Subaiey_SpamAssassin→SpamAssassin, Champa_Trec→TREC, Chatuat_Enhancing_Phishing_Detection→Chataut, Giri_EnronSpamSubset→Enron-v2, Giri_LingSpam→Ling-v2.
- Upstream reference: github.com/pajola/e-phishGen commit `3ff53fb2ddeb09594b383406315d2ca47464c4e6`.
- `download_malspam.py`, `dataset_ablation.py` -- house style for download scripts, run folders, manifests, resume/lock behavior.
- `.venv`: sklearn 1.9.1, numpy 2.4.6, nltk 3.10.3, cryptography, requests; 16 cores, 15.7 GB RAM.

## Tasks & Acceptance

**Execution:**
- [x] `download_ephishgen.py` -- fetch, verify, extract to `external/ephishgen/datasets_ML/` -- reproducible data provenance.
- [x] `ephishgen_baseline.py` -- clean_text, numeric features, dataset filter, `load_models(seed)`, `build_pipeline(model)` -- shared with the deferred IAP-split port (1b).
- [x] `replicate_ephishgen.py` -- CLI `--data --output [--jobs --datasets --seeds]`; per-(dataset, seed) jobs train 5 models on the train split and score the same-seed test split of every dataset; atomic per-job result files and resume; writes results_raw.csv, f1_matrix_<model>.csv, comparison_to_paper.csv, manifest.json.
- [x] `benchmarks/ephishgen_paper_table2.csv` -- paper Table 2 F1 (model, trained_on, tested_on, f1) for the 5 ML models and DistilBERT, from arXiv v2.
- [x] `tests/test_ephishgen.py` -- offline tests: clean_text/numerics examples, filters, NB vs non-NB pipeline columns, mega decrypt+MAC on a synthetic blob, tiny synthetic end-to-end (2 datasets × 1 seed) output shape, resume skip and mismatch refusal, paper comparison math.
- [x] `.gitignore`, `README.md`, `AGENTS.md` -- ignore `external/`; document commands, deviations, and where results live.

**Acceptance Criteria:**
- Given the verified archive, when `replicate_ephishgen.py` runs with defaults, then results cover 8×8×5 models×5 seeds and comparison_to_paper.csv lists every paper cell with our mean, std, delta, and a flag where |delta| > 0.02 (paper prints 2 decimals).
- Given the comparison, when reporting, then the diagonal mean F1 of MLP and RF is stated next to the paper's 0.977 and 0.978.
- Given root tests, when run, then all previous tests still pass plus the new ones.

## Design Notes

- Cross-evaluation is our interpretation: the published ML notebook only scores the same-dataset test split; we score each trained model on the same-seed 30% test split of every other dataset (the DistilBERT notebook scores other datasets' val splits). State this in README.
- SVC linear on TREC (86k train rows) costs ~25–30 min per seed (measured n^1.75 scaling); parallelize jobs with `--jobs`, keep RAM in mind (RF 300 trees on TREC), schedule TREC first.
- Known unavoidable deviations: sklearn/nltk versions differ from the authors' Colab; record them.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- expected: all pass (QR test may skip).
- `.venv/Scripts/python.exe download_ephishgen.py` -- expected: verified, 8 CSVs.
- `.venv/Scripts/python.exe replicate_ephishgen.py --data external/ephishgen/datasets_ML --output runs/2026-11-23_ephishgen_replication` -- expected: complete outputs; inspect comparison_to_paper.csv.

## Implementation Notes

- 2026-11-24: implemented. The verified zip was installed with `download_ephishgen.py --from-zip` (meta-MAC + SHA-256 checked); the network path was also exercised once into a scratch folder (4.6 min, verified, then deleted). The streaming meta-MAC uses AES-CBC per chunk (last block = CBC-MAC) instead of per-block ECB.
- Extra outputs beyond the spec list: `comparison_avg_drop.csv`, `diagonal_summary.csv`, `run.log`, and `benchmarks/ephishgen_paper_table2_avg_drop.csv` (Average Drop column, which matches diag − mean(off-diagonal) of the printed cells within rounding). Table 2 was extracted programmatically from the arXiv v2 LaTeX source; "Chatuat" is normalized to "Chataut". comparison_to_paper.csv covers the 320 ML cells (DistilBERT cells are kept in the benchmark CSV only).
- Reference run `runs/2026-11-23_ephishgen_replication` (`--jobs 2`; 4 workers exhausted RAM on this machine because each worker holds all cleaned datasets, about 2.2 GB): complete, 1,600 rows; all 8 datasets match Table 1; 0 precomputed-column disagreements; 294/320 cells equal the paper after rounding, 13 flagged (all RF trained on Ling-v1, SpamAssassin or Ling-v2, scored cross-dataset, max |delta| 0.108); diagonal MLP 0.9766 (std 0.0161) vs 0.977, RF 0.9779 (std 0.0107) vs 0.978.
- Root tests: 89 of 90 passed, 1 skipped (QR, zxing-cpp missing); 17 new offline tests in tests/test_ephishgen.py (23 after the 2026-11-24 review patch: default --jobs capped at 2, nltk-dependent tests skip without nltk, plus tests for compare_avg_drop, split sizes, Table 1 match, archive manifest contract, download --from-zip paths and the failed-job path).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Evidence | Route |
|---|-------|---------|---------|----------|-------|
| 1 | edge+blind+gap | default `--jobs` is 4 on 16 cores, which exhausted RAM; AC "runs with defaults" | medium | `default_jobs()` = min(4, cpu//4) = 4; README/AGENTS say 4 workers exhaust 15.7 GB | patch |
| 2 | edge+blind | labels outside {0,1} kept (2) or truncated (0.5) | low | real in `prepare_dataset`, but archive labels are 0/1 and 1b feeds IAP 0/1; fix adds a guard | reject |
| 3 | edge | all datasets skipped → `pd.concat([])` traceback | low | real but needs every dataset to fail filters; loud failure | reject |
| 4 | edge | duplicate `--seeds` duplicate rows | low | user error on a quick-test flag; fix adds normalization | reject |
| 5 | edge | two CSVs mapping to one dataset name | low | cannot happen with the pinned archive; guard needed | reject |
| 6 | edge | `--datasets Champa_Trec.csv` refused | false | fails loudly listing available names; stem and paper names work as documented | reject |
| 7 | edge | subset run compares narrower avg drop with paper | low | `--datasets` documented for quick tests only | reject |
| 8 | edge | unparseable CSV aborts the run | false | matrix row covers datasets failing filters; a corrupt file failing loudly is correct | reject |
| 9 | edge | OSError gives traceback, not exit 2 | false | loud failure, no wrong output | reject |
| 10 | edge | non-dict external manifest crashes `_archive_manifest` | low | file is written only by download_ephishgen.py; guard needed | reject |
| 11 | edge+blind | `extract` outside try: traceback and `.csv.part` left | low | zip is SHA-verified first, so only disk errors reach it; guard needed | reject |
| 12 | edge+blind | stray CSVs in datasets_ML become extra datasets | low | real, but visible in the run log and config; refusing extras is a new guard | reject |
| 13 | edge | case-colliding zip members on Windows | false | archive bytes are pinned by SHA-256; no such members | reject |
| 14 | blind | `cryptography` undeclared, bare ImportError | false | installed by requirements.txt via oletools → msoffcrypto-tool | reject |
| 15 | blind | paper cells silently dropped on name drift | low | `cells_compared` (320) is in summary and stdout; drift is visible | reject |
| 16 | blind | deferred 1b entry has `source_spec: none` and omits that LinearSVC/validation threshold change the verified model | low | entry was split from this spec; direct text correction | patch |
| 17 | blind | RF version hypothesis untested | false | README states it is unverified; no defect | reject |
| 18 | blind | README deviations omit `zero_division=0` | low | DEVIATIONS has 5 items, README 4; direct correction | patch |
| 19 | blind | BLAS threads not limited per worker | low | performance only, results unaffected | reject |
| 20 | blind | worker memory could be reduced | false | optimization suggestion, no defect | reject |
| 21 | blind | plain-HTTP download URL | low | integrity covered by meta-MAC + SHA-256; public data | reject |
| 22 | blind | job timings not reconstructable after resume | low | provenance nicety; needs new fields | reject |
| 23 | blind | spec and web/docs absent from diff | false | spec exists (untracked); sync-docs was run (web/docs modified) | reject |
| 24 | gap | `compare_avg_drop` untested | medium | pre-verified: no test calls it or reads the CSV | patch |
| 25 | gap | `n_train`/`n_test` never asserted (diagonal leakage undetected) | medium | pre-verified | patch |
| 26 | gap | `matches_paper_table1` untested | medium | pre-verified | patch |
| 27 | gap | download manifest ↔ `csv_matches_extracted` contract untested | medium | pre-verified | patch |
| 28 | gap | `--from-zip` success, tamper and missing-CSV paths untested | medium | pre-verified | patch |
| 29 | gap | job-failure path untested; `--jobs > 1` path untested | medium | pre-verified; failure test patched, pool-equivalence test deferred (slow spawn on Windows) | patch + defer |
| 30 | gap | nltk-dependent tests error (not skip) in an env built from requirements.txt | medium | nltk is in .venv only via leftover textblob | patch |
