---
title: 'Deployment cost of IAP, E-PhishGen and DistilBERT on a fixed v6 test sample'
type: 'feature'
created: '2026-12-02'
status: 'done'
baseline_commit: 'd40e3fd47130bca4f1033e9d81d66e5f7df1fc61'
route: 'dispatch'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The report claims IAP matches DistilBERT in-distribution at lower cost, but no inference latency, memory, artifact size or hardware need has been measured, and training times are scattered across run records.

**Approach:** New `deployment_cost.py` re-reads one fixed seeded sample of v6 test emails from raw, runs each frozen detector end to end (raw email → score) in its own worker process, times every stage with warm-up and repeats, checks the recomputed scores against each run's stored scores, and writes cost tables plus a training-time table compiled from existing run records.

## Boundaries & Constraints

**Always:**
- Sample: 1,000 rows of `runs/2026-11-08_features_v6` test, seed 0, read with `ephishgen_iap.iter_split_raw`; every row must re-read and match its `_dedup_key`, else exit 2 before any timing.
- Detectors: IAP MLP and IAP XGBoost (`runs/2026-11-08_baseline_v6_local`, manifest thresholds); E-PhishGen MLP (1b transformer + MLP refit on 1b `fields_train` exactly as `external_test.refit_and_score`, no pickles written); DistilBERT `runs/2026-12-01_distilbert/selected_model` on CUDA (fp16 autocast, as trained) and on CPU (fp32).
- Stages timed per email at batch size 1: parse/feature extraction, vectorization (Doc2Vec infer + scaler; TF-IDF transform; tokenization), scoring. Also batch throughput (IAP/E-PhishGen whole sample, DistilBERT batch 64). 50 warm-up emails, then 3 timed repeats over the full sample with `time.perf_counter`; report median, p95, mean per stage and end to end.
- Each detector runs in its own subprocess so peak memory is its own: peak working set via stdlib ctypes `GetProcessMemoryInfo` (no psutil), plus `torch.cuda.max_memory_allocated` for CUDA. IAP and E-PhishGen workers use `.venv311` (strict getaddresses); DistilBERT uses the root `.venv` (torch). Interpreter paths are CLI options with these defaults.
- Verification on the sample, written to `verification.csv` and gating with exit 2 before results are written: IAP engineered columns within 1e-5 of `data_X_test` and MLP/XGBoost labels identical (Doc2Vec difference recorded only, as in 3a); E-PhishGen refit scores within 1e-6 of 1b `scores/MLP.npz` with identical labels; DistilBERT CUDA labels identical to 4a test scores. DistilBERT token equality with the 4a `tokens/test.npz` rows, CPU score differences and CPU flips are recorded, not gated. Decision (human, 2026-12-03): the token check is recorded only, because the root `.venv` (Python 3.11.2) `html.parser` strips some HTML (e.g. `<noframes>`) differently from 3.11.16, which built the 1b fields behind the 4a tokens (85 of 78,398 test rows, 0.11%); README states this as a deployment caveat.
- Artifacts table: on-disk bytes of exactly the files each detector needs at inference (E-PhishGen: in-memory pickled size, marked as not stored), plus the Doc2Vec model's array breakdown (training doc vectors vs. what inference uses).
- Training table from existing records only, with the source file per number and "not recorded" where absent: IAP (block_ablation run vectorize and combined MLP/XGBoost cell seconds, E3 reference), E-PhishGen (1b fields_*.json and scores/MLP.json seconds, plus this run's refit time), DistilBERT (4a tokens and epochs seconds).
- `run_config.json` records CPU model, core count, RAM, GPU name, driver/CUDA, thread counts, interpreter and library versions, inputs' hashes, code hashes and PYTHONHASHSEED=0 (self re-exec). Writes only to a new empty `--output`.

**Never:**
- Edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, ephishgen_*.py, distilbert_*.py, download_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py or requirements.txt; install psutil.
- Compare against cost numbers copied from papers, or run other heavy jobs during the reference measurement.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | defaults, CUDA present | latency.csv, throughput.csv, memory.csv, artifacts.csv, training_time.csv, verification.csv, run_config.json status complete | N/A |
| Re-read fails | missing raw file or dedup mismatch | reread_failures.csv only | exit 2 |
| Verification fails | any gated mismatch | verification.csv, no result tables | exit 2 |
| No CUDA | `torch.cuda.is_available()` false | CPU rows only, CUDA rows marked unavailable | status complete_without_cuda |
| Output not empty | existing folder | nothing written | exit 2 |
| Worker crashes | non-zero exit | its stderr saved, status failed | exit 1 |

</frozen-after-approval>

## Code Map

- `ephishgen_iap.py` -- `iter_split_raw`, `extract_fields`, `load_metadata`, `check_export`, `build_models`, `TRAIN_ORDER`.
- `external_test.py:585-632` -- `_iap_features` (raw → clean text + 134 features via `pipeline_cache._process`, `preprocess.baseline_feature_vector`), `IapVectorizer`, `load_iap_model`, `check_iap_static`, `read_iap_thresholds`; `:806` `refit_and_score` for the E-PhishGen refit pattern (split it into transform/score timing, keep the same estimator and transformer).
- `distilbert_baseline.py` -- `compose`, `load_tokenizer`, `encode_texts`, `probabilities`, `HYPERPARAMETERS`; `distilbert_external.py` `Scorer` for loading `selected_model/` and the fp16 margin path.
- IAP manifest: `runs/2026-11-08_baseline_v6_local/dumped_models/classification/run_manifest.json` (MLP selected; XGBoost 0.1409 threshold in this run — the web's 0.2114 belongs to the other bundled run).
- Records: `runs/2026-11-28_block_ablation/run_config.json` (vectorize), `cells/combined/<model>/cell.json` (`seconds`); `runs/2026-11-24_ephishgen_tfidf/fields_*.json`, `scores/MLP.json`; `runs/2026-12-01_distilbert/run_config.json` (`tokens`, `epochs[].train_seconds`).

## Tasks & Acceptance

**Execution:**
- [x] `deployment_cost.py` -- orchestrator (sample, re-read, workers, tables, run_config) and worker entry points per detector -- the measurement.
- [x] `tests/test_deployment_cost.py` -- offline: sample determinism, percentile/stat helpers, verification gates (each mismatch → exit 2), output refusal, worker protocol with a stub detector, training-table "not recorded" rows -- regression guard.
- [x] Run `runs/2026-12-02_cost` with no other heavy job, then add results to `README.md` (Vietnamese) and `AGENTS.md` (English), run `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference run, when it completes, then every detector has latency rows for all stages and devices, verification passes, and README reports end-to-end median/p95 per email, peak memory, artifact size and training time with each number's source.

## Design Notes

XGBoost is measured from `runs/2026-11-08_baseline_v6_local`, the run every benchmark compares against; the web serves the same architecture from the upstream bundle `runs/2026-11-02_baseline_v6`, whose cost is expected to be equal but is not measured here.

Batch size 1 is the web-demo scenario (one pasted email); throughput is the bulk-scan scenario. Both are reported because DistilBERT on GPU gains most from batching while IAP's Doc2Vec inference does not.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_deployment_cost -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- expected: only the QR test skipped; record the total count.
- `.venv311/Scripts/python.exe deployment_cost.py --output runs/2026-12-02_cost` -- expected: exit 0, status complete.

## Implementation Notes

- Verification gates the batch-1 (latency) path for every repeat; batch-path differences, repeat identity, IAP Doc2Vec/score differences and DistilBERT CPU labels are recorded with `Gated = False`.
- E-PhishGen: `ephishgen_refit` fits the tfidf_numeric ColumnTransformer + MLP exactly as `external_test.refit_and_score` and writes the pickle to its stdout; the orchestrator pipes it to the `ephishgen_mlp` measuring process (nothing on disk), so the measuring process's peak working set excludes the refit. sklearn 1.9 has no `stop_words_`, so there is a single pickled size.
- E-PhishGen and DistilBERT parse with `message_fields` = `ephishgen_iap.extract_fields` minus the dedup key (not part of either detector); IAP parses with `pipeline_cache._process` as the pipeline, web demo and 3a check do.
- `runs/2026-12-02_cost` (failed run of record, `status: verification_failed`, not modified): every gate passed except `tokens_equal_4a` on cuda and cpu for one row (test index 21039, phishing_pot, RecordId 017d191f…448a); labels still matched. Root cause: the DistilBERT worker runs on the root `.venv` (Python 3.11.2), whose stdlib `html.parser` does not treat `<noframes>` (and the other raw-text elements patched in later 3.11 releases) as raw text, while the 1b fields that the 4a tokens were built from were extracted with `.venv311` (3.11.16). `preprocess._strip_html` (BeautifulSoup "html.parser", bs4 4.15.0 in both) therefore yields 3,414 vs 8,513 body characters for that email. Not a defect of deployment_cost.py; the spec's interpreter assignment (DistilBERT on the 3.11.2 `.venv`) cannot reproduce 3.11.16-extracted tokens for such emails. Whole v6 test split re-read from raw (scratch diagnostic, 2026-12-03): `message_fields` under `.venv311` reproduces all 78,398 1b subject/body pairs; under the root `.venv` 101 rows differ and 85 of them (0.11%; spamassassin 32, phishing_pot 28, EPVME 15, enron 7, phishing3.mbox 2, trec07p 1) give tokens different from 4a `tokens/test.npz`. Human decision (2026-12-03, option 2): `tokens_equal_4a` is recorded only on both devices (`Gated = False`, note naming the html.parser/Python-version cause); CUDA labels stay gated. The reference run is `runs/2026-12-03_cost`.
- `runs/2026-12-03_cost` (about 30 min, status complete): all gates passed; superseded by `runs/2026-12-03_cost_r2` after the review patch (not modified).
- Review patch (2026-12-03): `latency_per_email.csv.gz` (per email, stage and repeat; in `outputs_sha256`); CUDA max allocated/reserved also snapshotted after the batch-1 phase (`CUDA_max_*_after_latency_MB`), README shows batch-1 and end (incl. batch phase) peaks separately; training-time rows carry no hand-written notes and read `not recorded (source not complete)` unless the source records `status: complete` (block_ablation also `reproduces_reference: true`); the Doc2Vec remainder is `Used_at_inference = unknown` and the summed row covers only arrays DBOW inference reads (arithmetic share, no stripped model tested); `build_verification` raises on an unknown worker kind; `--output` is resolved once at the start of `run()`.
- Reference run `runs/2026-12-03_cost_r2` (about 25 min, status complete, `code_changed_during_run` empty): all gates passed; the one token row (test index 21039) is recorded with `Gated = False`. Its medians are 20-50% lower than `runs/2026-12-03_cost` on every detector (same ordering): run-to-run variation on one machine. README and AGENTS.md carry the r2 results with their source files.

## Spec Change Log

- 2026-12-03 (human decision after `runs/2026-12-02_cost` refused on one token row): Verification bullet changed so DistilBERT token equality with 4a is recorded, not gated (root `.venv` 3.11.2 html.parser vs 3.11.16 extraction, 85/78,398 test rows). Reference run moved to `runs/2026-12-03_cost`.

## Review Triage Log

Iteration 0 (2026-12-03). Code patches re-run into a new folder (`runs/2026-12-03_cost_r2`); `runs/2026-12-03_cost` stays as a superseded run.

| ID | Finding | Verdict | Evidence | Route |
|----|---------|---------|----------|-------|
| B1 | Per-email timings deleted with `_work`; README tail/attachment claims unverifiable | medium | `run()` `finally` removes `_work`, which holds the per-email arrays; only summaries survive, yet README attributes p95 and the 3.1 s max to attachments. | patch |
| B2 | Headline "peak working set" and CUDA peak include the throughput phase, labelled batch 1 | medium | README column is `Peak_working_set_MB` (`memory['end']`, after batch phase); CUDA `max_memory_allocated` read after batch 64. `Peak_working_set_after_latency_MB` exists but is not shown. | patch |
| B3 | `code_changed_during_run` recorded, not enforced | low | Same audit-only behaviour as 4a, 4a-ext and block_ablation; recorded and code hashes pinned. | reject |
| B4 | Training notes hard-coded; sources not checked complete | medium | `TRAINING_RECORDS` asserts e.g. "one invocation" without reading it; block_ablation/E3/4a status and `reproduces_reference` are not checked. | patch |
| B5 | Doc2Vec "58% smaller" unverified; remainder marked used | low | No stripped-model check; the unclassified remainder is flagged `Used_at_inference: True`. Direct correction of label and wording. | patch |
| B6 | Parse timings across Python 3.11.2 vs 3.11.16 | low | DistilBERT worker parses under root `.venv`; README compares medians without noting it. Doc caveat. | patch |
| B7 | CPU thread budgets differ between detectors | low | run_config records 16/4/8 threads; README compares CPU latency ratios. Doc caveat. | patch |
| B8 | Throughput regimes differ (1 batch of 1,000 vs batch 64) | low | README quotes "about 6 times" without the regime. Doc caveat. | patch |
| B9 | Cold-start load time missing from summary | low | `Load_seconds` in memory.csv (IAP 3.6 s, DistilBERT CUDA 15.4 s) not in README table. | patch |
| B10 | Runtime environment footprint omitted | low | artifacts.csv counts model files only; torch/CUDA wheels not mentioned. Doc statement. | patch |
| B11 | E-PhishGen 3.1 MB caveat not in the cell | false | README cell already reads "pickle trong bộ nhớ, không lưu". | reject |
| B12 | Recorded-only check results never summarised | low | verification.csv holds CPU/batch label and margin results; README omits them. Doc addition. | patch |
| B13 | `message_fields` duplicates `extract_fields`; equivalence test thin | low | Test covers multipart/plain/str only; no HTML-only or non-UTF-8 case, and the token gate is now recorded only. | patch |
| B14 / V1 | `run()` verification wiring (`load_references`, `build_verification`, `verification_failed`) untested | medium | Pre-verified gap: only `RereadFailureTest` calls `run()` and it stops before verification. | patch |
| V2 | `check_inputs` / `check_distilbert_static` refusals untested | medium | Pre-verified gap: `check_inputs` is only mocked; weight-pin or `test_used_for_selection` checks can be deleted with all tests passing. | patch |
| V3 | `artifacts_table` / `doc2vec_breakdown` untested | medium | Pre-verified gap: published sizes could drift unnoticed. | patch |
| V4 | `build_verification` fails open on an unknown kind | low | No else branch: an unknown kind adds no rows and the run is `complete`. One-line raise. | patch |
| B15 / E5 | Malformed input JSON (null threshold) exits 1 with traceback | low | Requires a hand-edited pinned input; fails loudly; same as the rejected 4a/4a-ext E3. | reject |
| B16 | Spec not in the diff | false | Untracked until the step-05 commit, which includes it. | reject |
| B17 | IAP training cost incomplete, sources not comparable | low | Extraction/tuning `not recorded`, sources ran under different loads; README lacks the caveat. Doc caveat only. | patch |
| E1 | Relative `--output` breaks when cwd is not the project root | low | Workers run with `cwd=BASE_DIR` while job paths derive from `Path(args.output)`; one-line `.resolve()`. | patch |
| E2 | No worker timeout | low | A hang needs a stalled native call; adding a timeout adds a parameter; not met in practice. | reject |
| E3 | Warm caches across repeats bias pooled latency low | low | Repeat medians IAP MLP 10.05 / 8.84 / 9.34 ms, others within 5%; README should cite repeat-1 medians. Doc note. | patch |
| E4 | Label gate can still refuse on a token-different row | false | Intended: the 2026-12-03 decision keeps CUDA labels gated. | reject |
| E6 | `--repeats 0` / negative warm-up not validated | low | Not met in everyday use; fix adds validation. | reject |
| E7 | Output folder may gain files during the re-read | low | Requires a concurrent writer to the same new folder. | reject |
| E8 | Interrupt before the try leaves status running | low | Narrow window; loud state; same as earlier rejected cases. | reject |
| E9 | Spec task names `runs/2026-12-02_cost` | low | Fix edits this build's spec; Implementation Notes already explain the 12-03 reference. | reject |
