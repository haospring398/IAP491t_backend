---
title: 'Probability calibration (reliability, Brier, ECE) of IAP, augmented IAP, DistilBERT and E-PhishGen on v6 test and the 3a/3b sets, with validation-fitted recalibration'
type: 'feature'
created: '2026-12-04'
status: 'done'
route: 'dispatch'
baseline_commit: '590833acd54cd8d603fcdaf2afa2666e49acdd3f'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The report (P3) promises calibration before scores are shown as probabilities, yet operating thresholds are tiny (IAP MLP 0.0167, DistilBERT 0.000154) and all detectors over-flag external mail, so nobody knows how far the scores are from probabilities in distribution or under source shift.

**Approach:** New `calibration.py`: from stored or recomputed scores, no retraining, measure reliability (10 equal-width bins), Brier score and ECE with cluster-bootstrap CIs on v6 test and the 3a/3b primary variants; fit Platt and isotonic recalibration on v6 validation only and report the same metrics after recalibration.

## Boundaries & Constraints

**Always:**
- Models (positive-class probability as stored/produced): IAP MLP and XGBoost (`runs/2026-11-08_baseline_v6_local`, `predict_proba` on `data_X_validation`/`data_X_test`), augmented MLP (`runs/2026-12-03_augment_train`, same), DistilBERT (`runs/2026-12-01_distilbert`, selected epoch 2: `validation_scores.csv.gz`/`test_scores.csv.gz` column `DistilBERT`, margin column for Platt), E-PhishGen MLP (`runs/2026-11-24_ephishgen_tfidf/scores/MLP.npz` validation/test scores).
- Before writing anything (exit 2): IAP artifact/signature checks and TN/FP/FN/TP at each run_manifest threshold equal to its `evaluation_results.csv` (both IAP runs); DistilBERT and 1b runs complete, their score files matching recorded hashes, test confusion at their thresholds equal to their `evaluation_results.csv`; every model's validation and test rows aligned with the v6 export RecordIds and labels; external runs complete with `scores.csv.gz` matching `outputs_sha256` and identical kept rows across detectors.
- Metrics per model × evaluation × slice × calibration (`raw`, `platt`, `isotonic`): Brier, ECE (10 equal-width bins, weighted |mean score − positive fraction|), log loss (scores clipped to [1e-15, 1 − 1e-15]), ROC-AUC, n, positive rate; `reliability_bins.csv` with per-bin count, mean score, positive fraction. CIs for Brier, ECE and recalibrated − raw ΔBrier/ΔECE from 1,000 cluster resamples, seed 0 (`ba.cluster_weights`; v6 `_group`, 3a row, 3b Original_ID on Phishing ∪ Valid).
- Platt = logistic regression on logit(clipped probability), or on the margin for DistilBERT; isotonic = `IsotonicRegression(out_of_bounds='clip')`; both fitted once on that model's full v6 validation scores and labels, then applied unchanged to test and 3a/3b. Fitted parameters and isotonic breakpoints saved as JSON (no pickles).
- Evaluations: v6 test (all, plus per dataset group); 3a strip+bare all/en/non_en and 3b urls+sender manual_seed/rephrased (Phishing ∪ Valid), IAP frozen/augmented, E-PhishGen and DistilBERT scores read from their existing runs.
- Reliability diagrams as PNG (v6 test and each external slice, raw vs recalibrated). Only a new or empty `--output`; `run_config.json` pins input hashes, code hashes, libraries and every fitted calibrator.

**Never:**
- Edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, ephishgen_*.py, distilbert_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py, deployment_cost.py, group_importance.py, augment_training.py, headerless_threshold.py or requirements.txt.
- Fit, choose or tune anything on test or 3a/3b; present 3a/3b calibration as transferable (their class mix differs from v6); put numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | all reference runs | calibration.csv, deltas.csv, reliability_bins.csv, calibrators.json, PNGs, run_config.json | N/A |
| Empty bin | no rows in a score bin | bin listed with count 0, excluded from ECE | N/A |
| Single-class slice | slice without both classes | Brier/ECE reported, ROC-AUC NaN | N/A |
| Misaligned scores | model scores not aligned with export RecordIds/labels | nothing written | exit 2 |
| Stored result mismatch | confusion ≠ evaluation_results.csv or hash ≠ manifest | nothing written | exit 2 |
| Output not empty | existing folder | nothing written | exit 2 |

</frozen-after-approval>

## Code Map

- `group_importance.py` `load_iap`, `check_confusion`, `check_external_run` -- IAP checks and 3a/3b manifest/`outputs_sha256` checks to import.
- `distilbert_baseline.py:185-206` `load_test_groups`, `load_ephishgen_partner` -- alignment pattern for 1b/DistilBERT score files; `probabilities(margins)` at 580.
- `block_ablation.py` `cluster_weights`, `BOOTSTRAP_RESAMPLES`, `BOOTSTRAP_SEED`.
- `distilbert_external.py` `paired_slices` -- 3a/3b slice masks and units; external scores: `runs/2026-11-25_external_test/ephishllm`, `runs/2026-12-01_external_test/phishfuzzer` (columns `IAP:MLP`, `IAP:XGBoost`, `EPhishGen:MLP`), `runs/2026-12-03_external_test_augment/{ephishllm,phishfuzzer}` (`IAP:MLP`), `runs/2026-12-01_distilbert_external_r2/{ephishllm,phishfuzzer}` (`DistilBERT`, `DistilBERT_margin`).
- `dataset_ablation.dataset_group` -- v6 dataset groups.
- Run with the root `.venv` (no Doc2Vec inference: IAP vectors are stored, so PYTHONHASHSEED does not matter); matplotlib is installed there.

## Tasks & Acceptance

**Execution:**
- [x] `calibration.py` -- checks, metrics, recalibration, bootstrap, plots, CLI `--output [--iap-run --augment-run --distilbert-run --tfidf-run --export --external runs...]` -- the experiment.
- [x] `tests/test_calibration.py` -- offline synthetic runs: metric values against hand computation, empty bin, single-class slice, Platt/isotonic fitted only on validation, every Matrix refusal -- regression guard.
- [x] Run once; document in `README.md` (Vietnamese) and `AGENTS.md` (English); `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference run, when it completes, then README states per model the raw v6-test Brier/ECE with CIs, the recalibrated values and Δ, the 3a/3b raw values, and that calibrators were fitted only on v6 validation.

## Implementation Notes

- CLI names the external inputs `--ephishllm-run`, `--phishfuzzer-run` (frozen 3a/3b), `--external-augment` (folder holding ephishllm/ and phishfuzzer/ of the augmented run) and `--distilbert-external` (root of the DistilBERT external run).
- Extra alignment guards beyond the Always list: select_threshold on the stored DistilBERT and 1b validation scores must reproduce the recorded threshold (1b MLP.npz carries no RecordIds); DistilBERT probability must equal expit(margin) within 1e-12; each external score column must reproduce its results.csv cell (dx.check_cell); the DistilBERT external run must reference the same 4a run_config.json and 3a/3b manifests.
- The calibrators are applied from their JSON form (np.interp for isotonic, expit(coef x + intercept) for Platt); the run checks that form against the fitted sklearn objects on validation (max diff 0 in the reference run).
- Reference run: runs/2026-12-04_calibration_r2 (supersedes runs/2026-12-04_calibration: identical numbers, pre-review code hashes).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Route | Evidence |
|---|---|---|---|---|---|
| 1 | verification-gap | ΔBrier/ΔECE CIs and `CI_excludes_0` in deltas.csv never asserted | medium | patch | Pre-verified: only the point Delta and row counts are tested; reversing the subtraction passes. |
| 2 | verification-gap | DistilBERT threshold re-selection and probability = expit(margin) refusals never reached by a test | medium | patch | Pre-verified: existing refusals stop earlier (alignment, hash). |
| 3 | verification-gap | 3a/3b manifest threshold ≠ source-run threshold refusal untested | medium | patch | Pre-verified: no test edits `manifest['thresholds']`; `check_cell` uses source thresholds so it cannot catch it. |
| 4 | verification-gap | AGENTS root-tests sentence out of chronological order | low | defer | Sentence for 403 tests sits before two older entries; fix edits AGENTS.md. |
| 5 | verification-gap | JSON-vs-sklearn calibrator mismatch raises RuntimeError (exit 1) instead of an exit-2 refusal | low | patch | `fit_calibrators` raises RuntimeError, not in REFUSALS, while README promises exit 2 for checks; direct exception-class change. |
| 6 | edge | Platt (C=inf) may not converge on separable validation | false | reject | calibrators.json: all five fits converged in 6–12 iterations (max_iter 1000). |
| 7 | edge | Platt slope ≤ 0 would reverse ranking | false | reject | All five fitted slopes are positive (0.58–1.72). |
| 8 | edge | Output filled by another process between check and mkdir | low | reject | Concurrent runs on one folder are not a supported workflow; fix adds a guard. |
| 9 | edge | Run marked complete although code changed mid-run | low | reject | `code_changed_during_run` is recorded (empty for the reference run); same convention as earlier scripts. |
| 10 | edge | Null/non-numeric DistilBERT external threshold gives a traceback | low | reject | Input comes from a hash-verified complete run whose threshold is numeric; fix adds a guard. |
| 11 | edge | Non-numeric manifest threshold gives a traceback | low | reject | Same as 10: hash-verified complete 3a/3b manifests. |
| 12 | edge | MLP.npz without score keys or validation_results.csv without threshold gives a traceback | low | reject | Hash-verified 1b outputs always hold them; fix adds a guard. |
| 13 | edge | IAP metadata read without keep_default_na could turn RecordId 'NA' into NaN | false | reject | RecordIds are 64-hex SHA-256 strings and can never be NA/null/nan/empty. |
| 14 | blind | AGENTS root-tests sentence order and "403 of 403" format | low | defer | Same root cause as 4 (AGENTS.md wording). |
| 15 | blind | AGENTS calibration entry lacks the "never edit … for it" list | low | defer | Every other entry has it; fix edits AGENTS.md. |
| 16 | blind | AGENTS phrasing makes slice "all" sound single-class | low | defer | Fix edits AGENTS.md. |
| 17 | blind | README claim "score 0.0167 ≈ 1.7% chance of phishing" is not supported by any output | medium | patch | The [0, 0.1) bin holds 83% of IAP MLP test scores, so ECE says nothing about the region near 0.0167; drop or qualify the claim. |
| 18 | blind | Equal-width ECE on v6 is dominated by the two extreme bins; conclusion "close to probabilities" rests on it | low | patch | CAVEATS admit most v6 scores sit in two bins; README should say Brier/log loss, not ECE alone, support the in-distribution conclusion. Direct doc correction. |
| 19 | blind | ECE is biased upward; percentile CIs are lopsided, not mentioned | low | patch | E.g. IAP MLP raw 0.0017 [0.0013; 0.0027]; direct caveat addition. |
| 20 | blind | README misstates the 3a/3b exceptions ("most slices", one exception) | low | patch | deltas.csv: every non-XGBoost cell improves except the two augmented-MLP 3a en cells (Platt +0.0015, isotonic +0.0004 [−0.0002; 0.0010]). |
| 21 | blind | README omits the worst isotonic ROC-AUC drops and presents point-only ΔROC-AUC/Δlog loss as clear | low | patch | DistilBERT 3b rephrased 0.527 → 0.485, manual_seed 0.556 → 0.518, log loss 4.84 → 7.82; no CI for these. |
| 22 | blind | JSON-vs-sklearn mismatch is not an exit-2 refusal (same as 5) | low | patch | Same root cause as 5. |
| 23 | blind | CAVEATS say Platt keeps ranking exactly without checking slope/convergence | low | patch | True for this run only because every slope is positive; reword the caveat to state the condition and the fitted slopes. Direct doc correction. |
| 24 | blind | Tests miss guards: expit, threshold re-selection, 1b `export_sha256`, manifest threshold, primary rows vs `overlap.kept` | medium | patch | Overlaps 2 and 3; `export_sha256` and the `overlap.kept` branch are also unreached (the external_rows case edits kept too). |
| 25 | blind | deltas.csv `Valid-resamples` is overwritten by the ΔECE loop | low | patch | `evaluate_slice` reassigns `valid` inside `for metric in ('Brier', 'ECE')`; the column reports ΔECE only. |
| 26 | blind | Run marked complete although code changed; reference run will be outdated after patches | low | reject | First part as 9; the reference is rerun to a new `_r2` folder after the patch, as in earlier phases. |
| 27 | blind | README/AGENTS omit the Platt slopes (0.58–0.80 over-confident, XGBoost 1.72 under-confident) | low | patch | calibrators.json holds them and they explain why Platt fixes XGBoost; direct doc addition. |
| 28 | blind | No diagnostic separating class-prior shift from source shift on 3a/3b | low | reject | New analysis rather than a defect; the caveat already says the two are mixed. |

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_calibration -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped.
