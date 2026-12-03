---
title: 'Second validation threshold for header-less mail on the augmented IAP model, scored once on v6 test, transformed test copies and 3a/3b'
type: 'feature'
created: '2026-12-04'
status: 'done'
route: 'dispatch'
baseline_commit: 'cbc1d2d7a34212be247e9bf845a267ee932f9190'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The augmented IAP model (`runs/2026-12-03_augment_train`, MLP) ranks header-less mail well (3a en ROC-AUC 0.878) but its single threshold 0.0194, chosen on original validation where mail has headers, over-flags header-less legitimate mail (FPR 0.043 on header-stripped test copies vs 0.022 on v6 test; 3a en 0.203).

**Approach:** New `headerless_threshold.py`: build a header-stripped copy of v6 validation, choose a second threshold on it with the unchanged selection rule, and score once with a two-threshold rule (option B, human decision 2026-12-04): mail with a From header keeps threshold 1 (the run_manifest threshold), mail without one uses threshold 2. No retraining.

## Boundaries & Constraints

**Always:**
- Route rule, fixed before scoring: header-less ⇔ `hdr_from_header_count == 0` (preprocess feature, raw unscaled value), read from the export/copy features for v6 rows and computed with `pipeline_cache._process` on the stored `.eml` bytes for 3a/3b. Record per dataset/variant/slice how many rows each threshold serves.
- Decision (human, 2026-12-04): the rule applies to every email, including v6 rows that already lack a From header (test 4,167 of 78,398: Enron.csv 3,047, Ling.csv 468, EPVME 593, TREC_06.csv 39, malspam 19, phishing-2019 1; validation 4,302). Their v6 results may change and are reported with CIs; rows with a From header keep their single-threshold label.
- Validation copy (.venv311): re-read v6 validation with `ephishgen_iap.iter_split_raw` (dedup key on the parsed message, refuse → `reread_failures.csv`, exit 2), environment gate on 1,000 untransformed rows (default_rng(0)) exactly as `augment_training` build-export (exit 2 naming .venv311), apply `augment_training.transform_email(raw, 'strip_headers')`, re-extract, vectorize with the augmented run (`augment_training.vectorize`). A failed transform keeps the original row and is listed.
- Threshold 2 = `evaluate.select_threshold(y, scores)` (recall max at precision ≥ 0.9) on the validation-copy rows the rule routes to threshold 2; record precision, recall, `precision_target_met`.
- Arms: augmented single threshold, augmented two thresholds (primary contrast: two − single), and the frozen IAP MLP (`runs/2026-11-08_baseline_v6_local`) at its own threshold where its scores already exist (v6 test via `data_X_test`; 3a/3b `scores.csv.gz`) as a secondary contrast (two − frozen). Evaluations: v6 test; the three transformed test copies of `runs/2026-12-03_augment_export_r2` (augmented arms only); every 3a/3b variant × slice from `runs/2026-12-03_external_test_augment` and the frozen 3a/3b runs (same kept-row and results.csv-cell checks as `augment_training.compare`). ΔRecall, ΔFPR, ΔPrecision with 1,000 cluster resamples seed 0 (v6 `_group`, 3a row, 3b Original_ID on Phishing ∪ Valid) and exact McNemar; ROC-AUC/AP are unchanged by thresholds and reported once per arm.
- Only a new or empty `--output`; all checks before writing (exit 2); PYTHONHASHSEED=0 self re-exec; `run_config.json` pins input hashes, code hashes, libraries, the route rule and both thresholds.

**Never:**
- Edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, augment_training.py, ephishgen_*.py, distilbert_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py, deployment_cost.py, group_importance.py or requirements.txt.
- Choose anything on test, transformed test copies or 3a/3b; change the rule or a threshold after seeing them; put numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | v6 export, augmented run, 3a/3b runs | thresholds.json, in_distribution.csv, transformed_test.csv, external_contrasts.csv, routes.csv | N/A |
| Row with From header | any evaluation | label identical to the single-threshold arm | N/A |
| Re-read fails | missing raw or dedup mismatch | reread_failures.csv only | exit 2 |
| Env mismatch | untransformed re-extraction ≠ export | nothing written | exit 2 naming .venv311 |
| Threshold 2 infeasible | no validation threshold reaches precision 0.9 | F2 fallback used, `precision_target_met: false` recorded | N/A |
| Inputs misaligned | external runs keep different rows, arm ≠ results.csv, wrong augment export | nothing written | exit 2 |
| Output not empty | existing folder | nothing written | exit 2 |

</frozen-after-approval>

## Code Map

- `augment_training.py` -- import only: `transform_email`, `process_split`/`OrderedPool`/`extract` pattern, `vectorize`, `load_run`, `check_confusion`, `check_augment_export`, `EphishllmPair`/`PhishfuzzerPair`, `check_external_run`, `load_external_pair`, `point_metrics`, `REFUSALS`, `check_output`, gate constants; `build_export` (lines 500-705) is the model for the validation copy and gate.
- `evaluate.py:39-61` `select_threshold`.
- `block_ablation.py` `cluster_weights`, `mcnemar_exact`, `BOOTSTRAP_*` (paired weights shared by all arms of a cell).
- `preprocess.BASELINE_FEATURE_NAMES.index('hdr_from_header_count')`; export `features_<split>.npy` are raw unscaled; transformed copies `runs/2026-12-03_augment_export_r2/test_transformed/<kind>/features.npy` (strip_headers 78,393 / both 78,392 / strip_links 4,167 rows without From).
- 3a/3b `.eml` bytes in `emails.zip` of `runs/2026-12-03_external_test_augment/{ephishllm,phishfuzzer}` (66,464 / 12,252 files, `<row>_<axis>_<header>.eml`); scores column `IAP:MLP`.
- Augmented run threshold 0.019353 (`run_manifest.json`); validation copy ~78,662 rows: re-read ~400 s plus ~10 min malspam scan, vectorize ~4 min.

## Tasks & Acceptance

**Execution:**
- [x] `headerless_threshold.py` -- validation copy, threshold selection, routing, paired scoring, CLI `--output [--augment-run --augment-export --external-augment --iap-run --ephishllm-run --phishfuzzer-run --workers]` -- the experiment.
- [x] `tests/test_headerless_threshold.py` -- offline synthetic runs: route rule, From-header rows unchanged, threshold-2 selection and infeasible fallback, every Matrix refusal, paired CI/McNemar values -- regression guard.
- [x] Run once; document in `README.md` (Vietnamese) and `AGENTS.md` (English); `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference run, when it completes, then README states both thresholds, how many rows each serves per evaluation, and the MLP two − single and two − frozen ΔRecall/ΔFPR with CIs for v6 test, the header-stripped test copy and 3a strip+bare all/en/non_en, and that nothing was chosen on test or 3a/3b.

## Implementation Notes

- Contrasts use a label-only weighted arm (Recall, FPR, Precision from fixed predicted labels) because the two-threshold arm has no single threshold for `block_ablation.WeightedArm`; cluster weights come from `ba.cluster_weights` and are shared by every arm of a cell. ROC-AUC/AP are reported per arm as point values in each contrast row (`New-ROC-AUC`, `Baseline-ROC-AUC`, ...).
- 3a/3b slices come from `augment_training.load_external_pair` (kept-row and results.csv-cell checks); row ids per slice are rebuilt from `scores.csv.gz` in the same order and cross-checked against its y and bootstrap units, then routed through `emails.zip` members `et.member_name(row, axis, header)`. Both 3a/3b runs must record and match the same `emails.zip` hash.
- v6 test and the transformed copies also report `Subset = threshold2_rows` (only the rows routed to threshold 2), since the Boundaries say the v6 rows without From are reported with CIs.
- Record-only checks in run_config.json: unchanged validation-copy rows against the run's `data_X_validation.npy` and `select_threshold` on it versus threshold 1 (reference run: diff 0, reproduced).
- Reference run `runs/2026-12-04_headerless_threshold`: threshold 2 = 0.073751 (precision 0.9004, recall 0.9863, target met).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Route | Evidence |
|---|---|---|---|---|---|
| 1 | blind | The From-row invariant check in `two_threshold_labels` is a tautology; AGENTS says "asserted in code" | low | patch | `labels` and `single` are both `scores >= t1` on From rows, so the check cannot fail and the test repeats it; delete the dead check and say "by construction" in docs. |
| 2 | blind | 3a/3b routes use `route_index()` on BASELINE_FEATURE_NAMES while v6 uses the export's feature_names | low | reject | The augmented export's feature_names are copied from the v6 export, which build-export checks equals BASELINE_FEATURE_NAMES; only a future export would differ; fix adds a guard. |
| 3 | blind | External routing test cannot tell byte-based from label-based routing | low | patch | The synthetic emails' From presence always matches the header label; a member whose bytes contradict the label is needed (test-only). |
| 4 | blind | strip_headers test-copy FPR returning to the original level is presented as independent support | medium | patch | Threshold 2 is chosen on the same transform of the same-distribution validation split, so the result is largely expected; README/AGENTS conclusion overclaims. |
| 5 | blind | No validation diagnostic of threshold 2 on the 4,302 naturally header-less validation rows | low | reject | The v6 `threshold2_rows` subset already reports the naturally header-less sources with CIs (FPR 0.0194 → 0.0084); a validation diagnostic is new output. |
| 6 | blind | README results table omits 3b bare rows, non_en recall values, both/strip_links rows and ΔPrecision | low | patch | Values exist in external_contrasts.csv / transformed_test.csv; the prose cites precision without a table entry; direct doc addition. |
| 7 | blind | "Problem is ranking, not the threshold" has no ROC-AUC numbers | low | patch | `New-ROC-AUC`/`Baseline-ROC-AUC` exist in external_contrasts.csv; direct doc addition. |
| 8 | blind | AGENTS labels the strip_headers test copy count 5 / 78,393 ambiguously and omits the validation-copy count | low | defer | README is correct (validation copy 6 / 78,656); fix edits AGENTS.md. |
| 9 | blind | Refusal names a `--resamples` flag that the CLI does not expose | low | patch | `main()` has no `--resamples`; direct message correction. |
| 10 | blind | A run whose code changed mid-run is still marked complete | low | reject | `code_changed_during_run` is recorded (empty for the reference run); same convention as augment_training; fix adds a branch. |
| 11 | blind | After a re-read refusal the output folder blocks a rerun and docs do not say so | low | reject | The refusal message names the folder and file; every script in the repo uses new-or-empty outputs. |
| 12 | blind | Record-only validation checks can be skipped without a recorded reason | low | reject | train.py runs always write data_X_validation.npy and validation_metadata.csv, and the reference run recorded both checks; fix adds branches. |
| 13 | blind | Threshold 2 > threshold 1 is assumed but not checked | false | reject | README states measured facts of this run (thresholds.json 0.073751 > 0.019353; 39 FP→TN read from outputs), not an assumption baked into code. |
| 14 | blind | Docstring/CAVEATS say ROC-AUC/AP are "reported once per arm" but they repeat on every row | low | patch | `contrast_rows` writes them as columns on every metric row; direct wording correction. |
| 15 | blind | Spec file not in the diff | false | reject | The spec is committed in step-05 with status done. |
| 16 | edge | Output nested inside the default-resolved export is not overlap-checked | low | reject | Needs --output pointed inside the export; fix adds a guard. |
| 17 | edge | A Refused raised after the claim leaves status running with partial outputs | low | reject | Only reachable through non-finite `hdr_from_header_count` in verified exports/copies, whose features are finite (export hashes checked, `at.extract` rejects non-finite vectors). |
| 18 | edge | Output folder may be filled by another process during the pre-write phase | low | reject | Concurrent runs on one output folder are not a supported workflow; fix adds a guard. |
| 19 | edge | Record-only validation checks skipped silently (same as 12) | low | reject | Same evidence as 12. |
| 20 | verification-gap | Threshold 2 is never checked against independently recomputed stripped-copy scores | medium | patch | Pre-verified: the test re-derives threshold 2 from the run's own validation_copy.csv scores. |
| 21 | verification-gap | transformed_test.csv values are never checked against rescored copies | medium | patch | Pre-verified: only Transform order and Comparison set are asserted. |
| 22 | verification-gap | The failed-validation-transform branch is never exercised | medium | patch | Pre-verified: no test patches `at.transform_email` for the validation copy; the reference run hit it for 6 rows. |
| 23 | verification-gap | v6 two_minus_frozen Baseline values are not pinned to the frozen run | medium | patch | Pre-verified: only the comparison set is asserted for v6 frozen rows. |

## Verification

**Commands:**
- `.venv311/Scripts/python.exe -m unittest tests.test_headerless_threshold -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped.
