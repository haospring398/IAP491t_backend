---
title: 'Test-set block ablation (Doc2Vec vs engineered vs combined) for RQ2'
type: 'feature'
created: '2026-11-28'
status: 'done'
route: 'dispatch'
baseline_commit: '219318f8eb047b0dc4b4b601a5a14acf2068d779'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** RQ2 is only "partly answered": `runs/2026-11-08_baseline_v6_local/ablation_validation.csv` scores the three inputs on the validation split that also selected hyperparameters and thresholds, for XGBoost only, and the single-block arms reuse the combined input's hyperparameters. No test-set comparison exists, and E1 saved no train arrays.

**Approach:** A new script `block_ablation.py` re-vectorizes the v6 export exactly like the E3 reference experiment (seed 42, 40 Doc2Vec epochs, PYTHONHASHSEED=0), then for XGBoost, Random Forest, MLP and Logistic Regression × {combined, doc2vec_only, engineered_only} tunes each arm's own candidate grid and threshold on validation and scores the untouched test split once. The combined arm must reproduce the E3 reference test scores, tying the run to E3 (not to E1, whose hash seed was not recorded).

## Boundaries & Constraints

**Always:** Reuse `train.vectorize`, `train.build_candidates`, `train.tune_classifiers`, `evaluate.select_threshold`/`validation_rank`/`classification_metrics`/`positive_scores` and `dataset_ablation.test_metrics`/`environment_record`/`claim_output`-style guards unchanged; test labels never choose a threshold or candidate; doc2vec_only = columns 0–99, engineered_only = columns 100–233 of the same arrays; write only to a new `runs/<YYYY-MM-DD>_block_ablation/` folder (or one holding this script's marker for the same export); resume per (input, classifier) cell; pin export digest, code hashes, library versions and PYTHONHASHSEED in `run_config.json`; run with root `.venv` (Python 3.11.2, same libraries as the E3 reference); Vietnamese comments, README text and log messages.

**Decisions (2026-11-28):** a failed reproduction check stops the run (exit 2) before any single-block cell; exactly 12 cells, no era-proxy arms; one seed (42), seed variance cited from E3 `reference_seed43/44`.

**Never:** Edit `train.py`, `evaluate.py`, `dataset_ablation.py`, `preprocess.py`, `pipeline_cache.py`, `load_data.py`, the export or any existing run; save model pickles; tune on test; claim the results are E1's numbers.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | `--export runs/2026-11-08_features_v6 --reference runs/2026-11-09_dataset_ablation/reference --output runs/2026-11-28_block_ablation` | 12 cells complete; `results_overall.csv`, `results_by_group.csv`, `paired_tests.csv`, `test_scores.npz`, `run_config.json` status complete | N/A |
| Resume | Folder with arrays and some complete cells, same config | Skips vectorize (arrays hash-checked) and complete cells | Hash mismatch on arrays → exit 2 |
| Reproduction fails | Combined test scores differ from reference beyond 1e-6, any label flips at the reference threshold, or a selected threshold differs | Stop before any single-block cell; mismatch details in `run_config.json` (`reproduces_reference: false`) | exit 2 |
| Config mismatch | Existing folder, different export/code/hash seed | Refuse | exit 2, nothing written |
| Wrong hash seed | PYTHONHASHSEED unset | Self re-exec with PYTHONHASHSEED=0 | N/A |

</frozen-after-approval>

## Code Map

- `train.py:246` `vectorize(frames, preprocessing, epochs, seed)` -- returns `arrays[split] = (X, y)`, X = Doc2Vec 100 ‖ scaled 134; Doc2Vec and scaler fit on train only.
- `train.py:317` `load_exported_features` -- hash-checks the export; `train.py:347` `build_candidates` -- grids: XGBoost 6, RF 2, MLP 2, LR 1; `train.py:374` `tune_classifiers` -- per-classifier best candidate on validation.
- `evaluate.py:39-85` -- threshold rule (max recall at precision ≥ 0.90), `validation_rank`, `classification_metrics`.
- `dataset_ablation.py:259` `test_metrics(test, scores, decisions, definition)` -- overall/by-group/by-source rows; needs `annotate`-ed metadata (`load_metadata`) and `EXPERIMENTS['reference']`; `:299` `environment_record`; `:821` PYTHONHASHSEED re-exec pattern; `:772` `claim_output` pattern (copy the idea, own marker `block_ablation.json`).
- `runs/2026-11-09_dataset_ablation/reference/` -- `test_scores.npz` (9 models), `experiment.json` thresholds; same code hashes as current tree (verified) and same library versions.
- Test split: 78,398 rows (65,350 / 13,048), 67,009 `_group` clusters in `test_metadata.csv`.

## Tasks & Acceptance

**Execution:**
- [x] `block_ablation.py` -- CLI, guards, vectorize-once with arrays saved as `arrays/X_<split>.npy`,`y_<split>.npy` (+ SHA-256), per-cell tuning via `tune_classifiers` restricted to the 4 classifiers, reproduction check, metrics, paired tests, summary -- the experiment.
- [x] `tests/test_block_ablation.py` -- synthetic tiny export (pattern of `tests/test_dataset_ablation.py`, 2 Doc2Vec epochs, small candidates): column slicing, resume, config refusal, re-exec env, paired-test math on a hand case, reproduction-check pass/fail -- offline, < 60 s.
- [x] `README.md`, `AGENTS.md` -- one Vietnamese README section and one AGENTS "Where things are" bullet (then `node web/scripts/sync-docs.mjs`) -- discoverability.
- [x] Run `runs/2026-11-28_block_ablation` and record headline numbers in README/AGENTS -- done by the orchestrator after code review (a ~5 h background job); the implementer must not start the full real-data run, only a quick `--help`/argument smoke check.

**Acceptance Criteria:**
- Given a complete run, when `results_overall.csv` is read, then it has one row per (input, classifier) with threshold, validation precision/recall, and test Recall, Precision, F1, F2, FPR, ROC-AUC, AP, TN/FP/FN/TP.
- Given a complete run, when `paired_tests.csv` is read, then for each classifier and each single block it gives combined − block for ROC-AUC, AP, Recall, FPR with 95% CIs from 1,000 paired bootstrap resamples over test `_group` clusters (seed 0) and an exact McNemar p-value on label disagreements.
- Given the combined arm, when compared with the reference, then max |Δscore| and label flips per classifier are recorded in `run_config.json`.

## Design Notes

Re-vectorizing instead of re-inferring E1's train vectors keeps train/validation/test vectors from one Doc2Vec under one hash seed; E1's saved validation/test arrays were inferred under an unrecorded seed (up to ~0.018 difference measured in E9). Each arm gets its own grid search so no arm inherits combined-tuned hyperparameters. Cluster bootstrap respects near-duplicate groups.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_block_ablation -v` -- all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- no new failures (QR test skip expected).

## Implementation Notes

- The E3 reference stores test scores as float32, so the float64 combined scores differ from them by float32 rounding only (about 3e-8 in the synthetic test). Label flips are therefore counted with both sides cast to float32; the check also requires the same selected candidate and the same TN/FP/FN/TP (computed from float64 scores) as the reference's `test_overall.csv` (Scope `all`).
- `run_config.json` holds an immutable `config` block (export digest, reference path and hashes, seed, epochs, PYTHONHASHSEED, classifiers, input columns, bootstrap settings, code hashes of `block_ablation.py` plus `dataset_ablation.CODE_FILES`, library versions) compared on resume; git state lives outside it in `environment`, so committing does not invalidate a folder. Reference code-hash differences (only `dataset_ablation.py`, changed after E3, on 2026-11-28) are recorded in `reference_code_differs`, not refused.
- Paired bootstrap uses integer cluster weights (equivalent to replicating rows) with pre-sorted cumulative sums per arm; the unit test checks it against sklearn `roc_auc_score`/`average_precision_score` with `sample_weight`. McNemar p = min(1, 2·Binom(min(b, c); b + c, 0.5)).
- Read-only check on 2026-11-28 against the real data: `check_reference` accepts `runs/2026-11-09_dataset_ablation/reference` (78,398 test rows, 13,048 positive, 67,009 clusters, width 234). The full run was not started.

## Spec Change Log

## Review Triage Log

Review pass 1 (2026-11-28; blind = BH, edge case = EC, verification gap = VG):

| # | Finding | Verdict | Evidence / route |
|---|---------|---------|------------------|
| VG1 | Score-drift-without-flip, candidate and confusion terms of the reproduction gate have no isolated test | medium | Existing tests trigger only flip+diff together or threshold; removing a term keeps the suite green. patch (tests) |
| VG2 | Default candidate path (`CLASSIFIERS`, `default_candidates`) never tested | medium | All tests pass `small_candidates`; a misspelt classifier fails only after ~1.6 h vectorize. patch (test) |
| VG3 | Pre-existing `lock` refusal untested | low | O_EXCL removal would stay green; fix is one test. patch |
| VG4 / BH1 / EC1 / EC2 | Confusion gate silently skipped when reference `test_overall.csv` is missing or lacks a classifier; file not hash-pinned | medium | `reference_confusions` returns `{}` and `ref_confusion is None` passes; `check_reference` pins only experiment.json and npz. patch (require file and rows, pin sha256) |
| VG5 | `Selected-on-validation-within-input` untested | low | Rejected: cosmetic extra column, extra test adds little. |
| BH2 | `run()` trusts the env var instead of the interpreter hash seed | low | Rejected: the CLI always re-execs under PYTHONHASHSEED=0; only direct Python callers (tests) can hit it, and the fix adds a guard. |
| BH3 | McNemar-p repeated on ROC-AUC/AP rows reads as a test of those deltas | medium | It tests label correctness at each arm's threshold. patch (README) |
| BH4 | McNemar treats rows as independent, unlike the cluster bootstrap | medium | Real anti-conservatism with 67,009 clusters for 78,398 rows. patch (README limitation) |
| BH5 | No note that 32 CIs and 8 p-values are unadjusted | low | Direct sentence. patch (README) |
| BH6 | CIs cover test sampling only; E3 seed spread exists only for combined | medium | patch (README caveat) |
| BH7 | Sign of `Delta` per metric not explained | low | Direct sentence. patch (README) |
| BH8 | without-EPVME scope and by-source rows discarded | low | Rejected: `results_by_group.csv` keeps per-group TN/FP/FN/TP and pair AUC/AP including epvme, so without-EPVME counts are derivable; adding outputs would extend public surface. |
| BH9 | No caveat that engineered columns include era/source proxies | medium | Changes how RQ2 is read. patch (README caveat) |
| BH10 | `convergence_warning` missing from `results_overall.csv` | low | Direct column addition; matters for MLP on 100 columns. patch |
| BH11 | README omits several `results_overall.csv` columns, notably `threshold_constraint_met` | low | Direct doc fix. patch |
| BH12 | Reference library versions not compared/recorded | low | Direct addition mirroring `reference_code_differs`. patch |
| BH13 | AGENTS root-suite summary not updated with the new module | low | Fix edits AGENTS.md: defer (done with task 4 after the run). |
| BH14 | Docs do not say the reference run is not yet run / total runtime | low | Rejected: covered by pending task 4 (record run and numbers). |
| EC3 | NaN `_group` → factorize code -1 | false | Real test metadata has 0 NaN `_group` (checked); guard for undemonstrated state. |
| EC4 | `None - None` in Delta when a metric is undefined | false | Real and synthetic test splits contain both classes, so `classification_metrics` never returns None here. |
| EC5 | `--output` is a regular file → traceback | false | Loud failure (exit 1) on an unreachable misuse is acceptable behaviour. |
| EC6 | Race of two processes on a new empty folder before lock | low | Rejected: unlikely in single-user use; fix reorders claim/lock logic. |

Post-review (2026-11-28): review patches applied (test_overall.csv required and hash-pinned, reference_library_differs, convergence_warning column, 6 new tests, README reading notes); tests/test_block_ablation.py 19/19, root suite 191/192 with the QR skip (405 s). Reference run runs/2026-11-28_block_ablation completed in about 2 h 15 min with reproduces_reference true; headline numbers recorded in README and AGENTS (the deferred AGENTS root-suite item was resolved in the same edit).
