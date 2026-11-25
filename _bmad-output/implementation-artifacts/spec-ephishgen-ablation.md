---
title: 'Leave-one-source-out ablation for the E-PhishGen TF-IDF baseline'
type: 'feature'
created: '2026-11-25'
status: 'done'
route: 'dispatch'
review_loop_iteration: 0
baseline_commit: '3ea9d58dbe0e89ffed1d5098b46586dfa1e89aaa'
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** In-distribution test scores cannot tell whether a detector learned phishing or learned which source a mail came from (every source holds one class). IAP has the 18 dataset-ablation experiments (runs/2026-11-09_dataset_ablation), but the E-PhishGen TF-IDF baseline (phase 1b) has none, so we cannot say whether IAP degrades more or less than a text-only baseline when a source is missing from training.

**Approach:** Run the E-PhishGen TF-IDF × {LR, NB, RF, SVM (LinearSVC), MLP} detectors on exactly the same 18 experiments (same rows removed from train and validation, same full test set, same random control, seeds 42/43/44), with thresholds from evaluate.select_threshold on each experiment's own validation subset, then compare per-group drops with IAP side by side.

## Boundaries & Constraints

**Always:**
- New module `ephishgen_ablation.py` that imports dataset_ablation.py and ephishgen_iap.py unchanged; row selection comes only from dataset_ablation.removal_masks over dataset_ablation.load_metadata of the same export.
- Before any training, verify every IAP experiment: status complete, same `definition`, `definition_version` and `export_digest`; our split_counts (kept, removed, removed_by_group, per split) must equal the IAP experiment's; refuse otherwise.
- Subject/body are re-read from raw email into the new run folder with ephishgen_iap.run_reread (dedup-key check); record whether each split's fields hash equals the 1b run's.
- SVM = LinearSVC only because runs/2026-11-24_ephishgen_tfidf/manifest.json says status complete and linearsvc_check.passed, with linearsvc_check.csv matching its outputs_sha256; else refuse.
- Each experiment folder is compatible with dataset_ablation.summarize/_completed/operating_points (same file names and experiment.json keys), and dataset_ablation.summarize is run on the new folder.
- run_config.json pins export hashes, IAP experiment.json and test_scores.npz hashes, 1b manifest hash, code hashes and library versions; resume only on an exact match (ephishgen_iap.claim_output). Runs under PYTHONHASHSEED=0 (self re-exec) with `.venv311`.

**Never:**
- Modify dataset_ablation.py, ephishgen_baseline.py, ephishgen_iap.py, any existing run folder, or write anything into runs/2026-11-09_dataset_ablation (only read it; never call summarize on it).
- Choose thresholds or models on test; save model pickles.
- Put these results in a table with numbers copied from the paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | export v6, IAP ablation, 1b run, new `--output` | 18 experiment folders, summary_*.csv of dataset_ablation, comparison_*.csv, manifest.json complete | N/A |
| Resume | interrupted run, same config | completed experiments skipped, others rerun from scratch | stale lock refused with a clear message |
| Definition drift | IAP experiment with other definition, digest or split_counts | nothing trained | exit 2, names the experiment |
| One experiment fails | exception inside training | recorded `status: failed` with traceback, queue continues | exit 1 at the end |
| `--experiments a b` | subset | only those run; comparison covers completed ones | unknown name → argparse error |

</frozen-after-approval>

## Code Map

- `dataset_ablation.py` -- reuse EXPERIMENTS, DEFINITION_VERSION, SPLITS, load_metadata (hash-checked, adds Group), removal_masks, held_out_groups, split_counts, test_metrics, summarize, _completed, operating_points, SEED_RUNS, REFERENCE, group_class. experiment.json keys summarize needs: status, export_digest (sha256 of features_manifest.json), definition_version, doc2vec_epochs (write None), python_hash_seed, selected_model, models {name: decision + threshold_constraint_met}, held_out_groups, test_record_ids_sha256, test_scores_sha256. Files: validation_results.csv, test_overall.csv, test_by_group.csv, test_by_source.csv, test_scores.npz (float32). See run_experiment (lines 361–452) as the template.
- `ephishgen_iap.py` -- reuse claim_output (generic on run_config.json), run_reread, load_fields, build_features, build_models, model_scores, _variant, library_versions, check_export, ConfigMismatch, file_sha256/save_json/save_csv. Metadata passed to run_reread needs RecordId, Location, _dedup_key as str (as its load_metadata casts).
- `ephishgen_baseline.py` -- eb.build_transformer, eb.MODELS, eb.require_nltk; fit one transformer per variant (tfidf_only for NB, tfidf_numeric for the rest) on each experiment's train subset, as train_and_score does.
- `evaluate.py` -- select_threshold, validation_rank (selected model), average_precision on validation added to each decision like train.tune_classifiers (lines 389–391).
- `replicate_ephishgen.py` -- acquire_lock, git_state.
- `runs/2026-11-09_dataset_ablation/` -- read-only IAP side: <experiment>/experiment.json, test_by_group.csv, test_overall.csv, test_scores.npz.

## Tasks & Acceptance

**Execution:**
- [x] `ephishgen_ablation.py` -- CLI `--export --iap-ablation --tfidf-run --output [--experiments] [--workers] [--summarize]`; checks, re-read, build cleaned features once per process for all rows, per experiment: subset by masks, fit/score 5 models, thresholds on validation subset, select by validation_rank, test_metrics, write files and experiment.json atomically with lock; then summarize and comparison -- phase-2 deliverable.
- [x] `ephishgen_ablation.py` -- comparison: `comparison_by_group.csv` (per Experiment × Group: for each side the fixed family = its reference's validation-selected model, Rate, delta vs own reference, reference-seed min/max and outside flag, and the experiment's own selected model; `Drop_gap` = E-PhishGen delta − IAP delta), `comparison_overall.csv` (Scope all and without_epvme, COMPARED metrics, same layout), `comparison_operating_points.csv` (operating_points of both sides, primary-view rows, fixed families) -- the answer the report needs.
- [x] `tests/test_ephishgen_ablation.py` -- offline synthetic tests: masks/split_counts match a fake IAP folder; definition drift and split-count drift refuse; summarize works on the output; comparison math on hand-built frames; resume skips complete experiments; skip without nltk where needed -- guards.
- [x] `README.md` -- Vietnamese section: purpose, command, outputs, deviations, how to read Drop_gap -- docs.
- [x] `AGENTS.md` -- one "Where things are" entry, then `node web/scripts/sync-docs.mjs` -- agent docs.
- [ ] `runs/2026-11-25_ephishgen_ablation/` -- full run with `.venv311` (about 4 h estimated) -- results. Not done by the implementation agent: the orchestrating session launches it after review; the agent only smoke-tests the CLI (e.g. `--experiments reference` is NOT required either; synthetic tests suffice).

**Acceptance Criteria:**
- Given the full run, when it finishes, then all 18 experiments are complete, every test_record_ids_sha256 equals the IAP one, and dataset_ablation.summarize outputs exist in the new folder.
- Given any experiment, when its thresholds are chosen, then only validation-subset labels and scores were used.
- Given comparison_by_group.csv, when read for without_<g> rows, then held-out groups are flagged and both sides' deltas use their own reference and fixed family.
- Given the root suite, when run with `.venv311`, then all pass except known skips.

## Design Notes

Decisions: fixed family per side is the reference experiment's validation-selected model (IAP: MLP); all 5 E-PhishGen models stay in summary_by_group.csv. Seeds 43/44 change only the model seed (TF-IDF is deterministic), so their spread is the E-PhishGen noise band. Fresh re-read (~16 min) rather than copying 1b fields keeps provenance in one folder; equality with 1b hashes is a free determinism check. Validation-threshold drops mix the threshold shift caused by class-ratio changes; operating points on test isolate ranking quality — report both, label the latter diagnostic.

## Verification

**Commands:**
- `.venv311/Scripts/python.exe -m unittest tests.test_ephishgen_ablation -v` -- expected: all pass
- `.venv311/Scripts/python.exe -m unittest discover -s tests -v` -- expected: all pass, 1 QR skip
- `.venv311/Scripts/python.exe ephishgen_ablation.py --export runs/2026-11-08_features_v6 --iap-ablation runs/2026-11-09_dataset_ablation --tfidf-run runs/2026-11-24_ephishgen_tfidf --output runs/2026-11-25_ephishgen_ablation` -- expected: exit 0, manifest status complete

## Implementation Notes

## Spec Change Log

## Review Triage Log

| # | Source | Finding | Verdict | Evidence | Route |
|---|--------|---------|---------|----------|-------|
| 1 | blind, edge | random_like rows verified only by split_counts | medium | check_iap_ablation compares counts only; IAP experiment.json stores random_control (per-group removed_clusters/rows, excluded clusters) that the locally drawn dict should equal; README/DEVIATIONS claim "same rows" | patch |
| 2 | blind, edge | 1b run's export_sha256 returned but never compared with --export | low | true (check_tfidf_run returns it, main ignores it), but the 1b run only supplies the LinearSVC check (export-independent) and the fields comparison, which would just read False; unlikely and the fix adds a guard | reject |
| 3 | blind, verification-gap | --summarize rewrites manifest config/environment with current code hashes | medium | main sets manifest['config']=config rebuilt from disk; check_summarize_config ignores code_sha256, so after an edit manifest.config disagrees with run_config.json and the experiments' environment | patch |
| 4 | blind, edge, verification-gap | exit code ignores experiments that failed in an earlier invocation | low | `return 1 if failed else 0`; manifest can say incomplete with exit 0; direct correction of the return expression | patch |
| 5 | blind, edge | unexpected exceptions after training (e.g. summarize RuntimeError) leave a traceback and a manifest saying 'incomplete' without statuses or error | medium | only RereadFailed/ConfigMismatch/DefinitionMismatch are caught; finally saves the initial manifest; 'incomplete' is documented as "an experiment failed" | patch |
| 6 | edge | run lock leaked if an exception occurs between acquire_lock and the try (manifest load, library_versions) | low | lines between acquire_lock and try are outside the finally that unlinks the lock; fix is moving them inside the try (no new guard) | patch |
| 7 | blind | README treats outside_seed_range as the test of a real drop; 3-run band is weak and zero-width for deterministic families | low | band is min/max of 3 runs; MultinomialNB is seed-free, so any change flags; doc-only correction | patch |
| 8 | blind | Drop_gap compares raw deltas at different baselines; README reads Drop_gap > 0 causally | medium | IAP recall near 0.99+ vs TF-IDF lower; README says it is a sign IAP relies on source features; doc softening is a direct correction | patch |
| 9 | blind | spec Implementation Notes/Change Log not updated (fields content vs hash, git_state reimplemented, extra keys) | low | fix is editing this build's spec | reject |
| 10 | blind | AGENTS.md root-tests paragraph not updated with test_ephishgen_ablation counts | low | real omission; fix edits an agent-context file | defer |
| 11 | blind, verification-gap | mask application into fit_and_score untested (dropping .loc[~mask] passes every test) | high | gap pre-verified: split_counts written from plan, split_counts_match_iap hard-coded, calls list never asserted | patch |
| 12 | blind, verification-gap | validation-only threshold test exercises choose_thresholds in isolation; selected_model == validation_rank max and average_precision value unverified | medium | gap pre-verified: only `assertIn(selected_model, eb.MODELS)` | patch |
| 13 | blind, verification-gap | --summarize refusal on changed inputs untested | medium | gap pre-verified: no test references check_summarize_config | patch |
| 14 | verification-gap | code-edited-mid-queue refusal untested | medium | gap pre-verified: only test_dataset_ablation covers its own copy | patch |
| 15 | blind, verification-gap | IAP test_record_ids mismatch and IAP lock refusals untested | medium | gap pre-verified: no test hits 'other test rows' or 'is locked' | patch |
| 16 | blind | output-overlap and compare_fields-missing branches untested | low | real but simple branches, unlikely to regress; adding tests is more than a direct correction | reject |
| 17 | blind | IAP files not re-verified when re-read at comparison time after ~4 h | low | read-only folder changing mid-run is unlikely; fix adds a guard | reject |
| 18 | blind, edge | fields_match_tfidf_run copied forward even if a split is re-read on resume | low | only after manually deleting fields and sidecars; fix adds a condition | reject |
| 19 | edge | IAP experiments could disagree on doc2vec_epochs/python_hash_seed | low | the real IAP folder already passed its own summarize consistency check; fix adds a guard | reject |
| 20 | edge | float32 test scores vs float64 validation thresholds can disagree at rounding boundary | low | same pattern as dataset_ablation run_experiment (pre-existing design, kept for compatibility); negligible | reject |
| 21 | verification-gap | manifest 'complete' status and skipped-comparison cleanup unexercised | medium | gap pre-verified; disposition defer: the full run checks status; an 18-experiment synthetic run is costly | defer |
