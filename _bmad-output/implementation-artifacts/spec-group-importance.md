---
title: 'Feature-group permutation importance for IAP on v6 test and paired variant contrasts on 3a/3b'
type: 'feature'
created: '2026-12-03'
status: 'done'
route: 'dispatch'
baseline_commit: '85ac075e4b0729a9bfb9d598647bc33edc15d39b'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The report says IAP's out-of-distribution advantage comes from URL, header and sender evidence, but this rests on point estimates of 3a/3b input variants, and no measurement says which of IAP's input groups carries its in-distribution performance.

**Approach:** New `group_importance.py`, no retraining: (a) permute each feature group's columns jointly across v6 test rows for the frozen IAP classifiers and measure the drop with cluster-bootstrap CIs, overall and per source; (b) paired bootstrap CIs for the differences between input variants of the existing 3a and 3b scores.

## Boundaries & Constraints

**Always:**
- Inputs: `runs/2026-11-08_baseline_v6_local` (`et.check_iap_static`; `data_X_test.npy`, `data_y_test.npy`, `test_metadata.csv` with `_group` and `Source`), `runs/2026-11-25_external_test/ephishllm` and `runs/2026-12-01_external_test/phishfuzzer` (manifest status complete; `scores.csv.gz` and `results.csv` must match `outputs_sha256`; thresholds and primary models from the manifest). All checks run before anything is written (exit 2).
- Groups (234 columns, from the manifest `settings.feature_names`, which must equal `preprocess.BASELINE_FEATURE_NAMES`): doc2vec (columns 0–99); content (13), url (24), header (26), html (41), attachment (30) per Design Notes; plus `engineered_all` (100–233). `groups.csv` lists every column with its group; each engineered column belongs to exactly one group, else refuse.
- Part (a): classifiers MLP (selected) and XGBoost at their manifest thresholds. First check unpermuted TN/FP/FN/TP equal `evaluation_results.csv` (else exit 2). For each group and 5 permutation seeds (0–4) shuffle that group's columns jointly across all test rows with one row permutation. Δ = permuted − original for ROC-AUC, AP, Recall, FPR, averaged over the 5 seeds; 95% CI from 1,000 cluster-bootstrap resamples over `_group` (seed 0, `ba.cluster_weights`, `ba.WeightedArm`), each resample averaging over the same 5 seeds. Per source: Δrecall for positive sources, ΔFPR for legitimate sources, with the same resample weights restricted to the source; also the seed spread.
- Part (b): for IAP MLP and E-PhishGen MLP, every non-primary variant minus the primary variant (3a: strip/link_url × bare/envelope, slices all/en/non_en, unit row; 3b: urls/body_only × sender/bare, slices manual_seed/rephrased on Phishing ∪ Valid rows, unit Original_ID), ΔROC-AUC, ΔRecall, ΔFPR at the manifest thresholds, 1,000 resamples seed 0, same draws for both variants. Each arm's point metrics must equal its `results.csv` cell (else exit 2).
- Root `.venv`; writes only to a new empty `--output`; `run_config.json` pins input hashes, code hashes, libraries, groups and bootstrap settings.

**Never:**
- Retrain or refit any model; edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, ephishgen_*.py, distilbert_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py, deployment_cost.py or requirements.txt.
- Present permutation importance as a causal or retraining (drop-group) result, or put numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | defaults | groups.csv, permutation_overall.csv, permutation_by_source.csv, variant_contrasts.csv, run_config.json status complete | N/A |
| Tampered input | IAP artifact or 3a/3b scores/results hash differs | nothing written | exit 2 naming the file |
| Feature list differs | manifest feature_names ≠ BASELINE_FEATURE_NAMES or a column unmapped/duplicated | nothing written | exit 2 |
| Baseline mismatch | unpermuted confusion ≠ evaluation_results.csv, or a variant arm ≠ its results.csv cell | nothing written | exit 2 |
| Constant group | all values of a group identical on test (e.g. no variance) | Δ exactly 0 for every seed, row kept with a note | N/A |
| Output not empty | existing folder | nothing written | exit 2 |

</frozen-after-approval>

## Code Map

- `runs/2026-11-08_baseline_v6_local/dumped_models/classification/run_manifest.json` -- `settings.feature_names` (134, equals `preprocess.BASELINE_FEATURE_NAMES`), `doc2vec_dim` 100, model files and thresholds; `evaluation_results.csv` for the confusion check.
- `preprocess.py` -- `FEATURE_NAMES` (52), `BASELINE_EXTRA_FEATURES` (tuple of (group, names): `_message_security`, `_link_features`, `_attachment_payload`, `_html_features`).
- `external_test.py` -- `check_iap_static`, `load_iap_model`, `read_iap_thresholds`, `slice_mask`, `PRIMARY_VARIANT`, `VARIANTS`; `phishfuzzer_test.py` -- `slice_mask`, `PRIMARY_VARIANT`, `VARIANTS`, `URL_AXIS`.
- `distilbert_external.py:181-268` -- `paired_slices` for both datasets (slice masks, labels, cluster units) and `check_cell` (recompute-equals-results.csv check): reuse by import.
- `block_ablation.py:374-416` -- `WeightedArm` (needs both classes; per-source rates need a weighted rate of their own), `cluster_weights`, `BOOTSTRAP_*`.
- `evaluate.py` -- `positive_scores`, `classification_metrics`.

## Tasks & Acceptance

**Execution:**
- [x] `group_importance.py` -- input checks, group map, part (a), part (b), tables, run_config, CLI `--output runs/<YYYY-MM-DD>_group_importance [--iap-run --ephishllm-run --phishfuzzer-run --seeds --resamples]` -- the analysis.
- [x] `tests/test_group_importance.py` -- offline: group map covers 134 columns once, permutation determinism and joint shuffling, Δ and CI on a synthetic model where one group is decisive and one is noise, constant-group Δ 0, every Matrix refusal -- regression guard.
- [x] Run `runs/2026-12-03_group_importance`, then add results to `README.md` (Vietnamese) and `AGENTS.md` (English), run `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference run, when it completes, then README states for MLP and XGBoost which groups' permutation lowers ROC-AUC and recall with CIs excluding 0, the per-source picture, and for each 3a/3b variant contrast whether its CI excludes 0, with the caveat that permutation measures reliance of a fixed model, not value under retraining.

## Design Notes

Assignment of the 52 `FEATURE_NAMES` (extras map whole: `_link_features`→url, `_message_security`→header incl. its `mime_*`, `_html_features`→html, `_attachment_payload`→attachment):
- content: char_length, word_count, uppercase_word_ratio, exclamation_count, exclamation_in_subject, money_symbol_count, digit_ratio, subject_is_reply_or_fwd, urgency_keyword_count, sensitive_info_keyword_count, brand_keyword_count, generic_greeting, reward_scam_keyword_count.
- url: num_urls, num_unique_domains, num_ip_urls, num_shortened_urls, num_at_symbol_urls, num_https_urls, num_http_urls, num_suspicious_tld_urls, avg_url_length, max_url_length.
- header: from_domain_is_freemail, reply_to_differs_from_sender, display_name_brand_freemail_mismatch, num_recipients, from_display_name_length.
- html: num_anchor_href_mismatch, has_form_tag, has_script_tag, has_hidden_elements, is_image_only.
- attachment: num_attachments, has_executable_attachment, has_macro_attachment, has_archive_attachment, has_double_extension_attachment and the 14 `attachment_*` columns of `FEATURE_NAMES`.

Permuting columns of the scaled matrix keeps each column's marginal distribution, so a large drop means the fixed model relies on that group's joint information; correlated groups (e.g. url and html) can mask each other, which README must state.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_group_importance -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped; record the total.
- `.venv/Scripts/python.exe group_importance.py --output runs/2026-12-03_group_importance` -- expected: exit 0, status complete.

## Implementation Notes

- `--seeds N` is a count (permutation seeds 0..N-1, default 5); `--resamples` defaults to 1,000.
- Per-source tables are written at two levels: `dataset_group` (dataset_ablation.dataset_group; an unknown Source refuses) and raw `Source`.
- A constant group reuses the original score array, so every seed and resample gives Δ exactly 0; the row carries `Constant_on_test` and a `Note`.
- The 3a/3b input check hashes only `scores.csv.gz` and `results.csv` against `outputs_sha256` (per Boundaries), and also checks that the results.csv MLP thresholds equal the manifest thresholds.
- `variant_contrasts.csv` adds `Scores_identical` (arm scores byte-equal to the primary, e.g. E-PhishGen across header variants).
- The output folder is created only after every check passes; a crash after that leaves `run_config.json` with status `failed`.
- Reference run runs/2026-12-03_group_importance: 252 s, status complete; full root suite 323/324 passed, 1 skipped (QR), run concurrently with the reference run.
- After the review patch the reference was rerun into runs/2026-12-03_group_importance_r2 (249 s, status complete; every shared column of all four tables equal to the first run). The first run is superseded (pre-patch code hashes) and left untouched. Post-patch: tests.test_group_importance 16/16; full root suite 327 tests, OK (skipped=1, QR).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Evidence | Route |
|---|-------|---------|---------|----------|-------|
| 1 | blind, edge | README/AGENTS "8 of 252 dataset-group cells" | medium | permutation_by_source.csv has 126 Level=dataset_group rows (2 classifiers x 7 groups x 9 groups); 8 contain 0 | patch |
| 2 | blind | README omits the raw `source` level | low | 406 source cells, 165 CIs contain 0, smallest n = 6 (phishing1.mbox); the acceptance asks for the per-source picture | patch |
| 3 | blind | "redundant across groups" overclaims | medium | sum of single-group drops < joint drop is also explained by nonlinear/threshold saturation and cross-group interactions; no leave-one-in measurement exists | patch |
| 4 | blind | "XGBoost relies on doc2vec, url and header about equally" contradicts the table | medium | doc2vec ΔROC-AUC −0.028 [−0.031, −0.025] vs header −0.011 [−0.013, −0.010], disjoint CIs; MLP ranking is by ROC-AUC (by recall attachment > header) and unstated | patch |
| 5 | blind | Part (b) summary generalizes beyond manual_seed and ignores operating-point shifts | medium | rephrased body_only+sender ROC-AUC CI [−0.037, 0.0001] contains 0; body_only lowers FPR (manual_seed −0.108/−0.245), so part of the recall drop is a threshold shift | patch |
| 6 | blind | No caveat on class ratio of donor rows under whole-test permutation | low | 65,350 legitimate vs 13,048 phishing rows: phishing rows mostly receive legitimate values, which shapes Δrecall vs ΔFPR; CAVEATS and README silent | patch |
| 7 | blind | run_config groups first/last suggests contiguous ranges | low | url 107–186, html 117–233 overlap; groups are not contiguous | patch |
| 8 | blind | permutation_by_source.csv lacks Seeds and Bootstrap-seed columns | low | permutation_overall.csv has them; by_source rows built without them | patch |
| 9 | blind, verification-gap | Refusal branches beyond the Matrix untested (status, dataset, primary model, results.csv threshold, unknown Source, length/Class mismatch, seeds/resamples < 1) | medium | no test reaches these branches; deleting any guard keeps all 13 tests green | patch |
| 10 | blind | `except REFUSALS` ignores `claimed` | false | no Refused/ConfigMismatch can be raised after mkdir: every check (incl. check_cell) runs before the claim; permutation_tables/variant_contrasts raise none | reject |
| 11 | blind | check_external_run duplicates distilbert_external.check_external_run | low | two near-identical gates can diverge when one is edited; fix is a provenance comment | patch |
| 12 | blind | Spec Code Map line range for check_cell wrong, unused names listed | low | fix edits this build's spec | reject |
| 13 | blind | README tree lacks block_ablation.py, phishfuzzer_test.py, distilbert_external.py and their tests | low | pre-existing omission from earlier phases, not caused by this change | defer |
| 14 | blind | README reports no AP and no FPR CIs | low | FPR point values quoted without CIs although CSV has them (e.g. MLP doc2vec +0.182 [0.180, 0.184]) | patch |
| 15 | edge | Single-class or empty 3a/3b slice crashes after claim | false | every slice of the pinned 3a (all/en/non_en) and 3b (manual_seed/rephrased) runs holds both classes (variant_contrasts.csv n_legitimate/n_phishing > 0), and check_cell runs on each before the claim | reject |
| 16 | edge | Race between check_output and mkdir | low | single-user offline tool, no concurrent runs in practice; fix needs a lock | reject |
| 17 | edge | Constant group records 0 where base metrics are NaN in a single-class resample | low | 13,048 positives over thousands of clusters: a resample without a class does not occur in practice; fix adds a branch | reject |
| 18 | edge | evaluation_results.csv missing columns gives traceback, not exit 2 | low | loud failure on a file of the pinned run that has these columns; fix adds a guard | reject |
| 19 | edge | README omits E-PhishGen link_url FPR on slice all, which excludes 0 | low | variant_contrasts.csv: +0.0005 [0.0001, 0.0011]; acceptance asks whether each contrast's CI excludes 0 | patch |
| 20 | verification-gap | Part (a) cluster unit not pinned through run() | medium | RunTest never asserts Clusters / test_clusters; passing row ids instead of _group keeps all tests green | patch |
| 21 | verification-gap | 3b Original_ID cluster resampling checked only through the constant Unit label | medium | no assertion reads 3b Clusters; row resampling would pass | patch |
| 22 | verification-gap | Crash-after-claim status failed path untested | low | Implementation Notes promise status failed; no test injects a failure | patch |
