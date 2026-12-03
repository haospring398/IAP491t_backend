---
title: 'Header/link-stripping augmentation for IAP training, scored once on v6 test and the 3a/3b external sets'
type: 'feature'
created: '2026-12-03'
status: 'done'
route: 'dispatch'
baseline_commit: '110e77e511fda86242955aaca2b0cd7aad3453d1'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** IAP collapses on mail without headers or links (3a strip+bare en recall 0.324; 3b body_only+bare manual_seed ROC-AUC 0.399), and group_importance shows it relies on header and URL columns, but nothing tests whether training on such mail removes that weakness without losing in-distribution performance.

**Approach:** New `augment_training.py`: build a new feature export from v6 in which train emails are transformed (headers stripped, links removed, or both), retrain with the unmodified `train.py --from-features`, then score v6 test, transformed v6 test copies and the 3a/3b sets once with a configuration fixed in this spec, and compare with the frozen IAP run by paired bootstrap.

## Boundaries & Constraints

**Always:**
- Transforms on raw email bytes (`email` compat32, re-serialized): `strip_headers` keeps only top-level Subject, MIME-Version, Content-Type, Content-Transfer-Encoding (like 3a/3b `bare`; removes From/Sender, To, Date, Received, Reply-To, Return-Path, Message-ID, authentication and X- headers); `strip_links` deletes every `preprocess.URL_REGEX` match in text/plain and text/html parts, href/src values included; `both`. Attachments and other MIME parts unchanged. A row whose transform fails keeps its original features and is listed in `augmentation.csv`.
- Decision Q1 (human, 2026-12-03): replace, not add. Each train row is transformed with probability 0.5 (none/strip_headers/strip_links/both = 0.5/0.167/0.167/0.167), drawn per row from `np.random.default_rng(0)`; train stays 243,965 rows with the same RecordIds and labels.
- Decision Q2 (human, 2026-12-03): validation and test files are copied byte-identical from v6 (no transform); selection and thresholds stay on original validation (`train.py`).
- Stage `build-export` (.venv311): re-read raw rows with `ephishgen_iap.iter_split_raw`, refuse on a missing file or `compute_dedup_key` mismatch (exit 2, `reread_failures.csv`); gate: 1,000 untransformed train rows (default_rng(0)) re-extracted with `pipeline_cache._process` must equal the export features (atol 1e-5) and text, else exit 2 naming .venv311. Writes `runs/<date>_augment_export` with a regenerated `features_manifest.json` (same preprocessing and feature_names, new file hashes), `augmentation.csv` (RecordId, transform, changed, error), and `test_transformed/<transform>/features.npy, text.jsonl.gz` for every test row.
- Then `train.py --from-features runs/<date>_augment_export --output runs/<date>_augment_train` (root .venv, PYTHONHASHSEED=0), `evaluate.py --run` on it, and `external_test.py` / `phishfuzzer_test.py` with `--iap-run` = the new run and the default `--export` (v6), into `runs/<date>_external_test_augment/{ephishllm,phishfuzzer}`. Each external set is scored once; no setting is changed after seeing 3a/3b results.
- Stage `compare` (.venv311, PYTHONHASHSEED=0 self re-exec): new vs frozen IAP (`runs/2026-11-08_baseline_v6_local`), MLP primary plus each run's selected model, each at its own run_manifest threshold: (1) v6 test ΔROC-AUC, ΔAP, ΔRecall, ΔFPR with 1,000 `_group` cluster resamples, seed 0 (`ba.cluster_weights`, `ba.WeightedArm`) and `ba.mcnemar_exact`; (2) the same on each transformed test copy (frozen model vectorized with `et.IapVectorizer`); (3) every 3a/3b variant and slice (3a unit row; 3b Original_ID on Phishing ∪ Valid), ΔROC-AUC/ΔRecall/ΔFPR, after checking both external runs keep identical rows and each arm equals its results.csv cell. Writes `in_distribution.csv`, `transformed_test.csv`, `external_contrasts.csv`, `run_config.json`.
- Every stage writes only a new or empty folder; `run_config.json` pins input hashes, code hashes, libraries, PYTHONHASHSEED and the transform rule.

**Never:**
- Edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, ephishgen_*.py, distilbert_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py, deployment_cost.py, group_importance.py or requirements.txt.
- Use 3a/3b or v6 test for any selection; retrain or rescore after seeing external results; present transformed-test numbers as external evidence; put numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full build | v6 export | new export accepted by `train.py` `load_exported_features`; validation/test hashes equal v6 | N/A |
| Re-read fails | missing raw or dedup mismatch | reread_failures.csv only | exit 2 |
| Env mismatch | untransformed re-extraction ≠ export | nothing else written | exit 2 naming .venv311 |
| Transform fails | malformed MIME | original row kept, error in augmentation.csv | N/A |
| No link / no header | plain mail without URLs | row unchanged, `changed` false | N/A |
| Compare misaligned | external runs keep different rows, or arm ≠ results.csv | nothing written | exit 2 |
| Output not empty | existing folder | nothing written | exit 2 |

</frozen-after-approval>

## Code Map

- `train.py:200-203,290-344` -- export layout (features/labels/text/metadata per split, `features_manifest.json` with per-file SHA-256) and `load_exported_features` checks (no dedup/re-split; extra or changed train rows accepted). `--feature-set full` required by external_test.
- `pipeline_cache.py:39-61` `_process((raw_bytes, 'features', False))`, `preprocess.baseline_feature_vector`; encode str raws utf-8 `surrogatepass` (`pipeline_cache.py:95`); `external_test._iap_features` is a per-email wrapper.
- `ephishgen_iap.py:421-460` `iter_split_raw(meta)` yields (index, raw, error); `compute_dedup_key`; re-read ~400 s per split plus ~10 min malspam scan.
- `external_test.py:243-265` `build_eml` (bare/envelope), `:518-551` `check_iap_static`, `:602` `IapVectorizer`, `:627` `load_iap_model`, `:633-733` reproduction (200 test rows vs `data_X_test`) and confusion checks: they need the new run's `evaluation_results.csv` and unchanged test rows. `--export` must stay v6 (1b `export_sha256`).
- `distilbert_external.py` `paired_slices`, `check_cell`; `group_importance.py` `load_variant_arms` pattern for reading 3a/3b arms.
- `block_ablation.py:374-425` `WeightedArm`, `cluster_weights`, `mcnemar_exact`, `BOOTSTRAP_*`.
- v6 sizes: train 243,965 (42,889 positive), validation 78,662, test 78,398 (13,048). Export features stage took 2,786 s for 401,025 rows with 4 workers; frozen run training ~4 h 13 min.

## Tasks & Acceptance

**Execution:**
- [x] `augment_training.py` -- transforms, `build-export`, `compare`, CLI `build-export --output [--export --workers]`, `compare --augment-run --iap-run --external-augment --ephishllm-run --phishfuzzer-run --output` -- the experiment.
- [x] `tests/test_augment_training.py` -- offline: each transform on hand-built multipart/HTML mail, `changed` flag, deterministic choice, synthetic export accepted by `train.load_exported_features`, every Matrix refusal, compare on synthetic runs -- regression guard.
- [x] Run build-export, train, evaluate, both external tests and compare; document in `README.md` (Vietnamese) and `AGENTS.md` (English); `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference runs, when compare completes, then README states for MLP the v6 test, transformed-test and 3a/3b primary-variant deltas with CIs, whether in-distribution recall/FPR changed, and that 3a/3b were scored once with the pre-fixed configuration.

## Verification

**Commands:**
- `.venv311/Scripts/python.exe -m unittest tests.test_augment_training -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped.

## Implementation Notes

- First build-export attempt `runs/2026-12-03_augment_export` refused (1,154 dedup-key mismatches, mostly body-less EPVME header attacks): `compute_dedup_key(raw bytes)` differs from the pipeline_cache identity stage, which hashes the parsed message (`str(msg)`) when there is no body. Fixed by computing the key on `preprocess._parse_email(raw)`, with a regression test; the refused folder is left untouched and the reference export is `runs/2026-12-03_augment_export_r2`.
- 6 train and 12 test-copy transforms failed (compat32 re-serialization of 8-bit headers, one iso2022_jp part); those rows keep their original features and carry the error, as the spec requires.
- Both runs selected MLP, so compare reports only the MLP − MLP comparison (the `selected` pair is emitted only when a run selects another model).
- compare has an optional `--augment-export` (default: the run's `settings.features_from`) and `--workers` for Doc2Vec inference; 3b slices are the non-spam `pf.SLICES` × all/en on Phishing ∪ Valid; McNemar is also reported for the external contrasts.
- Reference runs: runs/2026-12-03_augment_export_r2, runs/2026-12-03_augment_train, runs/2026-12-03_external_test_augment/{ephishllm,phishfuzzer}, runs/2026-12-03_augment_compare (results in README and AGENTS.md).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Route | Evidence |
|---|---|---|---|---|---|
| 1 | verification-gap | `paired_rows` CI direction/pairing, `CI_excludes_0` and McNemar counts never asserted | medium | patch | Pre-verified: tests assert only point values and `Delta`; flipping draws or unpairing weights passes. |
| 2 | verification-gap | `augmentation_summary` / test-copy summary counts never compared with `augmentation.csv` / `rows.csv` | medium | patch | Pre-verified: no test reads `summary`; README/AGENTS quote these counts. |
| 3 | verification-gap | Text half of the build-export environment gate untested | medium | patch | Pre-verified: only the feature half is perturbed; dropping `text != gate_texts[i]` passes. |
| 4 | verification-gap | Most compare input refusals (test alignment, export test_metadata, unchanged-row, external config/threshold/variant rows) untested | medium | patch | Pre-verified: no test reaches `augment_training.py:779-787,803-806,904-917`. |
| 5 | verification-gap | Parallel `vectorize` pool branch (always used by real runs) never run; its check only records | medium | patch | Pre-verified: tests use `workers=1` and 6 test rows, so only the single-process branch runs. |
| 6 | blind | Spec untracked, status in-review, empty triage log | false | reject | The spec is committed in step-05 with status done; in-review is the current workflow state and this log is being written now. |
| 7 | blind | compare never checks that the augmented run was trained from the given export (a run retrained elsewhere or an explicit `--augment-export` passes) | medium | patch | `check_augment_export` compares only `test_metadata.csv`, identical in every v6-derived export; the run manifest records `settings.features_from` (`runs\2026-12-03_augment_export_r2`) but compare never compares it with an explicit `--augment-export`. |
| 7b | edge | Explicit `--augment-export` differing from the run's `settings.features_from` is accepted (same root cause as 7) | medium | patch | Same evidence as 7: the only link checked is `test_metadata.csv`, identical across v6-derived exports. |
| 8 | blind | First CAVEAT says the runs differ "only in its train rows" | medium | patch | The frozen run was trained without a recorded PYTHONHASHSEED, the new run under 0; gensim training/inference is hash-seed dependent (unchanged-row Doc2Vec drift up to 0.41 in `vectorization_checks`). |
| 9 | blind | In-distribution ranking "cost" attributed to augmentation without seed spread | medium | patch | E3 MLP test ROC-AUC across seeds 42/43/44 spans 0.99912–0.99937 and AP 0.99645–0.99743 (`runs/2026-11-09_dataset_ablation/reference*/test_overall.csv`), so ΔROC-AUC −0.00024 and ΔAP −0.0012 are within seed spread; CIs cover test sampling only. |
| 10 | blind | Frozen arm on transformed copies mixes re-inference drift with the transform; AGENTS omits the 0.41 drift | low | defer | Drift is real (0.33–0.41 on unchanged rows) but earlier re-inference checks gave 0 label flips (3a 200/200, cost 1,000 rows, score diff ≤ 0.0063); README states it; the fix left is AGENTS wording or a new identity-control arm. |
| 11 | blind | Transformed-test deltas cover unchanged rows too (strip_links changes 35%) | low | patch | `Changed_rows` 27,601 / 78,398 for strip_links; README does not say deltas are over all rows. One-sentence doc correction. |
| 12 | blind | strip_links leaves link evidence (non-`https?://`/`www.` forms, empty href, Subject/List-Unsubscribe URLs) | low | patch | Implemented as specified (URL_REGEX on text parts); README should say what is not removed. One-sentence doc correction. |
| 13 | blind | No class/source breakdown of changed rows | low | patch | augmentation.csv × train_metadata: strip_links changes 70.9% of phishing vs 25.2% of legitimate rows; strip_headers leaves 2,162 rows unchanged (Enron.csv 1,608, EPVME 276, Ling.csv 254: header-less sources). Direct doc addition. |
| 14 | blind | AGENTS reports transformed-test FPR in one direction only | low | defer | AGENTS sentence is accurate but partial (frozen strip_headers FPR 0.110 → new 0.043; both 0.029 → 0.048); README table has both; fix edits AGENTS. |
| 15 | blind | Threshold conclusion names no remedy | low | patch | README names the miscalibration but not that Decision Q2 leaves no transformed validation for a diagnostic recalibration; one-sentence doc addition. |
| 16 | blind | Transform-error account incomplete (iso2022_jp, per-copy split, untested real failure) | false | reject | All 6 train errors in augmentation.csv are `UnicodeEncodeError: 'ascii'` as README says; "12 errors in total" for the test copies is accurate; the iso2022_jp note concerns a test copy. |
| 17 | blind | README stars many cells without a multiple-comparison caveat | low | patch | "No multiple-comparison correction" is only in run_config CAVEATS; one-sentence README addition. |
| 18 | blind | `process_split` docstring return value and `--workers` examples disagree with code | low | patch | Returns `(handled, stop)`; CLI default is `iap.default_workers()`; direct docstring correction. |
| 19 | blind | Frozen spec text says `compute_dedup_key` mismatch while code keys the parsed message | low | reject | Fix would edit this build's spec; the deviation is recorded in Implementation Notes. |
| 20 | edge | uuencode text part with a URL is written back decoded under a uuencode header | low | reject | Real only for uuencoded text parts containing URLs, not met in the reference export's error list; fix adds a branch. |
| 21 | edge | Root part with Content-Disposition attachment loses it under strip_headers | low | reject | Spec fixes the keep list to the four headers (like 3a/3b bare); single-part attachment messages are rare; fix deviates from the spec. |
| 22 | edge | Envelope line ending differing from the body changes linesep | maybe-false | reject | Would need a raw row whose mbox envelope and body line endings differ; even if true only body statistics of that row shift (low). |
| 23 | edge | Output nested inside the default-resolved export not refused | low | reject | Needs a user to point --output inside the export folder; fix adds a guard. |
| 24 | edge | Single-class external slice gives NaN CIs | false | reject | 0 of 240 rows in `external_contrasts.csv` have NaN CIs; every pinned slice has both classes. |
| 25 | edge | Selected non-MLP model missing from scores.csv.gz raises a traceback | false | reject | external_test.py writes an `IAP:<model>` column for all 9 classifiers, so any selected model has its column. |
| 26 | edge | outputs_sha256 lacking test_transformed entries skips hash checks | low | reject | Only reachable by hand-editing run_config.json, which build-export always writes with those entries; fix adds a guard. |
