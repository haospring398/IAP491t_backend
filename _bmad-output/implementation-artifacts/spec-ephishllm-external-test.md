---
title: 'Phase 3a: frozen IAP and E-PhishGen detectors on E-PhishLLM'
type: 'feature'
created: '2026-11-25'
status: 'done'
route: 'dispatch'
review_loop_iteration: 0
baseline_commit: '939d277ce11dcf797f32c9006c98e03763ba2f51'
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Every IAP and E-PhishGen number so far comes from the IAP v6 split. We do not know how the detectors behave on LLM-written mail from a different generator than EPVME, and the most important question is how often they flag LLM-written legitimate mail.

**Approach:** Score frozen detectors on E-PhishLLM (pajola/e-phishGen 3ff53fb, ephishLLM.json, 16,616 emails, keys Subject/Body/Language/type). External data never enters training or threshold selection.
- IAP side: runs/2026-11-08_baseline_v6_local, the run 1b compared to. Its validation-selected MLP is primary; all 9 classifiers are scored at their manifest thresholds.
- E-PhishGen side: the 1b TF-IDF × {LR, NB, RF, LinearSVC, MLP} detectors. They are refitted exactly as in 1b and must reproduce runs/2026-11-24_ephishgen_tfidf/test_scores.csv.gz. They use the 1b validation thresholds; MLP is primary.
- Report FPR on legitimate mail (primary), recall on phishing, and threshold-free scores, for all emails, English only, and the other languages.

## Boundaries & Constraints

**Always:**
- New `download_ephishllm.py` fetches ephishLLM.json from raw.githubusercontent.com at commit 3ff53fb2ddeb09594b383406315d2ca47464c4e6.
  - It pins size 12,375,171 bytes and SHA-256 68158c010cc14effc2861ca2789c45acdf7ff3b27b5765e0c1b9a449b5050d20.
  - It writes atomically to the git-ignored external/ephishllm/, with a manifest.json recording URL, commit, hash and date.
  - A present file is re-verified offline and never re-requested. `--source <file>` imports a local copy, which must pass the same check.
  - The data is untrusted: parse it only as JSON and never execute anything from it.
- New `external_test.py` builds one minimal .eml per email with the stdlib `email` package. Both detectors read the same bytes. The E-PhishGen side gets subject and body through `ephishgen_iap.extract_fields`.
- Placeholder variants. These are emails only, never scored as attachments.
  - `strip` (primary): delete every `<<...>>` token of 1–40 characters. These appear only in phishing; for example `<<link>>` occurs 4,226 times. Leave `[...]` placeholders alone, since they occur in both classes.
  - `link_url` (diagnostic): replace link-like `<<...>>` tokens and link-like `[URL]`/`[Insert URL]` tokens in both classes with one constant `https://example.com/` URL, then strip the rest.
- Header variants:
  - `bare` (primary): only Subject, MIME-Version and Content-Type.
  - `envelope` (diagnostic): adds a constant From, To and Date on example.com/example.org.
  - The E-PhishGen fields must be identical across header variants; refuse otherwise.
- Remove overlap with IAP before scoring, and list every removed row in excluded.csv with its reason and the matched IAP RecordId/Source/split. Three checks:
  - exact: `preprocess.compute_dedup_key` against the `_dedup_key` column of the export metadata;
  - near: 8-token shingle containment of at least 0.8 against export `text_<split>.jsonl.gz`, using the normalisation of the scratchpad overlap_check.py with deterministic hashlib hashes;
  - internal duplicates: keep the first.
- Checks before any external score is written; refuse with exit 2 if any fails.
  - IAP: every run_manifest artifact hash matches, `pipeline_cache.preprocessing_signature()[0]` equals the manifest signature, and feature_names equal `preprocess.BASELINE_FEATURE_NAMES`.
  - IAP: re-extracting 200 seeded test emails from raw reproduces their data_X_test rows.
    - The 134 scaled engineered columns must match within atol 1e-5.
    - The 100 Doc2Vec columns are not gated by a tolerance. The primary MLP's labels at its manifest threshold must be identical for all 200 emails (ours versus stored).
    - Per email, record the max Doc2Vec difference, the max score difference for each of the 9 classifiers, and the label flips of the other 8 classifiers. These are recorded but do not gate.
    - Decision on 2026-11-25 (human): gensim seeds inferred vectors with Python `hash()`, and the IAP run was trained without a recorded PYTHONHASHSEED, so the Doc2Vec part cannot be reproduced exactly. Measured on 2,000 test emails, MLP flipped 0 labels under seed 0 and under seed 1.
    - External IAP scores come from PYTHONHASHSEED=0 only. README and manifest deviations must state that IAP scores depend on the hash seed. Do not measure a seed spread on E-PhishLLM.
  - IAP: every classifier on data_X_test reproduces TN/FP/FN/TP in evaluation_results.csv.
  - E-PhishGen: the 1b manifest is complete with a passed LinearSVC check, and the fields file hashes are verified.
  - E-PhishGen: refitted test scores are within 1e-6 of test_scores.csv.gz, and test labels at the 1b thresholds are identical.
- Write to runs/<YYYY-MM-DD>_external_test/ephishllm/. Its run_config.json pins:
  - the data, export, IAP-run and 1b hashes;
  - code hashes of external_test.py, ephishgen_iap.py, ephishgen_baseline.py, evaluate.py, preprocess.py, pipeline_cache.py and train.py;
  - library versions.
- Resume at stage level only on an exact config match, via `ephishgen_iap.claim_output`. Run with `.venv311` under PYTHONHASHSEED=0 (self re-exec).
- Show Wilson 95% intervals for FPR, recall and the rate of phishing flagged.

**Never:**
- Modify ephishgen_baseline.py, ephishgen_iap.py, dataset_ablation.py, preprocess.py, pipeline_cache.py, requirements.txt or any existing run.
- Commit external/.
- Select thresholds or models on external data.
- Save E-PhishGen pickles.
- Put these numbers in a table with numbers copied from the paper.
- Score PhishFuzzer here (phase 3b in deferred-work.md).

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | verified data, IAP run, 1b run, new output | scores.csv.gz, results.csv, results_primary.csv, excluded.csv, reproduction CSVs, manifest complete | N/A |
| Data drift | wrong hash or size of ephishLLM.json | nothing scored | exit 2 naming the file |
| Reproduction fails | any IAP or E-PhishGen check off tolerance | no external scores | exit 2; mismatch CSV written |
| Resume | same config, partial stages | finished stages skipped | other config: refuse folder |
| Short email | fewer than 8 tokens | kept; counted as `near_check_skipped` | N/A |

</frozen-after-approval>

## Code Map

- `runs/2026-11-08_baseline_v6_local/dumped_models/classification/run_manifest.json`:
  - holds selected_model MLP (threshold 0.01672…), 9 models with file and threshold, settings.feature_names (134), inference_epochs 30, preprocessing signature e6f1fd3e…, artifacts {relpath: sha256};
  - the same folder has the pickles, model_dbow.pkl and feature_scaler.pkl;
  - the run root has data_X_test.npy (float32, 78398×234), test_metadata.csv and evaluation_results.csv (TN/FP/FN/TP, Threshold). There is no root manifest.json.
- `pipeline_cache.py:39` `_process((raw,'features',False))` produces a dict with `_clean_text`.
- `preprocess.py:2540` `baseline_feature_vector`. `preprocess.py:80` `infer_document_vector(model, text, epochs)` is deterministically seeded.
- `train.py:262-269` sets the order Doc2Vec ⊕ scaler.transform(features).
- `evaluate.py:162-190` is the hash check template; plain pickle is fine after hashes pass. `evaluate.positive_scores` gives scores per model.
- `web/backend/adapter.py:340` `vector()` is a reference only; do not import web/.
- `artifact_store.verify_run` is incompatible with v6; do not use it.
- `ephishgen_iap.py`, reuse unchanged:
  - `extract_fields(raw)` (:359), `read_raw_file` (:323) to read test raw emails for the IAP reproduction check, `build_features` (:583), `build_models` (:592), `_variant` (:612), `train_and_score` (:633, discards models: write a local fit-and-predict that mirrors it), `claim_output`, `library_versions`;
  - 1b fields are `runs/2026-11-24_ephishgen_tfidf/fields_<split>.jsonl.gz` {RecordId, subject, text}; thresholds are in `validation_results.csv` (`threshold`); `test_scores.csv.gz` has columns RecordId, Source, Class, LR, NB, RF, SVM, MLP, where SVM is decision_function.
- `preprocess.py:2567` `compute_dedup_key`. The export metadata `_dedup_key` column is in runs/2026-11-08_features_v6/*_metadata.csv.
- `C:/Users/PC/AppData/Local/Temp/claude/39ecaf5a4f4ad051/cdf77a0c-ba47-4f2e-baeb-2f1d91d8ef99/scratchpad/overlap_check.py` holds the shingle normalisation to port. The scratchpad clone `ephish_src/repo/ephishLLM.json` is a valid `--source`.
- `download_ephishgen.py` sets the house style for downloader and manifest. `.gitignore:33` already has `/external/`.

## Tasks & Acceptance

**Execution:**
- [x] `download_ephishllm.py` -- pinned fetch, `--source` import, offline re-verify, manifest -- data provenance.
- [x] `external_test.py`:
  - CLI `--data --export --iap-run --tfidf-run --output [--workers]`;
  - stages: prepare (variants, .eml, overlap removal), checks, iap scores, ephishgen refit plus scores, metrics;
  - outputs per the matrix. results.csv has one row per Detector × Model × placeholder × header × Slice (all, en, non_en, it, de, other) with n, FP, FPR and CI, TP, recall and CI, precision, F1, ROC-AUC, AP, threshold, primary flag.
- [x] `tests/test_ephishllm_external.py`, offline and synthetic:
  - .eml builder (non-ASCII subject, bare has no From);
  - placeholder variants;
  - exact and near dedup;
  - Wilson;
  - metrics on hand data;
  - thresholds read, never chosen;
  - refusal on data hash, reproduction mismatch and foreign config;
  - resume.
- [x] `README.md` -- Vietnamese section: purpose, commands, outputs, variants, header disadvantage for IAP, LLM-favoured dataset caveat -- docs.
- [x] `AGENTS.md` -- Where-things-are entry, then `node web/scripts/sync-docs.mjs` -- docs.
- [x] `runs/<date>_external_test/ephishllm/` -- full run with `.venv311` (the orchestrating session launches it after review) -- results.

**Acceptance Criteria:**
- Given the full run, when it finishes, then results_primary.csv shows, for IAP MLP and E-PhishGen MLP on strip+bare, the legitimate FPR with CI and the phishing recall with CI for all, en and non_en, and manifest.json lists the excluded counts by reason.
- Given any detector, when thresholds are applied, then each one equals its manifest or 1b value byte-for-byte as a float.

## Implementation Notes

## Spec Change Log

## Review Triage Log

| # | Source | Finding | Verdict | Evidence | Route |
|---|--------|---------|---------|----------|-------|
| B1/E1/V-other | blind, edge, verif | Near check normalises the two sides differently (export text went through cleanText: negations, URL regex, artifacts; external uses near_tokens) | low | Real in principle, but re-measured on real data with the export's own cleaner (_process clean text, split): max containment still 0.118, 0 rows >= 0.5, so no 3a outcome changes; the fix would also contradict the frozen 'normalisation of overlap_check.py' rule. Phase 3b (PhishFuzzer, real overlaps with Nazario/CEAS/SpamAssassin) must tokenise both sides with the export's cleaner | reject |
| B2 | blind | README and comment cite the scratchpad overlap_check.py, which is not in the repo | low | README/SHINGLE comment point to a file a reader cannot see; direct rewording | patch |
| B3 | blind | No positive control for the near check and no unit test with URLs/negations | low | Same root cause as B1; positive control is a new in-run feature; rejected with B1 | reject |
| B4/E4 | blind, edge | CODE_FILES omits load_data.py, replicate_ephishgen.py, download_ephishllm.py | medium | iter_split_raw (load_data helpers), iap.rep.acquire_lock and dl.verify_file/pins run but are not hashed, so edits resume an old folder silently | patch |
| B5 | blind | E-PhishGen primary hardcoded to MLP | false | Frozen intent fixes MLP as primary and the pinned 1b run (hash-checked) selected MLP; the wrong-pair outcome cannot occur with pinned inputs | reject |
| B6 | blind | strip leaves <<...>> tokens longer than 40 chars | low | Real: 28 of 8,218 phishing (0.34%), none legitimate, keep a <<...>> token after strip; recall could shift by at most 0.34 pp; the 40-char bound is a frozen rule; disclosed in the phase report | reject |
| B7 | blind | No has_url / no_url slice | low | Feature request, not a defect; intent asks for language slices only | reject |
| B8 | blind | No paired comparison (McNemar/bootstrap) between detectors | low | The benchmark plan schedules bootstrap CIs and McNemar later | reject |
| B9 | blind | Spec missing from the diff; 3b deferred entry has source_spec none | false | The spec is the claims file, deliberately kept out of the diff; 3b was split in step 1 before any spec existed, which the workflow records as source_spec none | reject |
| B10 | blind | Measured claims (2,000-email flips, 4.4e-16, stage times) lack artifacts | low | README already labels them a diagnostic run outside the script; AGENTS gets the reference-run numbers after the full run | reject |
| B11/E5/E6 | blind, edge | download manifest keeps old retrieved/method after a fresh fetch; dest without manifest gets today's date; --source silently ignored when dest exists | low | write_manifest keeps previous retrieved/method whenever sha/url match, even after download or --source; direct corrections | patch |
| B12 | blind | One IAP preprocessing error fails the iap stage without naming the row | low | No preprocessing error on real data (diagnostic run completed); fix adds a branch | reject |
| B13 | blind | AGENTS root-test sentence does not say which venv ran test_ephishllm_external | low | Wording ambiguity in AGENTS.md; agent-context file | defer |
| B14 | blind | Missing tests: load_records schema refusal, download network error, link regex edge cases, re-exec | low | load_records schema refusal untested (direct test); network error and re-exec merged into V6/V3; ANGLE_LINK matching LinkedIn affects only the diagnostic link_url variant | patch |
| V1 | verif | Static refusals (IAP artifact hash, LinearSVC not passed, fields hash, export text hash) have no refusing test | medium | Pre-verified: every fixture keeps hashes consistent; deleting the checks keeps the suite green | patch |
| V2 | verif | Stage-output tamper on resume never exercised | medium | Pre-verified: no test edits a finished stage output | patch |
| V3 | verif | PYTHONHASHSEED=0 re-exec never run | medium | Pre-verified: RunTest presets PYTHONHASHSEED=0 | patch |
| V4 | verif | No value check of external scores against their variant | medium | Pre-verified: tests check counts and shapes, not that a variant's column holds that variant's score | patch |
| V5 | verif | E-PhishGen reproduction test is circular (reference built with refit_and_score) | medium | Pre-verified: build_world writes test_scores.csv.gz with et.refit_and_score instead of iap.train_and_score | patch |
| V6 | verif | download short-body, same-size hash mismatch and main network-failure paths untested | low | Pre-verified: only correct and oversized bodies are tested | patch |
| E2 | edge | All rows excluded gives an error exit, not a refusal | low | 0 rows excluded on real data; fix adds a guard | reject |
| E3 | edge | primary_label_flips counts rows with read/preprocess errors as flips | low | labels_match starts False for non-vectorised rows, so the summary miscounts them (gating unaffected); one-line fix | patch |
| E7 | edge | Data file hashed, then re-read for parsing (TOCTOU) | low | load_records calls verify_file then read_text; reading bytes once and hashing them is a simplification | patch |
| E8 | edge | PermissionError/OSError in setup escapes as a traceback | low | except catches FileNotFoundError only; widening to OSError is a direct correction | patch |

## Design Notes

- `bare` is primary because the user asked for a minimal .eml. Missing From/Date pushes IAP header features out of distribution, and `envelope` measures that cost.
- `strip` is label-neutral. `link_url` shows how much IAP gains when phishing carries a real-looking link, but it reintroduces a class-correlated signal, so it is diagnostic only.
- The E-PhishGen authors report that their trained detectors reach F1 0–0.73 on this set, while zero-shot LLMs mostly exceed 0.8. The dataset favours LLM-style detectors, so do not read it as a general robustness score.

## Verification

**Commands:**
- `.venv311/Scripts/python.exe -m unittest tests.test_ephishllm_external -v` -- all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- no new failures (nltk tests may skip).
- `.venv311/Scripts/python.exe download_ephishllm.py --source <scratchpad clone file>` -- verified, manifest written.
</content>
