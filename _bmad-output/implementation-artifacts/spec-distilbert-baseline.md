---
title: 'Phase 4a: fine-tuned DistilBERT baseline on the IAP v6 split'
type: 'feature'
created: '2026-12-01'
status: 'done'
baseline_commit: '91b74af414f886670f18aba8a146e2a4bd892030'
route: 'dispatch'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** IAP (Doc2Vec + 134 engineered features) has so far been compared only with the E-PhishGen TF-IDF pipeline. A fine-tuned transformer is the standard strong text-only baseline that a reviewer will ask for. Without one, the claim that IAP's features add value beyond the email text is untested against a modern model.

**Approach:** Fine-tune `distilbert-base-uncased` on the exact v6 split, using the same rows as 1b and IAP, and score test once.
- **Input text:** the 1b re-read fields `Subject` + body from runs/2026-11-24_ephishgen_tfidf/fields_<split>.jsonl.gz. These are hash-pinned and aligned to the export's RecordIds.
- **Selection on validation only:** the epoch checkpoint and the threshold, via evaluate.select_threshold.
- **Comparison partners on the identical test rows:**
  - IAP MLP of runs/2026-11-08_baseline_v6_local;
  - E-PhishGen 1b MLP.
- **Statistics:** paired cluster-bootstrap CIs and exact McNemar.

**Decisions (2026-12-01):**
- Training budget: max_length 512 tokens (head truncation) and 2 epochs; the epoch is selected on validation.
- Statistics helpers: the block-ablation work (block_ablation.py, its tests, spec and docs) is committed first, and the 4a script imports `cluster_weights`, `mcnemar_exact` and the weighted ROC-AUC/AP helper from block_ablation.py. They are not reimplemented.

## Boundaries & Constraints

**Always:**
- Run with the root .venv, which already has torch 2.10.0+cu128 and transformers 4.57.6 on an RTX 3060 6 GB.
  - requirements.txt stays byte-identical.
  - The training loop is plain PyTorch (no Trainer/accelerate), with fp16 autocast and seed 42 for Python, NumPy and torch.
  - GPU nondeterminism is disclosed; bit-exact reproduction is not claimed.
- Pretrained weights:
  - downloaded once from huggingface.co at a pinned commit revision into the git-ignored external/distilbert/, with SHA-256 pins for config.json, vocab.txt, tokenizer files and model.safetensors;
  - safetensors only, never pickle (`use_safetensors=True`);
  - a present copy is re-verified offline; loading is local_files_only.
- Validation and test inputs:
  - The script refuses (exit 2) unless the 1b manifest is complete and the fields files match its recorded hashes and the export's RecordId order.
  - The IAP comparison scores come from the IAP run's own MLP on its data_X_test, at its run_manifest threshold. The script refuses if the hashes or test RecordIds/labels differ.
- Outputs go to runs/<YYYY-MM-DD>_distilbert:
  - run_config.json pinning the export, 1b and IAP hashes, weight pins, hyper-parameters, code hashes, library and CUDA versions, and PYTHONHASHSEED;
  - per-epoch validation metrics;
  - the selected checkpoint saved as safetensors;
  - validation_scores and test_scores keyed by RecordId;
  - evaluation_results.csv and evaluation_by_source.csv in the 1b layout;
  - comparison_to_iap.csv;
  - paired_tests.csv, comparing DistilBERT − IAP MLP and DistilBERT − E-PhishGen MLP for ROC-AUC, AP, recall and FPR, with 95% CIs from 1,000 paired bootstrap resamples over test `_group` clusters (seed 0) and exact McNemar p.
- Resume: stage-level, through hashed sidecars (tokenized cache, epoch checkpoints, scores). Any config mismatch refuses the folder; a stale lock refuses.

**Never:**
- Edit preprocess.py, pipeline_cache.py, train.py, evaluate.py, ephishgen_*.py, dataset_ablation.py, external_test.py, phishfuzzer_test.py, requirements.txt or any existing run.
- Use test labels for any choice. Commit external/ or model weights. Put these numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | verified inputs and weights, CUDA available | all outputs above, run_config status complete | N/A |
| Weight file tampered | model.safetensors hash differs | nothing trained | exit 2 naming the file |
| 1b fields misaligned | RecordId order differs from export | nothing trained | exit 2 |
| IAP comparison mismatch | IAP test labels or RecordIds differ | DistilBERT scores kept; comparison and paired tests not written | exit 2 after scoring, reason recorded |
| No CUDA | torch.cuda.is_available() false | refuse unless --allow-cpu (tests only) | exit 2 |
| Resume | finished epochs and score sidecars present, same config | skips them; tampered sidecar refused | exit 2 |
| Empty subject and body | both empty | tokenized as an empty string, kept and counted | N/A |

</frozen-after-approval>

## Code Map

- `runs/2026-11-24_ephishgen_tfidf/` -- `fields_<split>.jsonl.gz` hold rows `{RecordId, subject, text}`. `fields_<split>.json` holds the counts and sha256. `manifest.json` records 1b status. The test split is 78,398 rows and train is 243,965 rows.
- `ephishgen_iap.py` -- reuse without editing:
  - `load_metadata(export)` (RecordId, Source, Location, Class, _dedup_key);
  - `load_fields(run, split, meta)` (alignment check);
  - `check_export(export)`, `claim_output`, `rep.acquire_lock`, `ConfigMismatch`, `positive_int`.
- `external_test.py` -- reuse without editing:
  - `check_iap_static(iap_run)` (IAP hashes, signature, thresholds);
  - `read_iap_thresholds`, `load_iap_model`, `check_tfidf_static`.
- `runs/2026-11-24_ephishgen_tfidf/test_scores.csv.gz` -- the E-PhishGen MLP test scores; the threshold is in `validation_results.csv` (see `external_test.read_ephishgen_thresholds`).
- `evaluate.py` -- `select_threshold`, `classification_metrics`, `validation_rank`, `positive_scores`.
- `block_ablation.py:372-465` (committed just before 4a) -- `cluster_weights`, `mcnemar_exact`, `paired_tests` and the weighted ROC-AUC/AP helper.
- `runs/2026-11-08_features_v6/test_metadata.csv` -- has a `_group` column for cluster bootstrap.
- `ephishgen_iap.py` evaluation_by_source / comparison_to_iap writers -- the layout to mirror.

## Tasks & Acceptance

**Execution:**
- [x] `download_distilbert.py` -- pinned revision fetch, SHA-256 verification, offline re-verify, manifest -- trusted weights.
- [x] `distilbert_baseline.py` -- input checks, tokenization cache, plain PyTorch fine-tuning with per-epoch validation, checkpoint selection on validation, threshold via evaluate.select_threshold, scoring, comparison and paired tests, resume, PYTHONHASHSEED=0 self re-exec -- the 4a run.
- [x] `tests/test_distilbert_baseline.py` -- offline tests on a tiny randomly initialised DistilBERT config (no download) with `--allow-cpu`: input refusals, weight pin refusal, threshold chosen on validation only, resume and tamper refusal, paired tests on synthetic scores, every matrix row.
- [x] Download the weights, then run the full job into `runs/<YYYY-MM-DD>_distilbert`.
- [x] `README.md`, `AGENTS.md` -- Vietnamese README section and an AGENTS entry with the reference results, then `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the real run, when it finishes, then run_config says complete, every choice traces to validation, and evaluation_results.csv, evaluation_by_source.csv, comparison_to_iap.csv and paired_tests.csv exist for the 78,398 test rows.
- Given an edit to any pinned input, when the script resumes, then it refuses before training or scoring.

## Implementation Notes

- Weights pinned at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`: SHA-256 of `model.safetensors` is the LFS oid published by the huggingface.co API; the other four files were cross-checked against the API's git blob SHA-1 when pinned (2026-12-01). The weights folder must hold only the five pinned files and `manifest.json`, because transformers may read extra files (e.g. `special_tokens_map.json`) at load time.
- Fixed hyper-parameters beyond the frozen decisions: batch 16, AdamW lr 3e-5, weight decay 0.01 (not on bias/LayerNorm), 6% linear warmup then linear decay, gradient clip 1.0, unweighted cross-entropy, eval batch 64. Epoch k shuffles with `default_rng(42 + k)` and reseeds torch with 42 + k, so an interrupted run resumes from the start of the unfinished epoch.
- Resume state (AdamW moments, GradScaler) is stored as safetensors + JSON, never pickle, and deleted once every epoch is done.
- Tokenization speed-up: texts longer than 16,384 characters are cut at the last space/tab/CR/LF before that point; if the head yields more than 510 tokens it is used, else the whole text is tokenized. This is exactly `tokenizer(text, truncation=True, max_length=512)` (unit test; 0 differences on 3,300 real validation texts including the 300 longest).
- Lone surrogates in the 1b fields are replaced by U+FFFD (the Rust tokenizer cannot take them; the BERT normalizer deletes U+FFFD); the count per split is recorded (0 on the v6 split).
- The IAP RecordId/label alignment check runs after scoring (I/O matrix); the IAP artifact hashes, signature and the E-PhishGen inputs are checked before anything is written. The IAP MLP rescored on data_X_test must also reproduce the TN/FP/FN/TP of its evaluation_results.csv.
- `run_config.json` holds `{config, status, ...}`; `ephishgen_iap.claim_output` was not reused because it stores the bare config and compares the whole file, which leaves no room for the status the acceptance criteria require.

## Spec Change Log

## Review Triage Log

Iteration 0 (2026-12-01). Policy for this pass: `distilbert_baseline.py` and `download_distilbert.py` stay byte-identical, because `runs/2026-12-01_distilbert/run_config.json` pins their SHA-256 (`code_sha256`); a low-severity code fix would desynchronise the reference run from the committed code. Patches touch only `tests/test_distilbert_baseline.py` (not in CODE_FILES) and README.md.

| ID | Finding | Verdict | Evidence | Route |
|----|---------|---------|----------|-------|
| V1 | `iap_partner` TN/FP/FN/TP and label-mismatch branches untested | medium | Pre-verified gap: the only IAP mismatch test changes a RecordId; the data_X_test edit is caught earlier by `check_iap_static`; IAP evaluation_results.csv is not a manifest artifact, so on a new folder this branch is the only guard. | patch |
| V2 | comparison_to_iap.csv / paired_tests.csv values and partner wiring untested | medium | Pre-verified gap: `test_full_run_outputs` checks only shape, names, resamples, seed, clusters; swapping partner thresholds or scores would pass. | patch |
| V3 | Resume restore of AdamW state, global_step, GradScaler not checked for effect | medium | Pre-verified gap: interrupted-run test checks only which epoch retrains and the final status; the scaler branch never runs on CPU. | patch |
| V4 | Lone-surrogate replacement never exercised | low | Pre-verified gap; 0 such rows on the v6 split, so the reference run does not depend on it. Filed disposition defer. | defer |
| V5 / B9 | Hard-killed download leaves `model.safetensors.part`, refused as unpinned with no delete hint | low | download() removes .part on any Python unwind (download_distilbert.py:113,182); only a hard kill leaves it, and the refusal names the file. One-time download; fix adds a branch and would change a pinned code file. | reject |
| B1 | "Indistinguishable from IAP" holds only at one operating point | false | README scopes it to "ở ngưỡng làm việc" and paired-tests threshold-free ROC-AUC and AP as well; the argmax point is reported separately. | reject |
| B2 | README per-source bullet omits Ling.csv FPR regression | low | comparison_to_iap.csv: Ling.csv FPR 0.0150 vs IAP 0.0043 (n 468); the bullet lists only Enron as worse. Direct doc correction. | patch |
| B3 | "IAP's remaining advantage is cost: CPU training, no GPU" is unmeasured | low | No IAP timing reported; IAP Doc2Vec vectorizing alone took 1.64 h in block ablation. Direct doc correction. | patch |
| B4 | Ranking claim ignores training variance | false | README already states the CIs reflect only test sampling with model and threshold fixed, and that the run is one seed on non-deterministic GPU kernels; AGENTS says "one seed". | reject |
| B5 | No deferred follow-ups for DistilBERT on external sets, ablation, seeds | false | Not a defect in this change; the README states the run says nothing about transfer. Raised to the user as a possible next step. | reject |
| B6 | On comparison_refused the E-PhishGen comparison is dropped too | low | Matches the frozen matrix ("comparison and paired tests not written"); the case never occurred; separating partners adds branches. | reject |
| B7 | AGENTS entry lacks a "never edit the pinned files for it" rule | low | Same gap as 3b review B10; the fix edits AGENTS.md. | defer |
| B8 | Git blob SHA-1 cross-check of the 4 small weight files is not stored | low | SHA-256 pins are stored and verified; storing SHA-1 would change `pins_record` and the run config. | reject |
| B10 | 16,384-character cut "exactly equal" only sample-backed | false | Cut is at a space/tab/CR/LF, which BertPreTokenizer always splits on, and per-word normalization/WordPiece are local, so the first 510 tokens of the head equal those of the full text whenever the head yields more than 510 (else the full text is re-tokenized). | reject |
| B11 | fp16 autocast scoring quantizes margins near the threshold | low | Ties are scored identically on validation and test (>= rule); effect on ROC-AUC/AP negligible; fix needs a code change and rerun. | reject |
| B12 | Run folder size (990 MB) undocumented | low | du: checkpoints 511 MB, selected_model 256 MB, tokens 215 MB. Direct README addition. | patch |
| B13 | DEVIATIONS hard-codes "Same 78,398 test rows" | low | Accurate for the only real run; editing the string changes the pinned code hash. | reject |
| B14 | Acceptance "any pinned input edit refuses on resume" untested for weights, 1b fields, code hash | low | Code refuses (check_inputs re-verifies weights and fields; config compares code_sha256) but the resume subtests cover only 3 inputs. Test-only extension. | patch |
| B15 | Spec front matter still in-review, logs empty | false | Workflow state during review; set to done at step 5. | reject |
| B16 | README tree omits block_ablation.py, phishfuzzer files and their tests | low | Pre-existing from earlier commits, not caused by 4a. | defer |
| B17 | AGENTS entry drops README's McNemar-independence caveat | low | Fix edits AGENTS.md. | defer |
| E1 / E9 | Unreadable or unparsable input raises a traceback (exit 1) instead of exit 2 | low | Fails loudly before anything is written (lock is None, status untouched); needs a corrupted pinned file; fix adds a guard to a pinned code file. | reject |
| E2 | Two processes racing on the same new folder | low | Single-user manual runs; fix reorders claim/lock in a pinned file. | reject |
| E3 | Resumed invocation keeps stale refusal/error/traceback keys in run_config.json | low | update_state merges; after a failed-then-resumed run, status complete coexists with an old traceback. Status stays authoritative; fix changes a pinned code file. | defer |
| E4 | Resume on CUDA leaves AdamW `step` on GPU (per-step host sync) | low | torch keeps `step` where loaded for non-capturable AdamW: speed only, resume path only, never taken by the reference run. | reject |
| E5 | Deleting epoch_1.json while epoch 2 remains retrains epoch 1 before refusing | low | Requires manual tampering; it still refuses. | reject |
| E6 | IAP evaluation_results.csv lacking TN/FP/FN/TP gives failed, not comparison_refused | low | That file is hash-pinned in the config; requires a malformed IAP run; fails loudly. | reject |
| E7 | ZeroDivisionError if elapsed is 0 at a progress log | false | Logs only after at least one forward/backward step; Python 3.11 on Windows uses a sub-microsecond clock. | reject |
| E8 | Non-dict manifest.json crashes download_distilbert.main | low | Requires a hand-corrupted manifest; fails loudly. | reject |

## Design Notes

Text = `subject + "\n\n" + text`, head-truncated to the token budget. The epoch is selected by validation AP, with ties broken by the earlier epoch. The threshold uses evaluate.select_threshold (maximum recall at precision ≥ 0.9, F2 fallback) on that checkpoint's validation scores, exactly as for IAP and 1b.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_distilbert_baseline -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- expected: only the QR test skipped.
- `.venv/Scripts/python.exe distilbert_baseline.py --output runs/<YYYY-MM-DD>_distilbert` -- expected: exit 0, status complete.
