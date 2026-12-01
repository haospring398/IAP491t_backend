---
title: 'Phase 4a-ext: frozen DistilBERT on the E-PhishLLM and PhishFuzzer external sets'
type: 'feature'
created: '2026-12-01'
status: 'done'
baseline_commit: '8ec0bcf84319adeb2646fb00e7598ec524810c86'
route: 'dispatch'
review_loop_iteration: 1
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** On the v6 test split, the 4a DistilBERT matches IAP MLP. The earlier phases asked whether results hold on new sources. Without external scores, the 4a result cannot be read as more than in-distribution.

**Approach:** Score the frozen DistilBERT on the kept rows of the 3a and 3b runs, using exactly the `.eml` variants in their `emails.zip`. Use its validation threshold. Report the same slices and metrics as 3a/3b, next to IAP MLP and E-PhishGen MLP taken from those runs' own outputs.

- **Frozen DistilBERT:** `runs/2026-12-01_distilbert`, `selected_model/` at the threshold in its `run_config.json` (0.000154).
- **3a run:** `runs/2026-11-25_external_test/ephishllm`.
- **3b run:** `runs/2026-12-01_external_test/phishfuzzer`.

**Decisions (2026-12-01):**
- Paired tests are included, on the primary variant only (3a strip+bare, 3b urls+sender):
  - comparisons: DistilBERT − IAP MLP and DistilBERT − E-PhishGen MLP;
  - metrics: ROC-AUC, recall and FPR;
  - 95% CIs from 1,000 bootstrap resamples (seed 0), plus exact McNemar p;
  - 3a slices `all`, `en` and `non_en`, resampling rows;
  - 3b slices `manual_seed` and `rephrased` (Language `all`), resampling seed clusters (`Original_ID`; a seed is its own cluster).
  - Reuse the `block_ablation.py` helpers.
- One spec covers both datasets. The user accepted the risk of a spec of about 2,000 tokens.

## Boundaries & Constraints

**Always:**
- Read-only inputs, each checked before anything is written (exit 2):
  - the 4a run (status complete; `selected_model/model.safetensors` hash equals its recorded checkpoint hash);
  - the 3a/3b runs (manifest status complete; `emails.zip`, `rows.csv`, `scores.csv.gz` and `results.csv` match `outputs_sha256`);
  - the weights folder (`download_distilbert.verify_folder`).
- Text = `subject + "\n\n" + text` from `ephishgen_iap.extract_fields` on each `.eml`, exactly as E-PhishGen read it in 3a/3b.
  - Fields must be identical across header variants, else refuse.
  - Score once per placeholder (3a) or URL variant (3b), and copy across header variants, like E-PhishGen.
  - Tokenize and score with the unchanged `distilbert_baseline` helpers.
- Reproduction gate before external scoring: rescore the v6 test split from the 4a run's hash-checked `tokens/test.npz` with the same `predict_margins` on CUDA.
  - Require 0 label flips at the threshold against its `scores/test.npz`.
  - Record max |Δmargin|.
- Metrics:
  - 3a: `external_test.rate_metrics` over its `SLICES` × 4 variants.
  - 3b: `phishfuzzer_test.slice_metrics` over its `SLICES` × `LANGUAGES` × 4 variants, with `seed_agreement` against DistilBERT's own seed scores.
- Outputs:
  - one new `runs/<YYYY-MM-DD>_distilbert_external/` with `ephishllm/` and `phishfuzzer/` subfolders;
  - in each subfolder: `scores.csv.gz`, `results.csv`, `results_primary.csv`, `comparison.csv` (DistilBERT, IAP MLP and E-PhishGen MLP side by side per variant × slice, partner rows copied from that run's `results.csv`) and `paired_tests.csv` (partner scores read from that run's `scores.csv.gz`, aligned by row and variant);
  - `run_config.json` pinning inputs, code hashes (the new script plus every imported module), library/CUDA versions and `PYTHONHASHSEED`, with status;
  - self re-exec under `PYTHONHASHSEED=0`; root `.venv`; resume per dataset subfolder through hashed sidecars; config mismatch or stale lock gives exit 2.

**Never:**
- Edit:
  - `distilbert_baseline.py`, `download_distilbert.py`, `external_test.py`, `phishfuzzer_test.py`, `download_ephishllm.py`, `download_phishfuzzer.py`;
  - `ephishgen_*.py`, `block_ablation.py`, `preprocess.py`, `pipeline_cache.py`, `train.py`, `evaluate.py`;
  - `requirements.txt` or any existing run.
- Re-filter rows, change slices, or pick a threshold on external data.
- Put these numbers in a table with numbers copied from a paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | verified inputs, CUDA | both subfolders complete, status complete | N/A |
| 3a/3b output tampered | `rows.csv` or `emails.zip` hash differs from manifest | nothing scored | exit 2 naming the file |
| 4a checkpoint tampered | `selected_model` hash differs | nothing scored | exit 2 |
| Reproduction fails | any test label flip at the threshold | no external score written, mismatch recorded | exit 2 |
| Fields differ across headers | an `.eml` pair differs in subject/body | nothing scored for that dataset | exit 2 |
| No CUDA | `cuda` unavailable | refuse unless `--allow-cpu` (tests only) | exit 2 |
| Resume | finished dataset subfolder, same config | skipped; tampered sidecar refused | exit 2 |

</frozen-after-approval>

## Code Map

- `distilbert_baseline.py` -- import unchanged:
  - `compose`, `SURROGATE`, `load_tokenizer`, `encode_texts`, `predict_margins`, `probabilities`, `load_tokens`, `load_scores`, `record_ids_sha256`, `library_versions`, `pick_device`, `acquire_lock`, `update_state`, `Refused`;
  - `HYPERPARAMETERS` (max_length, char_window, eval_batch_size, fp16).
  - Load `selected_model/` with `AutoModelForSequenceClassification.from_pretrained(..., local_files_only=True, use_safetensors=True)`. Load the tokenizer from `external/distilbert`.
- `runs/2026-12-01_distilbert/run_config.json` -- `status`, `threshold.threshold`, `selected_epoch`, `selected_model['model.safetensors']`, `tokens.test.sha256`, `test_scores.sha256`, `outputs_sha256`.
- `external_test.py` -- reuse unchanged:
  - `VARIANTS`, `PLACEHOLDERS`, `HEADERS`, `PRIMARY_VARIANT`, `SLICES`, `slice_mask`, `rate_metrics`, `read_emails(path, rows)`, `_fields_batch`, `parallel_map`, `refuse_overlapping_output`;
  - rows.csv columns `row,type,Language,Slice,kept`.
- `phishfuzzer_test.py` -- reuse unchanged:
  - `VARIANTS`, `URL_AXIS`, `HEADER_AXIS`, `PRIMARY_VARIANT`, `SLICES`, `LANGUAGES`, `slice_mask(part, slice, subslice)`, `slice_metrics(types, scores, threshold, seed_scores)`, `read_rows`, `read_emails`, `ROW_COLUMNS`;
  - mirror its `results_table` seed-score mapping via `Original_ID`.
- 3a/3b `manifest.json` -- `status`, `outputs_sha256`, `thresholds`, `primary_models` (both MLP).
- `block_ablation.py` -- `cluster_weights`, `mcnemar_exact`, `WeightedArm` (weighted ROC-AUC/recall/FPR), `PAIRED_METRICS`. Follow the `paired_tests` pattern of `distilbert_baseline.py`: the same cluster draws for every arm, each arm at its own threshold.
- 3a/3b `scores.csv.gz` -- partner columns `IAP:MLP` and `EPhishGen:MLP`, keyed by `row` (3a) or `No.` (3b) plus the variant columns.

## Tasks & Acceptance

**Execution:**
- [x] `distilbert_external.py` -- input checks, reproduction gate, field extraction and tokenization, scoring, metrics and comparison tables, resume -- the run.
- [x] `tests/test_distilbert_external.py` -- offline tests on a tiny random DistilBERT on CPU, with synthetic 3a/3b-shaped runs; every matrix row.
- [x] Run into `runs/<YYYY-MM-DD>_distilbert_external`.
- [x] `README.md`, `AGENTS.md` -- Vietnamese README section and an AGENTS entry with the reference results; then `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the real run, when it finishes, then every kept 3a (16,616) and 3b (3,001) row has a DistilBERT score in each variant. Each `comparison.csv` partner value must equal the same cell of that run's `results.csv`.
- Given an edit to any pinned input or imported module, when the script resumes, then it refuses before scoring.

## Implementation Notes

- Inference settings (max_length, char_window, eval_batch_size, fp16_autocast) are read from the 4a run's recorded `config.hyperparameters` (equal to `distilbert_baseline.HYPERPARAMETERS` for the reference run), so tokenization matches the frozen model's training.
- Field identity across header variants reuses `external_test.external_fields` / `phishfuzzer_test.external_fields` unchanged (they raise `ConfigMismatch`, exit 2).
- Paired tests call `distilbert_baseline.paired_tests` unchanged and keep only ROC-AUC, Recall and FPR rows; before each slice, every arm's FPR/recall/ROC-AUC recomputed from scores must equal its `results.csv` cell (alignment guard).
- `comparison.csv` holds every metric column of the partner `results.csv`; after writing, each partner cell is re-read and compared with the source cell (string, else numeric equality); the count is recorded as `partner_cells_equal_to_results_csv`.
- Input checks also require the installed `transformers` and `tokenizers` (and `torch` when recorded) to equal the 4a run's `libraries` entries, because external texts are re-tokenized with the installed libraries.
- Reference run `runs/2026-12-01_distilbert_external_r2` (about 6 min): reproduction 0 flips, max |Δmargin| 0; 16,616 and 3,001 rows scored in all 4 variants; 1,056 and 4,576 partner cells equal. It supersedes `runs/2026-12-01_distilbert_external` (byte-identical outputs, older code hashes; left untouched).
- Extracted subject/body parity across Python versions: one SHA-256 over all kept rows and axis variants of both datasets is identical under `.venv` (3.11.2) and `.venv311` (3.11.16), 96218862…2cf8.

## Spec Change Log

## Review Triage Log

Iteration 0 (2026-12-01). The run takes about 4 minutes, so code patches are allowed here; the patched code is re-run into a new folder, and `runs/2026-12-01_distilbert_external` stays untouched as a superseded run (its code hash no longer matches). AGENTS.md fixes are patched rather than deferred, because the entry is new in this diff and its conclusion is wrong (B1).

| ID | Finding | Verdict | Evidence | Route |
|----|---------|---------|----------|-------|
| V1 | Tampered token/score sidecars of an unfinished dataset never tested | medium | Pre-verified gap: the tamper test is always stopped earlier by `dataset.json`; removing the hash check in `load_token_record` passes all tests. | patch |
| V2 | Edits to 4a `scores/test.npz`, `test_scores.csv.gz`, `run_config.json` on resume not tested | medium | Pre-verified gap: on resume the reproduction sidecar short-circuits, so these hash checks are the only guard. | patch |
| V3 | Semantic refusals of `check_distilbert_run` and `check_external_run` untested | medium | Pre-verified gap: the status, test_used_for_selection, threshold range, hyper-parameters, epoch/checkpoint, test_rows and primary-model checks can be deleted with all tests passing. | patch |
| V4 / B8 | Partner-alignment refusals (`read_partner_scores`, `check_cell`, `comparison_table`, `verify_comparison`) never triggered | medium | Pre-verified gap: fixtures are always consistent. | patch |
| B1 | README/AGENTS conclusion "no better transfer" contradicts E-PhishLLM ranking | medium | `ephishllm/paired_tests.csv`: ΔROC-AUC vs IAP MLP all +0.103 [0.097, 0.109], en +0.075 [0.067, 0.082]; worse only on PhishFuzzer. Headline claim. | patch |
| B2 | PhishFuzzer explanation ("text-only, so the advantage is gone") ignores body_only numbers | medium | DistilBERT manual_seed ROC-AUC 0.556 (urls) / 0.473 (body_only) vs IAP MLP body_only+bare 0.399 (3b): with text only on both sides DistilBERT is not worse. | patch |
| B3 | 3a `link_url` diagnostic omitted | low | DistilBERT en link_url ROC-AUC 0.907 vs IAP 0.870 per 3a entry; direct doc addition. | patch |
| B4 | "Ngang" claims lack CIs; rephrased McNemar vs IAP omitted | low | CIs exist in paired_tests.csv; direct doc correction. | patch |
| B5 | README command points `--output` at the reference folder | medium | `claim` returns resume and `update_state` rewrites the reference `run_config.json`, against the never-modify-runs rule. | patch |
| B6 | No check that tokenizers/transformers match the 4a run | medium | External texts are re-tokenized with installed libraries; the reproduction gate uses stored tokens only. They match in the reference run (libraries equal: True) but nothing enforces it. | patch |
| B7 | "Exactly the fields E-PhishGen read" unverified across Python versions | false | Verified 2026-12-01: one SHA-256 over every extracted subject/body of all kept rows and axis variants of both datasets is identical under .venv (3.11.2) and .venv311 (3.11.16): 96218862…2cf8. Patch: README/DEVIATIONS state this parity. | reject (doc note) |
| B9 | Spec in-review with empty logs; run recorded git_code_dirty true | false | Workflow state during review; code is necessarily uncommitted before the step-05 commit, and `code_sha256` ties the run to the exact code. | reject |
| B10 | Median 0.9997 and argmax-0.5 numbers produced by no saved output | low | Direct doc correction: say they are derived from `scores.csv.gz`, or drop them. | patch |
| B11 | README misstates the threshold rule | low | `evaluate.select_threshold` maximizes validation recall subject to precision ≥ 0.9; that is why the threshold sits at 0.000154. Direct doc correction. | patch |
| B12 / E2 | Malformed 3a/3b manifest (missing threshold, overlap.kept) gives a traceback or a misleading message | low | Requires a hand-edited manifest whose hash is not otherwise pinned; fails loudly before writing. | reject |
| B13 | `code_changed_during_run` recorded but not acted on | low | Same behaviour as 4a and block_ablation; recorded for audit. | reject |
| B14 | README summary table lacks n and Wilson CIs | low | results.csv has them; manual_seed n_valid 102. Direct doc addition. | patch |
| E1 | Empty or one-class paired slice crashes | low | Real slices all hold both classes; fails loudly (status failed). | reject |
| E3 | 4a run_config missing selected_epoch/threshold/test_rows gives a traceback | low | Requires a hand-edited 4a config; loud failure. | reject |
| E4 | Truncated `run_config.json` in --output gives JSONDecodeError | low | Requires a corrupted output folder; loud failure. | reject |
| E5 | Stale refusal/error keys survive a successful resume | low | Same root cause as the 4a deferred entry (update_state merges keys). | defer |
| E6 | verify_comparison mismatch leaves written files, exit not 2 | low | comparison.csv is built from the same results.csv it is checked against, and the run then refuses resume via dataset.json absence; loud failure. | reject |
| E7 | dataset.json with empty outputs_sha256 skips hash checks | low | Requires editing dataset.json itself; resume trust is anchored on it as on every sidecar in this project. | reject |

## Design Notes

DistilBERT reads only subject and body, so the header axis cannot change its score. It is still reported per header variant, so every comparison cell lines up with the IAP rows.

Fields are extracted with the root `.venv` (Python 3.11.2, no strict `getaddresses`). `extract_fields` reads Subject and the body only. The cross-header identity check in 3b's sender variants would expose any address-parsing influence.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_distilbert_external -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped.
- `.venv/Scripts/python.exe distilbert_external.py --output runs/<YYYY-MM-DD>_distilbert_external` -- expected: exit 0, status complete.
