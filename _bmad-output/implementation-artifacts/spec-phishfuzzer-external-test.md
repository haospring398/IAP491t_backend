---
title: 'Phase 3b: frozen IAP and E-PhishGen detectors on PhishFuzzer'
type: 'feature'
created: '2026-11-26'
status: 'done'
baseline_commit: '219318f8eb047b0dc4b4b601a5a14acf2068d779'
route: 'dispatch'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Phase 3a measured the frozen detectors only on header-less, link-stripped LLM text. PhishFuzzer (DataPhish/PhishFuzzer 2dd52fd, CC BY-NC 4.0) adds human-collected seeds with real sender and URL metadata, a separate Spam class and LLM rewrites of each seed, so it can show how IAP and E-PhishGen hold up on unseen human mail, on spam (outside both detectors' label scope) and under rephrasing.

**Approach:** Score the same frozen detectors as phase 3a — IAP runs/2026-11-08_baseline_v6_local, all 9 classifiers at their run_manifest thresholds with MLP primary; E-PhishGen 1b refit as in 3a with 1b validation thresholds and MLP primary — on three slices: Manual seeds (103 phishing, 102 valid, 95 spam), the spam slice and the 6 rephrased variants of each kept Manual seed. Reuse external_test.py's checks and helpers by importing it. PhishFuzzer data never enters training, threshold selection or model selection.

**Decisions (2026-11-26):**
- Variants:
  - The primary .eml variant is `urls`+`sender`. `urls` appends the URL-list entries missing from Body, one per line after a blank line. `sender` sets From = Sender, plus the 3a constant To/Date.
  - The diagnostic variant `body_only`+`bare` is comparable with 3a's strip+bare.
  - All four combinations are scored.
- Attachments: the File names are not rendered as attachments, and this is disclosed as a deviation.
- Spam slice (2026-12-01): Warranted* + Spam Archive 2024-12/2025-06 + Manual spam, with per-family sub-slices (manual, warranted, spam_archive). The human said "chạy 3b" without choosing, so the recommended option was applied.
- Spec length (2026-12-01): kept in full at about 2,300 tokens, on the same basis.

## Boundaries & Constraints

**Always:**
- download_phishfuzzer.py fetches both root JSON files from raw.githubusercontent.com at commit 2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5. The pins are the git blob bytes:
  - seed: 8,218,997 bytes, SHA-256 394d542e…0765;
  - rephrased: 48,159,145 bytes, SHA-256 62f9c123…275d.
- It writes into the git-ignored external/phishfuzzer/ with a manifest that records licence and citation. It behaves like download_ephishllm.py: a present file is re-verified offline, and `--source <dir>` imports a local copy.
- Scope by Source:
  - Manual seeds and their variants (Original_ID) are scored, with Warranted*/Spam Archive* seeds in the spam slice.
  - Every Nazario, CEAS_08, SpamAssassin, spam_assassin.csv and Kaggle seed and its variants are excluded as source_out_of_scope.
- Overlap removal, in order:
  1. exact: compute_dedup_key of any variant equals an export `_dedup_key`;
  2. near: 8-token shingle containment >= 0.8 against one exported text, where **both sides are tokenised with the export's own cleaner** (pipeline_cache._process `_clean_text`, whitespace split; the export side is text_<split>.jsonl.gz as is);
  3. internal duplicates.
  - A variant of an excluded seed is excluded as seed_excluded. Every exclusion is listed in excluded.csv with its reason.
- Metrics per Detector × Model × variant × slice × language (all, en):
  - FPR on Valid and recall on Phishing, each with a Wilson 95% CI, plus ROC-AUC and AP when both classes are present;
  - spam_flag_rate (spam flagged as phishing) with a Wilson CI, never merged into FPR;
  - for rephrased rows, seed_agreement: the share of variants whose label equals their seed's label.
  - Sub-slices: spam by source family (manual, warranted, spam_archive); rephrased by Entity_Type and by Length_Type.
- The same reproduction gates as 3a must pass before any external score is written; refusal exits 2.
  - IAP: static hashes, 200 re-extracted test emails with engineered columns within 1e-5 and identical MLP labels, 9 confusion matrices.
  - E-PhishGen: refit test scores within 1e-6 with identical labels; fields must be identical across header variants.
- Stages resume on an exact run_config.json match (ephishgen_iap.claim_output). The run uses PYTHONHASHSEED=0 (self re-exec) and .venv311, and writes to runs/2026-12-01_external_test/phishfuzzer.

**Never:**
- Edit external_test.py, download_ephishllm.py, ephishgen_baseline.py, ephishgen_iap.py, dataset_ablation.py, preprocess.py, pipeline_cache.py or requirements.txt. The 3a run pins external_test.py and download_ephishllm.py.
- Modify existing runs, commit external/, train or select on PhishFuzzer, or put these numbers in a table with numbers copied from the PhishFuzzer paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | verified files, passing checks | emails.zip, rows.csv, excluded.csv, scores, results.csv, results_primary.csv, manifest complete | N/A |
| Seed overlaps IAP | Warranted seed found in phishing_pot | seed and its variants excluded (near_iap / seed_excluded) | listed in excluded.csv |
| Sender missing or unparsable | empty Sender on a variant | From falls back to the 3a constant sender; counted in prepare stats | N/A |
| URLs already in body | URL list entry is a substring of Body | not appended twice | N/A |
| Hash or size mismatch | tampered JSON | no scoring | exit 2 naming the file |
| Reproduction fails | engineered diff > 1e-5, MLP flip, or refit diff | no external scores written | exit 2, reproduction_mismatch.csv |
| Resume | finished stage, same config | stage skipped; changed outputs or config refused | exit 2 |

</frozen-after-approval>

## Code Map

- `external_test.py` -- import as `et`, never edit. Reuse:
  - `build_eml` structure (copy its compat32 BytesGenerator settings; it only knows fixed headers);
  - `write_emails_zip`, `member_name` (generic (row, a, b) keys), `parallel_map`, `_dedup_keys`, `export_keys`, `shingle_digest`, `check_export_text`;
  - `iap_pins`, `tfidf_pins`, `check_iap_static`, `check_tfidf_static`, `read_iap_thresholds`, `IapVectorizer`, `_iap_features` (returns `_clean_text`), `run_checks`, `refit_and_score`, `read_reference_scores`, `compare_reference`;
  - `wilson`, `rate_metrics`, `_save_npz`, `refuse_overlapping_output`, `library_versions`, `git_state`, `ENVELOPE_HEADERS`;
  - the `main` structure (re-exec, claim_output, lock, manifest, refusal codes).

  `external_fields`, `run_ephishgen`, `run_iap`, `score_table`, `results_table`, `config_record`, `STAGE_FILES`/`load_stage`/`finish_stage` hard-code 3a's VARIANTS or files, so write 3b versions.
- `download_ephishllm.py` -- reuse `verify_file(path, size, sha256)`, `download(dest, url, size, sha256)`, `file_sha256`. `import_source`/`write_manifest` use its own pins, so write 3b versions.
- `ephishgen_iap.py` -- `extract_fields`, `build_features`, `load_metadata`, `load_fields`, `check_export`, `claim_output`, `rep.acquire_lock`, `positive_int`, `default_workers`, `ConfigMismatch`.
- `train.py:201-232` -- export `Text` is `_clean_text`, so `json.loads(line).split()` matches `_iap_features(...)[0].split()`.
- PhishFuzzer schema:
  - Seeds: `No.` 1–3300, `Subject`, `Body`, `Sender`, `URL` (list or null), `File`, `Type` (Phishing/Spam/Valid), `Source`, `Language`.
  - Variants: `No.` 3301–23085, plus `Original_ID`, `Entity_Type`, `Length_Type`.
  - Manual seed URLs are mostly only in `URL` (10 of 103 phishing bodies contain one); variant bodies mostly contain them.
- `tests/test_ephishllm_external.py` -- `build_world(root)` builds a synthetic export, IAP run and 1b run. Import it for the new RunTest.

## Tasks & Acceptance

**Execution:**
- [x] `download_phishfuzzer.py` -- pinned fetch/verify/import of both files plus the manifest -- trusted provenance.
- [x] `phishfuzzer_test.py` -- scope, variants, overlap, the five 3a stages, metrics, seed agreement, run_config -- the 3b run. Add a `--list-scope` option that prints the per-source/type scope counts without models.
- [x] `tests/test_phishfuzzer_external.py` -- offline tests:
  - eml axes, URL dedup, Sender fallback;
  - scope by source;
  - the near check on the cleaner tokens, including a positive control, plus seed_excluded propagation;
  - spam metric separated from FPR, seed_agreement;
  - download pins;
  - a synthetic RunTest covering full run, resume, tamper, foreign config and reproduction refusals.
- [x] Run the full job into `runs/2026-12-01_external_test/phishfuzzer` with .venv311.
- [x] `README.md`, `AGENTS.md`, `_bmad-output/implementation-artifacts/deferred-work.md` -- Vietnamese README section, AGENTS entry with the reference results, then `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the real run, when it finishes, then the manifest says complete, IAP checks pass 200/200 with 0 MLP flips, E-PhishGen refit max diff <= 1e-6, and results_primary.csv shows FPR/recall/spam_flag_rate with CIs for the manual_seed, spam and rephrased slices.
- Given the 3a run folder, when 3b code is added, then its code hashes are unchanged (external_test.py and download_ephishllm.py are not edited).

## Implementation Notes

- Files: download_phishfuzzer.py, phishfuzzer_test.py, tests/test_phishfuzzer_external.py (new); README.md, AGENTS.md, deferred-work.md; web/docs synced.
- The spec gave abbreviated SHA-256 pins. The full digests were taken from the downloaded files after the size, the spec prefix/suffix and the GitHub git-blob SHA-1 all matched, then pinned.
- Choices the spec left open (recorded in DEVIATIONS and README):
  - near containment is the larger of the urls and body_only texts;
  - seed_excluded is applied after exact/near and before the internal-duplicate check;
  - variants of Warranted/Spam Archive seeds are variant_out_of_scope.
- Reference run runs/2026-12-01_external_test/phishfuzzer: complete in about 29 min. IAP checks 200/200 with 0 flips, E-PhishGen refit max diff 4.4e-16, 3,001 of 3,063 built rows kept.
- Review patches touched only tests, README.md and deferred-work.md. phishfuzzer_test.py is unchanged, so the reference run's code hash still matches.

## Spec Change Log

## Review Triage Log

| ID | Layer | Finding | Verdict | Evidence | Route |
|----|-------|---------|---------|----------|-------|
| V1 | verif | Per-model thresholds in results.csv never checked (3a bit-for-bit threshold test not ported) | low | Pre-verified gap. Line 661 is correct today, but a wrong wiring would pass every test | patch |
| V2 | verif | E-PhishGen URL-axis scores never checked | low | Pre-verified. Only the header-equality assertion exists; swapping url keys passes | patch |
| V3 | verif | seed_agreement pairing per variant/model untested | low | Pre-verified. The unit test shares one score array across variants and models | patch |
| V4 | verif | "Any variant" exact rule and "larger of urls/body_only" near rule each exercised on one variant only | low | Pre-verified. The exact controls all match via urls_sender; the near control matches via body_only | patch |
| B1 | blind | README/AGENTS reference untracked block-ablation files and the 3b spec | low | True for the working tree: the block-ablation work of another session is uncommitted and shares README/AGENTS. Not a code defect; the 3b commit stages only the 3b hunks and leaves the block-ablation work uncommitted for its owner | reject (commit packaging, step 05) |
| B2 | blind | Sender-fallback count: "36 kept rows" but parts sum to 35; set unclear | low | rows.csv: unparsable 22 kept seeds + 13 kept variants = 35 kept, plus 1 excluded seed = 36 built; manifest sender_status counts built rows | patch |
| B3 | blind | Deferred entries for block-ablation root tests and 3a B13 already done but open | low | AGENTS.md now holds both the 2026-11-28 root-suite result with the block-ablation run and the 3a results/venv wording | patch |
| B4 | blind | Wilson CIs of rephrased slices treat 6 variants per seed as independent | medium | rate_metrics/wilson on 612/606 rows from about 100 seeds per class, so the CIs are too narrow; the frozen spec asks for Wilson CIs, so the fix is disclosure, not a code change | patch (README disclosure) |
| B5 | blind | seed_agreement pools Phishing, Valid and Spam variants | low | slice_metrics computes agreement over every rephrased row (564 spam of 1,782) | patch (README disclosure) |
| B6 | blind | No non_en language slice | false | Frozen intent fixes the languages to all and en | reject |
| B7 | blind | README attributes the FPR gap vs 3a to human vs LLM authorship | low | README line about "khó hơn nhiều"; sets differ in composition, placeholder handling and size | patch |
| B8 | blind | No fixed-operating-point diagnostic to separate threshold shift from ranking | medium | Real analytic gap (phase 2 has comparison_operating_points.csv); a new output, not in the 3b intent | defer |
| B9 | blind | AGENTS says one unit-test case is "skipped" on root .venv; it is a conditional assertion | low | test_sender_fallback_and_encoding uses `if iap.getaddresses_is_strict()`, no skipTest; the fix edits AGENTS.md | defer |
| B10 | blind | AGENTS 3b entry does not list all 12 hash-pinned code files | low | CODE_FILES pins 12 files; the 1b/3a entries list theirs; the fix edits AGENTS.md | defer |
| B11 | blind | finish_stage duplicates et.finish_stage | false | external_test.py is frozen (never edited), so the two STAGE_FILES tables cannot diverge through et; the 3b copy is needed so the stage record uses 3b's own table | reject |
| B12 | blind | Missing tests: near_iap in a full run, non-ASCII/space address, variant language ≠ seed, --source with one file | low | near_iap is covered by the V4 patch; the rest are rare paths whose tests add complexity | reject (near part folded into V4) |
| B13 | blind | source_family case handling inconsistent | low | Fail-closed: an unknown Source stops the run; no observed source is mis-classified | reject |
| B14 | blind | --source copy I/O error reported as "Download failed" | low | Rare local I/O error; the fix adds a branch | reject |
| E1 | edge | Extra jsonl lines cause IndexError before the row-count check | false | text_<split>.jsonl.gz is hash-pinned by et.check_export_text before prepare, so an altered file is refused first | reject |
| E2 | edge | Internal duplicates with different Type silently keep the first label | low | 0 of 42 internal duplicates in the reference run have conflicting Types; the guard adds a branch | reject |
| E3 | edge | Partial download failure loses the first file's provenance on rerun | low | Rare; the fix adds manifest state on a failure path | reject |
| E4 | edge | Non-object manifest.json raises AttributeError | low | The manifest is written only by the script itself; the guard adds branches | reject |

## Design Notes

E-PhishGen reads only subject and body, so the header axis must leave its scores identical; this is checked as in 3a. IAP sees Sender and URLs, which is real evidence in PhishFuzzer. Missing headers are a known disadvantage disclosed in 3a, and attachments are disclosed separately.

## Verification

**Commands:**
- `.venv311/Scripts/python.exe -m unittest tests.test_phishfuzzer_external -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- expected: only the QR test skipped.
- `.venv311/Scripts/python.exe phishfuzzer_test.py --output runs/2026-12-01_external_test/phishfuzzer` -- expected: exit 0, manifest complete.
