---
title: 'Run the E-PhishGen TF-IDF baseline on the IAP v6 split'
type: 'feature'
created: '2026-11-24'
status: 'done'
route: 'dispatch'
review_loop_iteration: 0
baseline_commit: '42ec33c15d96f160d7a07fbee7d56ada78ac2295'
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The E-PhishGen TF-IDF × {LR, NB, RF, SVM, MLP} detectors now reproduce the paper (1a, `spec-ephishgen-replication.md`), but they have never seen IAP data, so there is no like-for-like baseline for the IAP Doc2Vec + 134-feature model.

**Approach:** Re-read every email of the exact v6 train/validation/test split from its raw source, extract subject and body text, train the 1a pipelines on train, choose each model's threshold on validation with `evaluate.select_threshold`, and report test metrics overall and per source next to the IAP run that used the same split.

**Decisions (human, 2026-11-23/24):** re-read raw email by RecordId (not the exported clean text); nltk PorterStemmer as a temporary dependency; LinearSVC replaces `SVC(kernel="linear")` only after it is checked against SVC on the authors' data; one model seed (42, as train.py), variance left to the phase-2 bootstrap.

## Boundaries & Constraints

**Always:**
- Use the split exactly as exported in `runs/2026-11-08_features_v6` (`{split}_metadata.csv` row order, RecordId, Class, Source); every row must be re-read and its `preprocess.compute_dedup_key(raw)` must equal the recorded `_dedup_key`, else refuse.
- Reuse `ephishgen_baseline.py` unchanged (clean_text, numeric_features, transformers, hyperparameters, seed 42 = train.py SEED); keep all rows (no notebook row filters: an empty subject or body becomes `""`), because the test set must equal the IAP one.
- Threshold per model = `select_threshold(y_val, scores_val, train.MIN_VALIDATION_PRECISION)`; scores are positive-class probability, or `decision_function` for LinearSVC; also report `predict()` metrics at its default rule.
- Fit on train only; never consult test for any choice.
- New run folder `runs/<YYYY-MM-DD>_ephishgen_tfidf/` with config/code/data hashes, versions, and resume per stage; no model pickles.
- Vietnamese comments/README.

**Never:** modify Dataset/, model/, existing runs (read `runs/2026-11-08_baseline_v6_local` and `runs/2026-11-23_ephishgen_replication` only), requirements.txt, or `ephishgen_baseline.py`; claim the result is the paper's model on IAP data without stating the deviations.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| LinearSVC check passes | authors' CSVs + 1a run | `linearsvc_check.csv`; IAP run uses LinearSVC | 1a run/data hash mismatch → refuse |
| LinearSVC check fails | |ΔF1| over tolerance | IAP run uses `SVC(kernel="linear")`, recorded | — |
| Raw re-read | export + Dataset/ | per-split subject/text cache, counts of empty subject/body | missing file or dedup-key mismatch → refuse, list RecordIds |
| Full run | cache | validation thresholds, test metrics overall/per source, test scores, IAP comparison | IAP run test RecordIds differ → skip comparison, say so |
| Interrupted | some stages done | resumes finished stages | config/code/data hash mismatch → refuse |

</frozen-after-approval>

## Code Map

- `ephishgen_baseline.py` -- reuse `clean_text`, `numeric_features`, `NUMERIC_COLUMNS`, `FEATURE_COLUMNS`, `load_models(seed)`, `build_transformer`, `build_pipeline`, `require_nltk`; do not edit (1a hashes it).
- `runs/2026-11-08_features_v6/{train,validation,test}_metadata.csv` -- RecordId, Source, Location, Class, `_dedup_key`; 243,965 / 78,662 / 78,398 rows; all 302k source files exist on disk (checked 2026-11-24).
- Location forms: `<path>:message:<i>` (mbox i-th message, or whole file `:message:0`), `<csv>:record:<n>` (DictReader row n, from 2), malspam `<zip>:message:<i>`. Re-read with `load_data` helpers: `_read_csv_emails(path, with_metadata=True)` (match row[3]), `_iter_malspam_rows(Dataset/malspam)` (match row[3]), else `_win_long_path` read: whole file when the top corpus folder is in `SINGLE_MESSAGE_DIRNAMES` or the file is not mbox, else `_iter_mbox_messages(path)` enumerated. Compare paths after stripping the `\\?\` prefix.
- `preprocess.py` -- `_parse_email`, `_get_email_body` → (plain, markup), `_strip_html`; subject = decoded `Subject` or `""`; text = `"\n".join(dict.fromkeys(p for p in (plain, _strip_html(markup)) if p.strip()))` (same rule as `extract_content_stats_features`); `compute_dedup_key` for the integrity check.
- `evaluate.py` -- `select_threshold`, `classification_metrics` (same columns as IAP `evaluation_results.csv`/`evaluation_by_source.csv`); `positive_scores` needs `predict_proba`.
- `train.py` -- `SEED = 42`, `MIN_VALIDATION_PRECISION = 0.90`.
- `runs/2026-11-08_baseline_v6_local/` -- IAP run on the identical split (RecordIds equal in all 3 splits, verified); `evaluation_results.csv`, `evaluation_by_source.csv` (MLP test precision 0.8969, recall 0.9977, FPR 0.0229).
- `replicate_ephishgen.py` -- reuse `split`, `score`, `discover`, `DATASET_NAMES`; `runs/2026-11-23_ephishgen_replication/results_raw.csv` holds the SVC rows and `run_config.json` the CSV hashes.

## Tasks & Acceptance

**Execution:**
- [x] `ephishgen_iap.py` -- CLI `--export --output [--authors-data --replication]`; stages: (1) LinearSVC check, (2) raw re-read + subject/text cache (`fields_{split}.jsonl.gz`), (3) train/threshold/evaluate; writes `linearsvc_check.csv`, `validation_results.csv`, `evaluation_results.csv`, `evaluation_by_source.csv`, `test_scores.csv.gz` (RecordId, Source, Class, score per model), `comparison_to_iap.csv`, `manifest.json`.
- [x] `tests/test_ephishgen_iap.py` -- offline synthetic tests: each Location form re-read and dedup-key refusal, empty subject kept, LinearSVC pass/fail switch, threshold from validation only, per-source rows, IAP comparison skip on RecordId mismatch, resume and mismatch refusal; skip nltk-dependent tests without nltk.
- [x] `README.md`, `AGENTS.md` -- command, deviations, results; then `node web/scripts/sync-docs.mjs`; mark the 1b entry in `deferred-work.md` as picked up by this spec.

**Acceptance Criteria:**
- Given the export and Dataset/, when the run completes, then test metrics cover all 78,398 test rows for 5 models, with 0 dedup-key mismatches reported.
- Given the IAP run, when reporting, then each E-PhishGen model's test precision, recall, F1 and FPR sit next to IAP MLP's, overall and per source.
- Given root tests, when run, then all previous tests pass plus the new ones.

## Design Notes

- LinearSVC: `LinearSVC(C=0.05, loss="hinge", class_weight="balanced", random_state=seed, max_iter=10000)` (same hinge objective; liblinear also regularizes the intercept). Pass when, on the 8 datasets × 5 seeds of 1a, mean diagonal |ΔF1| ≤ 0.005 and every dataset's |ΔF1| ≤ 0.01; fail → `SVC(kernel="linear")` (≈2.5 h fit on 244k rows, n^1.75).
- Fit each ColumnTransformer variant once per seed and reuse it for its models (TF-IDF/scaler are deterministic, so results equal per-pipeline fitting); run models sequentially in one process — bigram TF-IDF on 244k emails is the RAM peak.
- Deviations to state: no notebook row filters; body = plain + stripped HTML; threshold chosen on validation (notebook: 0.5); LinearSVC if the check passes.

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest discover -s tests -v` -- expected: all pass (QR test may skip).
- `.venv/Scripts/python.exe ephishgen_iap.py --export runs/2026-11-08_features_v6 --authors-data external/ephishgen/datasets_ML --replication runs/2026-11-23_ephishgen_replication --output runs/2026-11-24_ephishgen_tfidf` -- expected: complete; inspect `linearsvc_check.csv`, `evaluation_results.csv`, `comparison_to_iap.csv`.

## Implementation Notes

- 2026-11-24: implemented as `ephishgen_iap.py` with extra optional flags `--iap-run` (default `runs/2026-11-08_baseline_v6_local`) and `--workers` (stage-2 parse processes; results do not depend on it); `--authors-data`/`--replication` default to the 1a folders. Stage 3 also resumes per model (`scores/<model>.npz` + `.json`). Re-read failures are written to `reread_failures.csv`.
- Interpreter: the v6 export's `_dedup_key` values were computed with strict `email.utils.getaddresses` (Python 3.11.16). Under the root `.venv` (python.org 3.11.2) `Dataset/phishing/phishing0.mbox:message:11` gets a different key, so stage 2 refuses; the refusal message says so. The reference run therefore used `.venv311` (3.11.16, same sklearn/pandas/numpy/scipy/bs4/magika/tldextract as `.venv`; `nltk==3.10.3` installed into it, which pulled `regex` 2026.11.19 vs 2026.9.10 in `.venv`). The Verification command must use `.venv311/Scripts/python.exe`, not `.venv`.
- LinearSVC check interpretation: "every dataset's |ΔF1|" = mean over the 5 seeds of the per-seed |ΔF1|.
- Comparison uses the IAP run's `selected_model` (MLP) and verifies its `test_metadata.csv` against the run manifest before comparing RecordId sets.
- Reference run `runs/2026-11-24_ephishgen_tfidf`: LinearSVC passed (mean |ΔF1| 0.0004, max dataset 0.0010); 0 of 401,025 rows missing or mismatched; test F1 MLP 0.9237, RF 0.9255, SVM 0.8714, LR 0.8584, NB 0.7365 vs IAP MLP 0.9446; Count matches the IAP run for every source.

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Route | Evidence |
|---|-------|---------|---------|-------|----------|
| 1 | verification-gap | str→bytes (surrogatepass) conversion for CSV rows untested; fixture keys the str form, CSV fixture is ASCII only | medium | patch | Pre-verified: reviewer showed str and bytes keys differ for non-ASCII; removing the conversion keeps all tests green. |
| 2 | verification-gap | `--workers > 1` ProcessPoolExecutor path of `_Extractor` never runs in tests (default and reference run use 4) | medium | patch | Pre-verified: every test passes 1 worker, so `self.pool` is None. |
| 3 | verification-gap | Refusal guards untested: `check_export` hash, `claim_output` nested/non-empty, `load_stage1` tamper, `compare_to_iap` manifest-hash skip | low | patch | Pre-verified grep: no test calls these guards in test_ephishgen_iap.py; tests only add assertions. |
| 4 | blind | Module docstring usage line says `.venv/Scripts/python.exe`, which refuses at stage 2 | low | patch | ephishgen_iap.py docstring vs README/AGENTS `.venv311`; direct correction. |
| 5 | blind | Spec file not in the diff, so references dangle | false | reject | The spec is committed with the change in step 5; it was only excluded from the review diff on purpose. |
| 6 | blind | `compare_to_iap` checks only test RecordId sets, not Class vector or the IAP train split | low | reject | A broad-mode or different-split IAP run has different test RecordIds (dedup + group split), so it is already skipped; the guard would cover an unshown state. |
| 7 | blind | IAP `evaluation_results.csv`/`evaluation_by_source.csv` not verified against the IAP manifest | low | reject | The IAP run_manifest has no hash for those files (artifacts list only metadata CSVs), so nothing to verify against; they are pinned in run_config.json. |
| 8 | blind + edge (claim) | `check_export` accepts a metadata file with no recorded hash (`not in (None, digest)`), while README says hashes are checked against features_manifest.json | low | patch | Code at check_export; direct correction to `!= digest`. Real export records all three hashes. |
| 9 | blind | No E-PhishGen model selected on validation; reporting all 5 on test is selection by test | false | reject | No E-PhishGen model is chosen or ranked on test; README/AGENTS report all five rows with validation thresholds. A designated baseline for phase 2 is a later choice. |
| 10 | blind | "Ở cùng FPR (0,018–0,022)" omits IAP's own 0.0229 | low | patch | evaluation_results.csv FPR 0.0181–0.0224 vs IAP 0.0229; README wording correction. |
| 11 | blind | Unlisted deviations: `_strip_html` drops href targets so `num_urls` undercounts in HTML-only mail; attachment-only malspam gives near-empty text | low | patch | ephishgen_baseline.numeric_features counts URLs in text only; extract_fields keeps stripped HTML text. Add to DEVIATIONS and README. |
| 12 | blind | `min_df=0.01` leaves 29 + 1,602 terms on 244k emails; no sensitivity run | medium | defer | Effect is real (scores/*.json vocabulary) but intent fixes the notebook hyperparameters unchanged; a sensitivity run is a separate experiment. |
| 13 | blind | LinearSVC gate checks predict() F1 only, not ranking; LinearSVC did not converge on IAP data and is not quantified | maybe-false | defer | Unverified medium: would be settled by refitting SVM on the IAP split with higher max_iter or dual=False and comparing validation AP/test scores. |
| 14 | blind | deferred-work.md records no follow-ups | low | reject | The concrete follow-ups (#12, #13) are deferred individually; plan phases are not deferred-work items. |
| 15 | blind | Test gaps: pool path, claim_output, strict hint, mixed Locations, RFC 2047 subject, negative decision scores | low | reject | Pool and guard gaps are #2/#3; RFC 2047 subject decoding verified working (compat32 _parse_email returns decoded str); the rest are loud failures or covered by the end-to-end SVM run. |
| 16 | blind + edge (claim) | README says `--workers` default is 4; code is `min(4, cpu_count)` | low | patch | default_workers(); direct wording correction. |
| 17 | blind | `evaluate_scores` uses groupby `.groups` labels as positions | false | reject | load_metadata reads with pd.read_csv, so every meta has a RangeIndex; labels equal positions. |
| 18 | blind + edge | `_single_message_file` matches any ancestor folder name, broader than load_data's root-relative rule | low | reject | Needs a checkout path containing epvme/phishing_pot/trec07p; failure is a loud refusal; fix adds root-relative logic. |
| 19 | blind | `read_raw_file` reads each mbox twice | low | reject | Efficiency only; stage 2 took about 20 min of a 37 min run. |
| 20 | blind | README output table omits fields_*, scores/*, linearsvc_check.json, reread_failures.csv, lock; run.log is a hand-filtered copy not written by the script | low | patch | README table vs files in runs/2026-11-24_ephishgen_tfidf; direct doc correction. |
| 21 | blind | `run_config.json` marker written before the lock is taken | false | reject | acquire_lock uses O_CREAT/O_EXCL; a second process writes an identical marker, then fails to lock and is refused. |
| 22 | blind | Comparison paragraph lacks the one-class-per-source / source-proxy caveat | low | patch | README "Giới hạn" warns each source holds one class; the FN 30 vs 595/794 claim sits without that caveat. One sentence. |
| 23 | edge | Malformed Location raises ValueError and aborts without reread_failures.csv | false | reject | All 401,025 exported Locations parsed in the reference run; loud failure on an unshown state. |
| 24 | edge | csv.Error/mailbox.Error during re-read crash instead of being recorded | false | reject | Not reachable on the export (0 failures); load_data read the same files when exporting; loud failure. |
| 25 | edge | Empty datasets/seeds in 1a run_config → KeyError | false | reject | check_replication requires a complete 1a run; a complete run always has 8 datasets × 5 seeds. |
| 26 | edge | NaN SVC F1 in results_raw.csv makes the check silently fail | false | reject | results_raw.csv hash is checked against the complete 1a manifest; its SVM F1 values are finite. |
| 27 | edge | Unexpected exception leaves manifest 'incomplete' without the cause | low | reject | The traceback reaches stderr; recording it needs a new except branch. |
| 28 | edge | Resume of a complete folder that then refuses overwrites outputs_sha256 | low | reject | Only after a detected tamper/refusal inside the folder; config mismatches refuse before the manifest is touched. |
| 29 | edge | save_json failure in finally leaves a stale lock | low | reject | Needs a disk error at the last write; the lock message tells the user to delete it. |
| 30 | edge | Lone surrogates in a failure reason break the CSV write | low | reject | Not shown reachable; reasons are exception messages from file reads. |
| 31 | edge | Multi-line reasons fragment the refusal count buckets | low | reject | Cosmetic; the CSV holds every full reason. |
| 32 | edge | IAP manifest without selected_model / missing columns → KeyError after outputs | false | reject | The pinned IAP run has selected_model MLP and the evaluate.py columns; loud failure otherwise. |
| 33 | edge | selected_model may be hand-edited rather than validation-chosen | false | reject | runs/2026-11-08_baseline_v6_local run_manifest records selected_model MLP with test_used_for_selection False. |
| 34 | edge (claim) | AGENTS says stage 2 refuses with reread_failures.csv, but other read errors crash | false | reject | AGENTS lists missing file and dedup mismatch, both of which write reread_failures.csv (tested). |
