---
title: 'Bountakas et al. (ARES 2021) text baseline reimplemented on the v6 split and compared with IAP MLP and DistilBERT'
type: 'feature'
created: '2026-12-04'
status: 'done'
route: 'dispatch'
baseline_commit: '0c1c3c9dc1a195b8ccc0773c8f5a73171a800b61'
review_loop_iteration: 0
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The benchmark lacks the classic body-text NLP × ML baseline that the report cites (Bountakas, Koutroumpouchos, Xenakis, ARES 2021: TF-IDF / Word2Vec / BERT × LR, DT, RF, GBT, NB on email bodies), so it cannot show how IAP compares with it on the same data.

**Approach:** New `bountakas_baseline.py` reimplements the paper's pipeline (body text, lowercase, HTML/punctuation/stop-word removal, URLs replaced by a fixed token, a–z tokens, WordNet lemmatisation with POS tags; feature sets; the paper's hyper-parameters) in sklearn/gensim without copying the GPL-3.0 repository, trains on v6 train, selects on v6 validation, scores v6 test once and compares with IAP MLP and DistilBERT by paired bootstrap.

## Boundaries & Constraints

**Always:**
- Decisions (human, 2026-12-04): (1) scope is the v6-split baseline only; a replication on the paper's own Nazario 2015–2020 + Enron setup may follow as a separate spec. (2) BERT is included: pinned `bert-base-cased` download, frozen, mean-pooled last-layer token embeddings over the first 512 tokens (attention-masked), so all 15 combinations run. (3) Lemmatisation follows the paper: pinned NLTK `wordnet`, `omw-1.4` and `averaged_perceptron_tagger_eng` data in `external/nltk_data`, WordNet lemmatiser with POS tags. (4) The validation-selected threshold is primary; 0.5 is reported as a diagnostic.
- Text = the 1b `fields_<split>.jsonl.gz` `text` field (body only, as the paper), aligned to v6 RecordIds and labels (refuse otherwise).
- Feature sets: TF-IDF = hashing to 500 features + IDF (min document frequency 2); Word2Vec = gensim skip-gram, hierarchical softmax, vector size 100, window 5, min count 5, 1 epoch, seed 42, one worker, document vector = mean of word vectors (zero vector when none); BERT per decision (2). Chi-square selection is not applied (the paper names it without a size and the authors' default run does not use it); recorded as a deviation.
- Classifiers (paper Section 3.6 values): LR max 10 iterations, no penalty; DT max depth 5; RF 20 trees, max depth 5; GBT depth 3, 5 iterations, learning rate 0.1, logistic loss; NB multinomial, smoothing 1.0 (embeddings MinMax-scaled to [0, 1] on train first, as the authors' code does). Seed 42 wherever applicable.
- All 15 combinations: validation threshold by `evaluate.select_threshold`; selected combination by `evaluate.validation_rank`; test scored once at each validation threshold and at 0.5 (paper threshold, diagnostic). Paired tests of the selected combination against IAP MLP (`runs/2026-11-08_baseline_v6_local`, run_manifest threshold, confusion equal to its evaluation_results.csv) and DistilBERT (`runs/2026-12-01_distilbert`) on ΔROC-AUC, ΔAP, ΔRecall, ΔFPR with 1,000 `_group` cluster resamples, seed 0, and exact McNemar (`block_ablation` helpers).
- Every downloaded resource pinned by size and SHA-256 under git-ignored `external/`, re-verified offline when present; root `.venv`; PYTHONHASHSEED=0 self re-exec; only a new or empty `--output`; `run_config.json` pins inputs, resources, hyper-parameters, code hashes and libraries; manifest lists every deviation from the paper.

**Never:**
- Copy or translate source from KostasKoutrou/Text_Phishing_Email_ML_Classification (GPL-3.0): reimplement from the paper and cite it.
- Edit runs/, train.py, evaluate.py, preprocess.py, pipeline_cache.py, load_data.py, ephishgen_*.py, distilbert_*.py, external_test.py, phishfuzzer_test.py, block_ablation.py, dataset_ablation.py, deployment_cost.py, group_importance.py, augment_training.py, headerless_threshold.py, calibration.py or requirements.txt.
- Use test for any choice; put numbers in a table with numbers copied from the paper.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Full run | v6 fields, IAP and DistilBERT runs | validation_results.csv, evaluation_results.csv (validation and 0.5 thresholds), evaluation_by_source.csv, paired_tests.csv, test_scores.csv.gz | N/A |
| Empty body | text without a–z tokens | zero TF-IDF/Word2Vec vector, row kept | N/A |
| Resource tampered | pinned file size or hash differs | nothing written | exit 2 |
| Misaligned inputs | fields or partner scores not aligned with v6 RecordIds/labels, partner confusion ≠ stored | nothing written | exit 2 |
| Output not empty | existing folder | nothing written | exit 2 |

</frozen-after-approval>

## Code Map

- `runs/2026-11-24_ephishgen_tfidf/fields_<split>.jsonl.gz` -- `{RecordId, subject, text}` per v6 row (hash-checked via its manifest; `distilbert_baseline` reads them the same way).
- `distilbert_baseline.py` `load_test_groups`, `iap_partner`, `paired_tests`; `download_distilbert.py` -- pinned-download pattern; `runs/2026-12-01_distilbert/test_scores.csv.gz` (column `DistilBERT`, threshold in its run_config).
- `evaluate.py:39-68` `select_threshold`, `validation_rank`; `block_ablation.py` `cluster_weights`, `WeightedArm`, `mcnemar_exact`.
- Root `.venv`: gensim 4.4.0, transformers 4.57.6, torch CUDA, nltk 3.10.3 (stopwords present; wordnet and POS tagger missing).
- v6 sizes: train 243,965, validation 78,662, test 78,398.

## Tasks & Acceptance

**Execution:**
- [x] `download_bountakas_resources.py` -- pinned downloads of bert-base-cased and the three NLTK data packages -- reproducible resources.
- [x] `bountakas_baseline.py` -- preprocessing, features, classifiers, selection, scoring, paired tests, CLI `--output [--tfidf-run --iap-run --distilbert-run --resources]` -- the baseline.
- [x] `tests/test_bountakas_baseline.py` -- offline synthetic data: preprocessing rules, empty body, hyper-parameters, selection only on validation, every Matrix refusal -- regression guard.
- [x] Run once; document in `README.md` (Vietnamese) and `AGENTS.md` (English); `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the reference run, when it completes, then README lists every combination's validation and test metrics, the selected combination, its deltas against IAP MLP and DistilBERT with CIs, and every deviation from the paper.

## Implementation Notes

- Resources: bert-base-cased at cd5ef92a9fb2f889e972770a36d4ed042daf221e (5 files, safetensors only) in `external/bert-base-cased/`; NLTK data from nltk/nltk_data gh-pages 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a in `external/nltk_data/` (zips read in place, SHA-256 equal to that commit's index.xml). `--resources` defaults to `external`.
- Stop words come from `preprocess.NLTK_ENGLISH_STOPWORDS` (the verbatim nltk 3.10.3 English list), so no stopwords download was added.
- Spark-equivalent choices where the paper is silent (recorded in `deviations`): HashingTF MurmurHash3 seed 42 with raw counts and Spark IDF; Word2Vec sample 0 and 1,000-token training sentences; MinMaxScaler(clip=True) before NB on embeddings.
- Extra CLI options beyond the spec list: `--export` (default the v6 export, needed for metadata and `_group`), `--workers` (preprocessing processes, results unchanged) and `--allow-cpu` (tests only).
- Reference run runs/2026-12-04_bountakas_r2 (about 73 min, status complete, code_changed_during_run empty): Word2Vec/LR selected on validation (threshold 0.654); test recall 0.666, FPR 0.0148, ROC-AUC 0.964, AP 0.879; versus IAP MLP ΔRecall -0.331 [-0.364, -0.296], ΔROC-AUC -0.036 [-0.040, -0.032]; versus DistilBERT ΔRecall -0.332 [-0.365, -0.296]; full tables in README. It supersedes runs/2026-12-04_bountakas, whose outputs differ because it predates the HTML-tag fix (URLs inside angle brackets were deleted) and which has no validation_scores.csv.gz; never modify it.
- Review patch (2026-12-04): HTML tag pattern requires a tag name followed by space, tab, `/` or `>` on one line; validation_scores.csv.gz written; non-convergence fit warnings recorded as `other_warnings`; tests for the 2-worker cleaning path and BERT pooling (28 tests).

## Spec Change Log

## Review Triage Log

| # | Layer | Finding | Verdict | Evidence | Route |
|---|-------|---------|---------|----------|-------|
| 1 | blind | Spec status/logs/verification stale | false | Status and triage log are set by the review step itself (now in-review, this table); Verification lists commands as the template asks. | reject |
| 2 | blind | Validation scores are not saved | medium | `run()` writes only test_scores.csv.gz; thresholds and the selection cannot be audited, and calibration.py cannot add this baseline, without a 72-min rerun. | patch |
| 3 | blind | No fitted state, so no 3a/3b scoring | low | Decision (1) limits scope to the v6 split. | reject (intent) |
| 4 | blind | Empty-body sensitivity analysis missing | low | Behaviour matches the Matrix row (zero vector, row kept); README already reports the 1,104 rows and their FP share; more analysis is scope expansion. | reject |
| 5 | blind | McNemar p stored as 0 | low | `ba.mcnemar_exact` binom.cdf underflow, same helper as other phases; README states it is below the float limit. | reject |
| 6 | blind | Paired comparison mixes operating points | false | Each detector at its own validation threshold is the spec's comparison, as in every phase; threshold-free ROC-AUC/AP are reported too. | reject |
| 7 | blind | Cased BERT on lowercased text not justified | false | Decision (2) fixes bert-base-cased; DEVIATIONS already says it is applied to the cleaned, lowercased, lemmatised text. | reject |
| 8 | blind | POS tagging after stop-word removal not a listed deviation | low | Order follows the spec and is recorded in hyperparameters.preprocessing.order. | reject |
| 9 | blind | Non-convergence warnings swallowed | low | `catch_warnings(record=True)` captures every warning but only ConvergenceWarning is counted; recording the others is a direct one-field change. | patch |
| 10 | blind | paired_tests reimplemented instead of db.paired_tests | low | `db.paired_tests` hard-codes MODEL_LABEL (DistilBERT) as the primary arm; the local copy is semantically identical; reuse needs renaming shims. | reject |
| 11 | blind | Multi-worker cleaning never tested | medium | Same defect as row 16 (every RunTest passes `cleaner=` and workers 1). | patch (with 16) |
| 12 | blind | Train-only fitting not tested | low | Code fits IDF on counts['train'], Word2Vec on cleaned['train'], classifiers on X['train']; regression unlikely; fix adds tests only. | reject |
| 13 | blind | Leftover .part blocks with misleading message | low | Needs a hard kill; the refusal names the .part file. | reject |
| 14 | blind | Blob SHA-1 cross-check not recorded | low | Integrity is pinned by size and SHA-256, which are verified. | reject |
| 15 | blind | AGENTS.md entry omits forbidden-file list and non-requirements packages | low | Agent-context file edit. | defer |
| 16 | verification-gap | clean_all pool/default-cleaner path never runs in tests | medium | Pre-verified gap: run_world always passes workers 1 and a stub cleaner; the reference run used 8 workers. | patch |
| 17 | verification-gap | bert_embed masked mean and row-order restore not asserted | medium | Pre-verified gap: only finiteness and row counts are checked. | patch |
| 18 | verification-gap | Download manifest provenance and main() exit codes untested | low | Pre-verified gap filed as defer; integrity checks are tested. | defer |
| 19 | verification-gap | paired_tests duplication (other finding) | low | Same as row 10. | reject |
| 20 | edge-case | DistilBERT CSV missing columns gives traceback, not exit 2 | low | Files are hash-checked against outputs_sha256 first; reachable only by also editing run_config.json; fix adds guards. | reject |
| 21 | edge-case | One failing fit aborts the whole run | low | No reachable failure shown; all 15 fits completed on real data; fix adds branches. | reject |
| 22 | edge-case | Other warnings silently swallowed | low | Same defect as row 9. | patch (with 9) |
| 23 | edge-case | Empty Word2Vec vocabulary raises gensim error | low | Needs a tiny or empty train split; fix adds a guard. | reject |
| 24 | edge-case | HTML_TAG deletes angle-bracketed plain text | medium | `</?[a-zA-Z!][^<>]*>` runs before URL replacement and spans newlines: on v6 test 951 phishing and 1,283 legitimate bodies lose at least one URL token (880 / 884 lose all), e.g. `<http://...>` in text/plain. | patch |
| 25 | edge-case | fields file may change after hashing | low | TOCTOU on read-only pinned inputs; fix adds hashing guards. | reject |
| 26 | edge-case | mkdir race on --output | low | Needs two concurrent runs on one folder; fix adds a guard. | reject |
| 27 | edge-case | NaN bootstrap resamples not counted | low | 13,048 positives and 65,350 negatives across thousands of clusters make a one-class resample practically impossible. | reject |
| 28 | edge-case | .part leftover blocks resources | low | Same as row 13. | reject |
| 29 | edge-case | Hardcoded split sizes in DEVIATIONS | low | Wrong only with a non-default --export. | reject |
| 30 | edge-case | No IAP label-mismatch or field row-count refusal test | low | Matrix row covered by field-order, DistilBERT and IAP RecordId/confusion tests; fix adds tests only. | reject |

## Verification

**Commands:**
- `.venv/Scripts/python.exe -m unittest tests.test_bountakas_baseline -v` -- expected: all pass.
- `.venv/Scripts/python.exe -m unittest discover -s tests` -- expected: only the QR test skipped.
