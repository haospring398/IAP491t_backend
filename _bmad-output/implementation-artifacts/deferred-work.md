- source_spec: `_bmad-output/implementation-artifacts/spec-reliable-evaluation-artifacts.md`
  summary: Add a training-run manifest to prove that test arrays, scaler, Doc2Vec, and classifiers belong together.
  evidence: Equal sample counts and feature widths can still allow artifacts from separate runs to produce plausible but invalid metrics; train.py currently emits no shared run identifier.
- source_spec: `_bmad-output/implementation-artifacts/spec-reliable-evaluation-artifacts.md`
  summary: Publish evaluation CSV and plots as one consistent report set.
  evidence: evaluate.py writes the CSV before rendering plots, so plotting failure can leave new metrics beside old images; this behavior predates the current fix.
- source_spec: `_bmad-output/implementation-artifacts/spec-reliable-evaluation-artifacts.md`
  summary: Refresh the ROC-AUC warning in AGENTS.md after the evaluation change.
  evidence: The managed context block says the CSV uses predicted labels, but evaluate.py now uses positive-class probabilities for both CSV and plot; editing the managed block belongs in a project-context refresh.
  resolved: 2026-10-20 bmad-project-context refresh; the AGENTS.md block states positive-class probability ROC-AUC for both CSV and ROC plots.

- source_spec: '_bmad-output/implementation-artifacts/spec-move-backend-to-web.md'
  summary: Document the web/backend package and its test command in the root agent guidance.
  evidence: Existing AGENTS.md covers only the root pipeline; this workflow defers agent-guidance edits. Current service README already documents the relocated package and passing suite.
  resolved: 2026-10-20 bmad-project-context refresh; the AGENTS.md block documents web/backend's dependency on root modules and its test command.


- source_spec: `_bmad-output/implementation-artifacts/spec-web-standalone.md`
  summary: Let backend tests in a git clone of web/ (no bundle) get the exact NLTK stopwords/wordnet the fixture was trained with, e.g. by shipping them beside the fixture.
  evidence: The fixture records lemmatization and NLTK stopwords; without web/model/nltk_data or the root .venv data the preprocessing signature differs and adapter tests fail at MODEL_COMPATIBILITY.
- source_spec: `_bmad-output/implementation-artifacts/spec-web-standalone.md`
  summary: Tie bundled NLTK data to each run and verify it at bundle time (stopwords against the manifest, a hash of wordnet.zip).
  evidence: web/model/nltk_data is shared and replaced by every bundle; wordnet content is not part of the preprocessing signature, so a different wordnet.zip changes lemmatization without rejection.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-baseline-v6.md`
  summary: Apply the 15 baseline_v6 attachment rules (preprocess.ATTACHMENT_RULES) to the web label as "model OR rules", with a contract field and UI copy naming the fired rule.
  evidence: The user chose model-only for the v6 switch on 2026-11-04; rules need a contract and UI change beyond serving the run.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-baseline-v6.md`
  summary: Commit a small set of real baseline_v6 test-split emails (including one with an attachment and one with a malformed address header) and a test that re-extracts them through Adapter.vector against their data_X_test rows.
  evidence: The 250-email parity check (199/250 exact on Python 3.11.16, 250/250 labels) lives only in a scratchpad script; committing real corpus emails needs a decision on which sources may be redistributed.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-baseline-v6.md`
  summary: Measure source bias of the 82 features new in baseline_v6 (e.g. hdr_null_return_path, hdr_return_path_domain_mismatch, mime_signature_count, mime_max_blank_line_run) before trusting them or giving them "Known dataset bias" notes.
  evidence: Unverified (medium if true): Enron maildir lacks Return-Path and several header/MIME features may mark the corpus rather than phishing; settle with per-source feature rates and runs/2026-11-02_baseline_v6/evaluation_by_source.csv.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-baseline-v6.md`
  summary: State in AGENTS.md that root evaluate.py / analyze_feature_importance.py must not be run on runs/2026-11-02_baseline_v6 (root pipeline has 53 features, evaluate.py overwrites upstream's evidence) and that upstream runs are importable when the code that trained them is published and hash-matched.
  evidence: Running evaluate.py --run runs/2026-11-02_baseline_v6 would overwrite evaluation_results.csv and the plots that back FP 1359 / FN 42; AGENTS.md still frames upstream runs as non-importable.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-baseline-v6.md`
  summary: Decide whether oletools (and onnxruntime) versions must be enforced at startup, since preprocessing_signature() hashes only bs4, tldextract and magika.
  evidence: Unverified (medium if true): another olevba version may change attachment_vba_* / attachment_xlm_macro_count; settle by extracting the attachment samples under a different oletools version and comparing.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-mlp-integrated-gradients.md`
  summary: Serve the baseline_v6 MLP with closed-form Integrated Gradients explanations (spec approved ready-for-dev on 2026-11-04, not implemented).
  evidence: Superseded the same day by serving the v6 XGBoost with exact pred_contribs (spec-web-serve-v6-xgboost.md); kept in case the demo returns to the MLP.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-v6-xgboost.md`
  summary: Add a step to AGENTS.md "To serve another run": check that policy.MODEL_NAME exists in the new run's manifest["models"] or set it to "selected".
  evidence: MODEL_NAME is hardcoded to "XGBoost"; a run without that model fails at MODEL_COMPATIBILITY; web/backend/README.md already says so but AGENTS.md does not.

- source_spec: `_bmad-output/implementation-artifacts/spec-web-serve-v6-xgboost.md`
  summary: Review the served v6 XGBoost's top factors (especially hdr_* and mime_* features) for dataset-source bias now that they are shown to users, and add "Known dataset bias" notes where measured.
  evidence: Unverified (medium if true): only num_attachments carries a note; settle with per-source feature rates or pred_contribs summaries per source on data_X_test.

- source_spec: `_bmad-output/implementation-artifacts/spec-merge-upstream-v6-code.md`
  summary: Fix _simhash None/int column being cast to float64 in upstream group_email_variants/pipeline_cache (report upstream first)
  evidence: Verified: pandas stores [None, 2**64-3] as float64 and int() returns 2**64, so near-duplicate grouping uses rounded fingerprints; v6 was trained with the same behaviour, so a fix changes splits.

- source_spec: `_bmad-output/implementation-artifacts/spec-merge-upstream-v6-code.md`
  summary: Check CompressedEmail str->bytes change for CSV rows (CLI path vs training(data=...))
  evidence: Edge-case reviewer reports clean_text/features differ between the two paths; unverified here; would be medium if true.

- source_spec: `_bmad-output/implementation-artifacts/spec-merge-upstream-v6-code.md`
  summary: Add an audit_dataset test with malspam and trec07p
  evidence: --audit-only has its own source list that no test runs, so it can drift from load_training_emails.

- source_spec: `_bmad-output/implementation-artifacts/spec-merge-upstream-v6-code.md`
  summary: AGENTS.md: disclose malspam/EPVME in the positive class, exempt byte-identical upstream files from the Vietnamese-comment rule, and note the local baseline_v6 manifest (867316b, MLP) differs from upstream 3c88826 (XGBoost)
  evidence: Review of the v6 merge; agent-context edits are deferred by the review workflow.

- source_spec: `_bmad-output/implementation-artifacts/spec-merge-upstream-v6-code.md`
  summary: Upstream robustness gaps: malspam zip NotImplementedError/EOFError, scratch ledger/raw-email store left on crash, predict_specialists KeyError on old BERT manifests, lone surrogate in str email
  evidence: All in byte-identical upstream code; low impact locally (no malspam data, no old specialist manifests in use).

- source_spec: `_bmad-output/implementation-artifacts/spec-web-privacy-notice.md`
  summary: Pin the backend facts behind the privacy notice (in-memory multipart with no spool, uvicorn access_log off, no content logging, no-logging proxy) with backend/frontend tests or an AGENTS.md pitfall, so a later change cannot silently make "not saved, logged or shared" false.
  evidence: Verified in code on 2026-11-16 (web/backend/service.py _job bytearray, adapter.py multipart_email, __main__.py access_log=False, frontend lib/proxy.ts), but no test asserts them; e.g. switching to Starlette request.form() would spool uploads over 1 MB to disk. Fix touches backend tests and agent-context files, outside this story.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-replication.md`
  summary: Run the E-PhishGen TF-IDF x {LR, NB, RF, SVM, MLP} baseline on the exact v6 train/validation/test split (new baseline_ephishgen.py; raw subject/body re-read by RecordId; LinearSVC instead of linear SVC; thresholds from evaluate.select_threshold on validation; per-source test metrics in a new runs/<date>_ephishgen_tfidf/). LinearSVC and the validation-selected threshold depart from the model verified in 1a (SVC(kernel="linear"), predict() at 0.5): LinearSVC must first be checked against SVC(kernel="linear") on the authors' data before any IAP comparison.
  evidence: Split from the benchmark phase-1 intent on 2026-11-23; the user chose to first replicate E-PhishGen on its own data (1a) so the port is verified against the paper before the IAP comparison.
  picked_up: 2026-11-24 by `_bmad-output/implementation-artifacts/spec-ephishgen-iap-split.md` (implemented as ephishgen_iap.py, not baseline_ephishgen.py).

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-replication.md`
  summary: Add a `--jobs 2` vs `--jobs 1` equivalence test for replicate_ephishgen.py (process-pool path, _init_worker/_job_worker, prepare_all via pool).
  evidence: Review 2026-11-24: every test runs `--jobs 1`; the reference run used `--jobs 2`, so the pooled path is exercised only by that run. Deferred because process spawn on Windows makes the root suite slower.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-iap-split.md`
  summary: Measure how much the notebook's `min_df=0.01` handicaps the E-PhishGen baseline on the IAP split (a sensitivity run, e.g. an absolute min_df matching the authors' dataset sizes).
  evidence: On 244k training emails min_df=0.01 keeps only 29 subject and 1,602 body terms (runs/2026-11-24_ephishgen_tfidf scores/*.json vocabulary; the 2000/5000 caps are never reached), so part of the margin to the IAP model may come from this corpus-size-dependent setting; the 1b intent keeps the notebook hyperparameters unchanged.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-iap-split.md`
  summary: Check whether LinearSVC's non-convergence on the IAP split affects its scores (unverified, medium if true).
  evidence: scores/SVM.json of runs/2026-11-24_ephishgen_tfidf records a ConvergenceWarning at max_iter=10000, and the stage-1 gate compared only predict() F1 on the authors' data, not ranking; settle it by refitting on the IAP split with a higher max_iter or dual=False and comparing validation AP and test scores.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-ablation.md`
  summary: Update AGENTS.md root-tests paragraph with test_ephishgen_ablation counts/time and add the phase-2 reference run results once runs/2026-11-25_ephishgen_ablation finishes.
  evidence: Blind Hunter review: every previous step recorded its test counts in AGENTS.md; this build's fix would edit an agent-context file, so it is deferred.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishgen-ablation.md`
  summary: Add tests for ephishgen_ablation's final manifest 'complete' status (all 18 experiments) and for comparison_*.csv cleanup when the reference experiment is missing.
  evidence: Verification-gap review (pre-verified): no test reaches status complete or the skipped-comparison branch; the full reference run checks the status once, but nothing guards a regression.

- source_spec: none
  summary: Phase 3b — score the frozen IAP and E-PhishGen (1b) detectors on PhishFuzzer (DataPhish/PhishFuzzer 2dd52fd, CC BY-NC 4.0): Manual seeds with confidence intervals, spam slice reported as spam-flagged-as-phishing rate (Warranted non-IAP + Manual spam, not merged into FPR), rephrased variants of Manual seeds; drop seeds overlapping IAP (Nazario, CEAS, SpamAssassin) and their variants and Kaggle-derived rows; reuse the phase-3a external scorer.
  evidence: Split from the phase-3 external-test intent on 2026-11-25 at the user's choice; E-PhishLLM (phase 3a) goes first and builds the shared frozen-model scorer and minimal-.eml builder.
  resolved: 2026-12-01 spec-phishfuzzer-external-test.md; phishfuzzer_test.py, download_phishfuzzer.py and the reference run runs/2026-12-01_external_test/phishfuzzer (status complete).

- source_spec: `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`
  summary: Decide whether a Sender that strict email.utils.parseaddr rejects (comma in the display name, `a@b<c@d>`, name-only, "X on behalf of Y") should be kept verbatim in From instead of falling back to the constant phase-3a sender.
  evidence: The reference run used the fallback for unparsable Senders on 36 built rows (23 seeds, 13 variants), 35 of them kept (22 seeds: 8 Manual phishing, 9 Manual spam, 4 Manual valid, 1 Spam Archive; 13 variants), as the spec requires, so the IAP header features lose real sender evidence on those rows.

- source_spec: `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`
  summary: Add a real-data positive control for the near check by running it on the out-of-scope Nazario seeds (expected to overlap the IAP nazario source) and report how many it catches.
  evidence: The reference run found 0 exact and 2 near overlaps among in-scope rows; the offline tests prove the check fires, but no real-data control shows its recall on known overlapping corpora.

- source_spec: `_bmad-output/implementation-artifacts/spec-ephishllm-external-test.md`
  summary: Clarify in the AGENTS.md root-tests sentence which venv ran test_ephishllm_external (its RunTest needs nltk) and add the phase-3a reference-run results once runs/<date>_external_test/ephishllm finishes.
  evidence: Blind review B13: the 161/162 count sits under the root .venv command while the new module is said to run with .venv311, so it is unclear whether RunTest ran or skipped.
  resolved: 2026-12-01 checked against AGENTS.md; it now states that the root .venv also has nltk 3.10.3 so test_ephishllm_external's RunTest runs there, and its E-PhishLLM entry carries the runs/2026-11-25_external_test/ephishllm reference results.

- source_spec: `_bmad-output/implementation-artifacts/spec-test-block-ablation.md`
  summary: Update the AGENTS.md root-tests sentence with a root-suite result that includes tests/test_block_ablation.py, together with the reference-run numbers of runs/2026-11-28_block_ablation.
  evidence: Blind review BH13: the "Running and verifying" root-suite count still ends at 2026-11-25 (161/162) although the new module adds 13+ tests.
  resolved: 2026-12-01 checked against AGENTS.md; it records the 2026-11-28 root-suite result including tests/test_block_ablation.py (191 of 192, QR skipped) and the runs/2026-11-28_block_ablation reference results in its block-ablation entry.

- source_spec: `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`
  summary: Add a fixed-operating-point diagnostic to the PhishFuzzer results (recall at fixed FPR, FPR at fixed recall, threshold set on PhishFuzzer and labelled diagnostic) to separate the validation-threshold shift from ranking weakness behind the 0.86 FPR.
  evidence: Blind review B8 (verdict medium): IAP MLP's validation threshold is 0.0167 and manual_seed FPR is 0.863 while ROC-AUC is 0.716, so part of the FPR may be a threshold effect; phase 2 already has comparison_operating_points.csv for this purpose, 3b has nothing equivalent.

- source_spec: `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`
  summary: Correct the AGENTS.md phase-3b entry, which says one unit-test case is skipped on the root .venv; test_sender_fallback_and_encoding only guards one assertion with iap.getaddresses_is_strict() (used as the indicator for strict parseaddr), it never calls skipTest.
  evidence: Blind review B9: tests/test_phishfuzzer_external.py uses a conditional assertion, so the root suite still reports only the QR skip and all module tests run on the root .venv.

- source_spec: `_bmad-output/implementation-artifacts/spec-phishfuzzer-external-test.md`
  summary: List in the AGENTS.md phase-3b entry all 12 code files hash-pinned by phishfuzzer_test.CODE_FILES (adding ephishgen_iap.py, ephishgen_baseline.py, evaluate.py, preprocess.py, pipeline_cache.py, train.py, load_data.py, replicate_ephishgen.py), so agents know that editing any of them refuses runs/2026-12-01_external_test/phishfuzzer on resume.
  evidence: Blind review B10: the 1b and 3a entries list their pinned files; the 3b entry names only external_test.py and download_ephishllm.py.

- source_spec: none
  summary: Phase 4 baseline — SpamAssassin 4.0.2 / Rspamd run offline (network and DNS tests disabled) on the v6 split, using the score as the detector output with the threshold chosen on validation.
  evidence: Split from the phase-4 intent on 2026-12-01 at the user's choice (DistilBERT first); each baseline is an independently shippable run.

- source_spec: none
  summary: Phase 4 baseline — PILFER (classic phishing feature set) trained on the v6 split with the threshold chosen on validation.
  evidence: Split from the phase-4 intent on 2026-12-01 at the user's choice (DistilBERT first).

- source_spec: none
  summary: Phase 4 baseline — an open-weights LLM scored zero-shot on the v6 test split (and validation for any threshold), within the 6 GB RTX 3060 limit.
  evidence: Split from the phase-4 intent on 2026-12-01 at the user's choice (DistilBERT first).

- source_spec: none
  summary: Phase 4 baselines — Bountakas et al., Bogofilter and ClamAV on the v6 split.
  evidence: Split from the phase-4 intent on 2026-12-01 at the user's choice (DistilBERT first).

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`
  summary: Add a test-world row with a lone surrogate (e.g. '\ud800' in a subject) to tests/test_distilbert_baseline.py, asserting the run completes, rows_with_surrogates_replaced == 1 and the row's tokens equal those of the text with U+FFFD.
  evidence: Verification-gap review V4: no test input contains a surrogate, so removing SURROGATE.sub or its count in tokenize_stage passes every test; the v6 split has 0 such rows, so the reference run does not depend on it.

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`
  summary: Add to the AGENTS.md phase-4a entry an explicit "never edit them for it" rule for its 11 hash-pinned code files (block_ablation.py included), as the 1b/3a entries do.
  evidence: Blind review B7: the entry lists the pinned files but not the rule; editing block_ablation.py would refuse runs/2026-12-01_distilbert on resume. Same gap as the 3b B10 entry above.

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`
  summary: Complete the README folder tree: add block_ablation.py, phishfuzzer_test.py, download_phishfuzzer.py and tests test_block_ablation.py, test_phishfuzzer_external.py.
  evidence: Blind review B16: pre-existing omission from the block-ablation and 3b commits, not caused by 4a.

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`
  summary: Carry the README caveat into the AGENTS.md phase-4a entry that McNemar treats test rows as independent and is more optimistic than the cluster bootstrap.
  evidence: Blind review B17: AGENTS.md cites "McNemar p 0.80" and "p 2.6e-23" bare.

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-baseline.md`
  summary: On resume, distilbert_baseline.run should drop stale refusal/error/traceback/comparison/outputs_sha256 keys from run_config.json before the new invocation writes its state.
  evidence: Edge review E3: update_state merges keys, so a failed-then-resumed run ends with status complete next to an old traceback. Deferred because editing distilbert_baseline.py changes the code hash pinned by runs/2026-12-01_distilbert; do it with the next rerun.

- source_spec: `_bmad-output/implementation-artifacts/spec-distilbert-external-test.md`
  summary: On resume, distilbert_external.run should drop stale refusal/error/traceback/outputs keys from run_config.json before the new invocation writes its state.
  evidence: Edge review E5: the state update merges keys, so a refused-then-resumed run ends with status complete next to an old refusal message. Same root cause as the 4a E3 entry above; fix both together.
- source_spec: `_bmad-output/implementation-artifacts/spec-group-importance.md`
  summary: The README project tree omits block_ablation.py, phishfuzzer_test.py, download_phishfuzzer.py, distilbert_external.py and their tests from earlier phases.
  evidence: The tree lists group_importance.py and deployment_cost.py but not these files, which exist at the root and in tests/; the omission predates the group-importance change.
- source_spec: `_bmad-output/implementation-artifacts/spec-augmented-training.md`
  summary: The augment_training.py compare frozen arm on transformed test copies is re-vectorised under PYTHONHASHSEED=0, so its deltas mix the transform with Doc2Vec re-inference drift (up to 0.33–0.41 on unchanged rows), and the AGENTS.md entry does not state the drift.
  evidence: runs/2026-12-03_augment_compare run_config.json vectorization_checks (frozen unchanged_doc2vec_max_abs_diff 0.329 / 0.412 / 0.200, augmented 0); earlier re-inference gave 0 label flips (3a 200/200, deployment cost 1,000 rows), so the effect is probably small. An identity-control arm (frozen run re-vectorised on the untransformed test) would measure it.
- source_spec: `_bmad-output/implementation-artifacts/spec-augmented-training.md`
  summary: The AGENTS.md augment_training entry reports the new run's transformed-test FPR (0.043–0.048 vs 0.022 on v6 test) without the frozen side, whose direction differs by transform (strip_headers 0.110 → 0.043, both 0.029 → 0.048).
  evidence: runs/2026-12-03_augment_compare/transformed_test.csv FPR rows; README.md already shows both sides.
- source_spec: `_bmad-output/implementation-artifacts/spec-headerless-threshold.md`
  summary: The AGENTS.md headerless_threshold entry gives "strip_headers copy 5 / 78,393" without saying it is the transformed test copy and omits the validation copy's own route count (6 / 78,656).
  evidence: routes.csv of runs/2026-12-04_headerless_threshold; README.md already labels both correctly.
- source_spec: `_bmad-output/implementation-artifacts/spec-calibration.md`
  summary: The AGENTS.md root-tests sentence for the calibration suite ("403 of 403 ran") sits before two older entries and breaks the "N of N+1 passed and 1 skipped" pattern.
  evidence: AGENTS.md "Root tests" bullet after the 2026-12-04 calibration change; blind and verification-gap reviews.
- source_spec: `_bmad-output/implementation-artifacts/spec-calibration.md`
  summary: The AGENTS.md calibration entry lacks the "never edit … for it" list that every other experiment entry carries.
  evidence: The spec's Never list (train.py, evaluate.py, ephishgen_*.py, distilbert_*.py, augment_training.py, headerless_threshold.py, …) is not mirrored in AGENTS.md.
- source_spec: `_bmad-output/implementation-artifacts/spec-calibration.md`
  summary: The AGENTS.md calibration entry's phrase "all plus each dataset_ablation group, all single-class" reads as if slice all were single-class.
  evidence: Only the per-dataset-group v6 slices are single-class; blind review.

- source_spec: `_bmad-output/implementation-artifacts/spec-bountakas-baseline.md`
  summary: The AGENTS.md Bountakas bullet omits the spec's never-edit file list and that torch/transformers/nltk/gensim are root .venv packages outside requirements.txt.
  evidence: Other phase bullets (4a, augmentation, calibration) carry both statements; the Bountakas bullet added in this change has neither.

- source_spec: `_bmad-output/implementation-artifacts/spec-bountakas-baseline.md`
  summary: download_bountakas_resources.write_manifest provenance (kept retrieved/method on re-run) and main() exit codes 1/2 have no tests.
  evidence: tests/test_bountakas_baseline.py never reads manifest content or calls dlb.main; pinned size/SHA-256 integrity is tested, so only provenance metadata and exit codes could regress silently.
