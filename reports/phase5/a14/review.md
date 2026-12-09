# A14 targeted Phase 5 decision package

**P5-00–03 targeted scope complete. Phase 5 remains IN PROGRESS.** Recommend **U01-I00 (LR with UA major-only numeric representation)** as the challenger for explicit model/contract approval. It improves overall ranking, fold stability and known-corruption robustness while retaining meaningful use of all four raw sources. Unseen-account limitations remain material; this is not a highest-AP-only promotion or a claim that every objective improved. **The default remains immutable baseline-a12-v1, LR I00/F01. No candidate final refit, default replacement or comprehensive post-selection verification occurred.**

## Lifecycle finding and full baseline reference

The previous consumer used a stale Empty observation followed by producer_done. Deterministic event gates reproduced Empty → final enqueue → EOF/done → consumer exit: received=1/accepted=1/finalized=0/pending=1/unfinalized=1, EOF=true, exit=1/root completion. The minimal correction obtains a NEW nonblocking queue observation after completion. Since the only producer performs no puts after setting completion, a new Empty is then terminal. No qsize correctness, sentinel, queue.join or architecture change was introduced. Regression covers EOF, last enqueue, healthy graceful drain, fatal abort/root preservation, bounded saturation and thread cleanup. [Code](../../../src/fraud_pipeline/streaming.py), [gated regression](../../../tests/test_phase5.py).

Official production CLI full replay with unchanged A12 artifact: **4,430 received/accepted/genuinely scored/finalized; 4,422 clean / 8 recovered / 0 failed; 0 pending/unfinalized; load count=1; EOF=true; exit=0; fitted state unchanged**. Independent offline evaluator checks every original index, identity/multiplicity/order, status/issue list, genuine batch reference and all counters, without importing streaming orchestration. Max absolute score difference **9.99e-16**, rtol=atol=1e-12. The eight recoveries are exactly two missing timestamps, two truncated JSON, two invalid handshake values and two invalid retry counts. Input/artifact hashes unchanged.

The finite instrumented reference took **348.882s**, **12.698 genuinely flushed scores/s**, queue capacity=64 / peak=64; not a controlled benchmark matrix. Source stream is unlabelled, so no stream accuracy/generalization claims are made. [Independent reconciliation](baseline_replay.json).

## Fixed experiments and observed comparisons

Versioned [experiment configuration](../../../configs/experiments.targeted.a14.v1.json) and [candidate UA contract](../../../configs/candidate_ua.a14.v1.json) were recorded before new fits. Exact A10 LR settings/A9 base preprocessing, original S03 indices/natural validation distribution/train-only fitting remain unchanged. **12 new fits PASS, 0 warnings; 6 exact F01/F05 fold results reused**. Actual summed classifier-fit wall time 0.950s; fit/diagnostic execution 41.765s excluding initial context verification. No HPO, resampling, calibration or serving threshold selection.

| Configuration | Mean AP | AP descriptive SD | ROC-AUC | Recall@FPR≤1% | Outside-six AP |
|---|---|---|---|---|---|
| F01-I00 | 0.894352 | 0.062468 | 0.983979 | 0.838307 | 0.168850 |
| F05-I00 | 0.912506 | 0.041648 | 0.985780 | 0.879827 | 0.190241 |
| U01-I00 | 0.913267 | 0.040781 | 0.986007 | 0.873567 | 0.187654 |
| U02-I00 | 0.903452 | 0.026869 | 0.984844 | 0.867322 | 0.178376 |
| F01-W05S | 0.894715 | 0.062578 | 0.984012 | 0.839857 | 0.177236 |
| F01-W05I | 0.893145 | 0.065227 | 0.983883 | 0.839857 | 0.175799 |


Unweighted three-fold means/sample SD(ddof1) are descriptive, not confidence intervals. Full paired per-fold changes are in [results.json](results.json).

![Fold comparison](fold_comparison.png)

Source: actual retained/new frozen-fold predictions. Fold2 remains difficult, especially outside dominant accounts. U01 improves AP in folds 2–3, with a small fold 1 decline; its overall low-FPR recall also declines slightly in fold1. Full per-fold results:

| Configuration | Fold | Fit status | AP | ROC-AUC | Recall@FPR≤1% | Encoded dimensions |
|---|---|---|---|---|---|---|
| F01-I00 | 1 | REUSED | 0.958541 | 0.992675 | 0.934272 | 145 |
| F01-I00 | 2 | REUSED | 0.833761 | 0.975087 | 0.720183 | 145 |
| F01-I00 | 3 | REUSED | 0.890753 | 0.984176 | 0.860465 | 145 |
| F05-I00 | 1 | REUSED | 0.958532 | 0.992520 | 0.948357 | 139 |
| F05-I00 | 2 | REUSED | 0.877421 | 0.979294 | 0.802752 | 139 |
| F05-I00 | 3 | REUSED | 0.901566 | 0.985526 | 0.888372 | 139 |
| U01-I00 | 1 | PASS | 0.958242 | 0.992894 | 0.929577 | 141 |
| U01-I00 | 2 | PASS | 0.878696 | 0.979490 | 0.802752 | 141 |
| U01-I00 | 3 | PASS | 0.902862 | 0.985638 | 0.888372 | 141 |
| U02-I00 | 1 | PASS | 0.930789 | 0.989733 | 0.915493 | 144 |
| U02-I00 | 2 | PASS | 0.877077 | 0.979577 | 0.802752 | 144 |
| U02-I00 | 3 | PASS | 0.902489 | 0.985222 | 0.883721 | 144 |
| F01-W05S | 1 | PASS | 0.959496 | 0.992844 | 0.934272 | 145 |
| F01-W05S | 2 | PASS | 0.834602 | 0.975270 | 0.720183 | 145 |
| F01-W05S | 3 | PASS | 0.890045 | 0.983923 | 0.865116 | 145 |
| F01-W05I | 1 | PASS | 0.960023 | 0.992987 | 0.934272 | 145 |
| F01-W05I | 2 | PASS | 0.829707 | 0.974898 | 0.720183 | 145 |
| F01-W05I | 3 | PASS | 0.889704 | 0.983765 | 0.865116 | 145 |


### Candidate semantics and assignment compliance

F05 removes UA entirely. The original assignment explicitly values meaningful normalization/use of four raw fields and describes simply dropping them as a weak answer; it does not state a numeric UA performance acceptance rule. Retained approved scope deliberately represents all four sources. Therefore **F05 is valuable diagnostic evidence but is not recommended as final under that scope**.

Actual UA contains one gcapp application family, four major releases and 120 full versions; browser/device information is not supplied. No external enrichment or invented browser/device signal is used. U01 reuses the production three-format parser and canonical ua_major, removes minor/patch values AND masks, then applies train-only median/fallback0, StandardScaler(values only) and a fixed unscaled missing mask. U02 uses a training-only major-release one-hot vocabulary with fixed missing category/unseen all-zero. OS/channel remain structured predictors and UA consistency metadata, with no cross-fill. Both retain four-source coverage. U02 loses appreciable fold 1 AP and is not preferred.

The shared canonical source representation stays 69 slots. F05 projects 66→139 encoded; U01 projects 67→141 (64 numeric values + 64 masks + 13 categorical columns); U02 projects 67→144 (63 values + 63 masks + 13 structured-category + 5 major-category columns). A12 stays 69→145. Separate candidate contract/code, no overwrite of canonical v1.0.0. Synthetic missing/unseen/all-missing tests and actual retained-source eligibility checks PASS.

### Outside-dominant-six and account distributions

These are fixed Phase1 **label-aware retrospective diagnostics**, not independent tests or causal evidence. Outside support is only 13/20/30 positives, across 9/17/22 positive-containing accounts. Do not interpret fold SD as uncertainty coverage.

Outside prevalence is substantially lower than overall prevalence. AP is prevalence-sensitive, so the outside-versus-overall AP gap alone is not proof of a shortcut. Paired comparisons within the same subgroup, ROC-AUC, low-FPR diagnostics and account support provide additional context.

| Configuration | Fold | Pos | Neg | AP | ROC-AUC | Low-FPR recall | TP | FP |
|---|---|---|---|---|---|---|---|---|
| F01-I00 | 1 | 13 | 4899 | 0.350762 | 0.898142 | 0.384615 | 5 | 4 |
| F01-I00 | 2 | 20 | 4831 | 0.050693 | 0.811882 | 0.100000 | 2 | 5 |
| F01-I00 | 3 | 30 | 4921 | 0.105095 | 0.899668 | 0.366667 | 11 | 45 |
| F05-I00 | 1 | 13 | 4899 | 0.372348 | 0.895772 | 0.538462 | 7 | 41 |
| F05-I00 | 2 | 20 | 4831 | 0.047591 | 0.823939 | 0.100000 | 2 | 7 |
| F05-I00 | 3 | 30 | 4921 | 0.150786 | 0.907600 | 0.300000 | 9 | 33 |
| U01-I00 | 1 | 13 | 4899 | 0.370025 | 0.902633 | 0.461538 | 6 | 45 |
| U01-I00 | 2 | 20 | 4831 | 0.048065 | 0.824695 | 0.100000 | 2 | 7 |
| U01-I00 | 3 | 30 | 4921 | 0.144871 | 0.907763 | 0.300000 | 9 | 38 |
| U02-I00 | 1 | 13 | 4899 | 0.351560 | 0.872423 | 0.384615 | 5 | 3 |
| U02-I00 | 2 | 20 | 4831 | 0.047609 | 0.826278 | 0.100000 | 2 | 7 |
| U02-I00 | 3 | 30 | 4921 | 0.135959 | 0.904498 | 0.333333 | 10 | 47 |
| F01-W05S | 1 | 13 | 4899 | 0.346393 | 0.900137 | 0.384615 | 5 | 5 |
| F01-W05S | 2 | 20 | 4831 | 0.083824 | 0.812016 | 0.100000 | 2 | 5 |
| F01-W05S | 3 | 30 | 4921 | 0.101491 | 0.897826 | 0.400000 | 12 | 47 |
| F01-W05I | 1 | 13 | 4899 | 0.346943 | 0.902335 | 0.384615 | 5 | 5 |
| F01-W05I | 2 | 20 | 4831 | 0.083854 | 0.814728 | 0.100000 | 2 | 5 |
| F01-W05I | 3 | 30 | 4921 | 0.096599 | 0.896349 | 0.366667 | 11 | 47 |


The U01 outside-six fold-mean recall 0.287179 is slightly above baseline 0.283761, **but summed fold-diagnostic TP is17/63 versus18/63**: fold 1 gains one, fold 3 loses two. F05 has 18/63, W05S 19/63, W05I 18/63. Each fold/subgroup threshold is chosen solely by the approved descriptive diagnostic, with complete ties/integer FP feasibility; no deployment threshold is selected and no common calibrated operating point is implied. Mean AP improvement does not establish consistently better low-FPR detection. Sparse fold 2 account-macro AP also declines for U01.

| Configuration | Fold | All accounts | Positive accounts | Mixed-class accounts | Mixed-account mean AP | Mixed-account mean AUC |
|---|---|---|---|---|---|---|
| F01-I00 | 1 | 45 | 9 | 9 | 0.423801 | 0.872956 |
| F01-I00 | 2 | 44 | 17 | 17 | 0.488442 | 0.886896 |
| F01-I00 | 3 | 45 | 22 | 22 | 0.471694 | 0.911030 |
| F05-I00 | 1 | 45 | 9 | 9 | 0.432155 | 0.877292 |
| F05-I00 | 2 | 44 | 17 | 17 | 0.428738 | 0.885636 |
| F05-I00 | 3 | 45 | 22 | 22 | 0.520399 | 0.915619 |
| U01-I00 | 1 | 45 | 9 | 9 | 0.432396 | 0.878127 |
| U01-I00 | 2 | 44 | 17 | 17 | 0.429634 | 0.885566 |
| U01-I00 | 3 | 45 | 22 | 22 | 0.517992 | 0.915082 |


Account means condition on mixed-class support; one-class accounts have NOT_REPORTED AP/AUC and are counted separately. These means differ from session-weighted AP and can look optimistic when negative-only accounts are excluded. Full support/quantiles/recall distributions are in results.json; no account IDs are public.

### Account weighting: bounded negative evidence

W05S uses n_train(account)^(-1/2); W05I uses n_train(account)^(-1); each normalized to training mean1. All counts come only from original training folds, no validation labels/accounts, no native class_weight or class renormalization. These reduce unequal TOTAL account mass but **do not reduce dominant-six POSITIVE objective mass**, which slightly increases: overall account session frequency is not positive-label frequency. W05S outside AP gains mostly in fold 2, declines in folds 1/3; one extra outside diagnostic TP is insufficient evidence to combine or promote. Inverse weighting slightly reduces overall AP. Stop after the declared two configurations; no Cartesian combinations.

Weighting changes the fitted objective and score scale; outputs remain continuous ranking scores, not calibrated probabilities.

## Recovery robustness and serving feasibility

Same fitted fold models, original held-out rows and actual production raw extraction; separate blank timestamp/truncated sensor/invalid handshake/invalid retry scenarios. All scenarios retain full eligibility/genuine-score coverage; no direct transformed-column masking, refit or hidden stream labels. Matched comparisons, score-change summaries and all per-fold metrics are retained.

![Corruption comparison](corruption_comparison.png)

Source: actual same-fitted raw-input stress. U01 AP under invalid handshake≈0.82524 versus baseline≈0.78254, but its clean≈0.91327 still drops materially. Recovery success is score coverage, not reliable ranking. Timestamp stress slightly increases AP in this development study; this is not evidence to delete timestamps or intentionally corrupt production inputs.

Using only retained corruption predictions, the fixed outside-six diagnostic gives:

| Configuration | Scenario | Outside mean AP | Outside low-FPR recall |
|---|---|---|---|
| F01-I00 | blank_timestamp | 0.177124 | 0.283761 |
| F01-I00 | truncated_sensor | 0.120750 | 0.180342 |
| F01-I00 | invalid_handshake | 0.094361 | 0.312821 |
| F01-I00 | invalid_retry | 0.121547 | 0.233761 |
| F05-I00 | blank_timestamp | 0.191801 | 0.309402 |
| F05-I00 | truncated_sensor | 0.125639 | 0.217094 |
| F05-I00 | invalid_handshake | 0.117380 | 0.323932 |
| F05-I00 | invalid_retry | 0.132695 | 0.211538 |
| U01-I00 | blank_timestamp | 0.193428 | 0.309402 |
| U01-I00 | truncated_sensor | 0.128223 | 0.191453 |
| U01-I00 | invalid_handshake | 0.119348 | 0.323932 |
| U01-I00 | invalid_retry | 0.137080 | 0.211538 |


Source: [216 fixed subgroup checks](corruption_subgroups.json), zero new fits/scoring calls. U01 improves outside mean AP across these four scenarios, but invalid-retry low-FPR recall remains lower than A12. Full per-fold/support/paired changes are retained; overall corruption gains are not assumed to transfer uniformly outside dominant accounts. Existing F01 stress scores were also recomputed read-only as a shared numerical control/parity check; no baseline classifier retraining occurred.

Private experimental fold bundles: actual joblib round-trip, positive-class invariants, batch/single parity≤1e-12, no fitting and fitted-state invariance PASS. Nine-pin isolated serving environment imports no training/experiment/analysis code and has no imblearn/pytest/matplotlib dependency. No intermediate bundles are published.

| Configuration | Mean fold-bundle bytes | Mean warm load ms | Mean raw→score ms |
|---|---|---|---|
| F01-I00 | 10604 | 16.836306 | 71.934903 |
| F05-I00 | 10231 | 15.443239 | 73.335698 |
| U01-I00 | 10524 | 13.534869 | 72.776386 |
| U02-I00 | 10595 | 14.284307 | 73.369317 |
| F01-W05S | 10592 | 12.921812 | 70.244869 |
| F01-W05I | 10594 | 12.748497 | 69.615594 |


Serving workloads: first 8 original held-out rows/fold plus 4 corrupted equivalents, one warmup, three repeats, CPU quota=1 / threads=1. Timings exclude queue/log/sink/imports, on a shared host. Existing final baseline loader intentionally does not accept experimental candidate contracts; dependency/numerical feasibility PASS does not close final candidate artifact T08. Promotion needs explicit model/contract approval, versioned metadata/loader compatibility and reproducible final refit. A12 remains executable/default/fallback.

Load timings are joblib deserialization only, excluding imports/final manifest compatibility checks; do not compare them to complete production load_artifact startup. Each benchmark fixture is an independent inference call with fresh identity scope; copied corruptions are not a replay that bypasses per-run duplicate policy.

## Performance diagnosis and localized improvement

![Performance diagnosis](performance_diagnosis.png)

Source: executed warm 32-row × 3 component diagnosis; intrusive cProfile separately labelled. Validation/extraction≈0.198ms versus profiled≈0.521ms, typed-frame≈37.085ms, preprocessing≈26.652ms, classifier≈0.130ms. The Python extraction profiler contributes≈0.323ms, so it is not the main root cause. [Component evidence](component_profile.json) includes CSV reading; [operational microdiagnosis](operational_profile.json) additionally measures queue operations, metric updates/snapshots, JSONL and terminal write/flush. These isolated costs exclude thread contention/real sink effects and are not additive replay latency.

The new UA candidate initially validated 69 fields, then its unchanged A9 base validated 66 again. Local correction checks exact 69-column header, validates 3 UA fields and delegates ALL 66 non-UA constraints (including joint sensor/permission checks) to A9base once. Protected core/artifact/default runtime unchanged. Matched ABBA 12 raw records/fold, same process/bundle/CPU quota=1 / threads=1: U01 mean **89.477→66.331ms**, **25.9% lower**, per-fold reductions24.4–27.4%; U02 also improves. Full held-out and72stress comparisons after optimization have **max scoreΔ0**, transformed fixture values identical, fitted state unchanged. Independent rejection tests retain schema/order/dtype, UA/non-UA and joint constraints. [Before/after evidence](candidate_performance.json).

Canonical frame allocation and repeated pandas-heavy validation remain a larger opportunity. Optimizing protected core/source bindings would need a separate design/compatibility review; it was not changed just to obtain a speedup. No full application speedup, production SLA or constant-memory claim is made.

## Verification, failures and decision boundary

**324 regression tests PASS in34.13s**, including deterministic lifecycle tests, independent output-tamper rejection, candidate train-only/missing/unknown/constraints and accepted feature/artifact/metric regressions. Independent actual-data verifier checks **92,208 retained held-out predictions**,18fold identities/metrics,54subgroups/train-onlyweights and72stress cases; all match. [Verification](verification.json), [independent checks](independent_candidate_verification.json).

Observed debugging failures are retained: initial candidate transformer lacked sklearn BaseEstimator tags (fixed before predictive fits); initial reuse metadata key mismatch aborted setup before any new fit (corrected fitted-layout read); independent checker initially mishandled valid NOT_REPORTED low-FPR support; added stop fixtures initially set stop only when advancing generator to EOF, corrected to deterministic enqueue boundary. None required altered predictive settings or rerunning any completed classifier fit. Host WSL/Ubuntu failed to launch the new Make test target; equivalent exact Docker test command succeeded. Build/source checks and direct production CLI remain usable; no WSL/system reset was performed.

**Recommendation:** approve U01-I00 as the balanced challenger for the next release, with explicit acknowledgment that outside-account low-FPR detection is NOT consistently improved. A12 is the alternative if avoiding that unresolved trade-off is prioritized. F05 is strongest diagnostic competitor but removes UA; U02/weights are not preferred. No arbitrary composite score, automatic promotion or highest-AP-only rule.

Further class-conditional positive-account balancing could directly target the unresolved objective mass: proposed future w_positive=N_positive/(A_positive*n_positive_for_account), w_negative=1, all train-fold-only. This would preserve total natural class mass while equalizing positive-account mass; risks sparse-label leverage and clean ranking loss. **NOT_AUTHORIZED as a third weighting configuration**, no fit performed. Narrow corruption-aware training remains a proposal only, no augmentation study. IMP04/F06 and IMP06/HPO/synthetic oversampling remain deferred.

Repeated S03 development/selection bias, sparse retrospective subgroup evidence and no untouched independent/temporal/hidden-stream test remain limitations. **Stop at Final Candidate Decision Gate.** Final model/contract approval and candidate refit/promotion, selected-release full replay/reconciliation, comprehensive faults/saturation/signals/CPU-memory/benchmark and clean-checkout packaging are NOT RUN/not authorized by this targeted package. All 12 intended new fits PASS; no candidate final refit, extra combination, model expansion or recruiter submission.
