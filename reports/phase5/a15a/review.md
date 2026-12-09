# A15A final bounded delta review

**Recommendation: retain U01-I00. Stop weighting research.** The one approved tempered positive-account treatment reduces concentration as intended, but produces unacceptable ranking, low-FPR and robustness regressions. Recommend the verified candidate-only allocation optimization for explicit final integration approval. **A12 remains immutable/default/executable; no candidate final refit, default promotion or comprehensive selected-release benchmark was performed. Phase 5 remains IN PROGRESS.**

## One exact additional configuration

The [configuration](../../../configs/experiments.delta.a15a.v1.json) was recorded before any new fit: negatives 1; positives `0.5 + 0.5*N_positive/(A_positive*n_positive_for_account)`. Statistics come only from each original training fold. The 0.5 mixture is fixed, not tuned. Summing across each positive-containing account proves total positive mass=N_positive; all negative weights remain 1, so natural class objective mass and overall mean 1 are preserved (observed maximum floating summation error≈5.7e-14). No resampling, native class_weight, coefficient search, additional family or Cartesian experiment.

Exactly **3 fresh LR classifier fits PASS, 0 warnings**, using the exact checksum-bound U01 fold preprocessors and unchanged A10 effective parameters. No preprocessing fit, validation/stream learning or accepted classifier retraining. Source/row/index/account isolation/eligibility/state/positive scores verified; original validation prevalence preserved. Retained A12/U01 evidence reused. Fixed comparison bands required consistent outside-account evidence, with overall/low-FPR/robustness guardrails; marginal evidence retains U01. These bands are review aids, not statistical tests or automatic promotion.

| Configuration | Mean AP | AP descriptive SD | ROC-AUC | Overall low-FPR recall | Outside-six AP |
|---|---|---|---|---|---|
| F01-I00 | 0.894352 | 0.062468 | 0.983979 | 0.838307 | 0.168850 |
| U01-I00 | 0.913267 | 0.040781 | 0.986007 | 0.873567 | 0.187654 |
| U01-W15T | 0.862201 | 0.055441 | 0.978587 | 0.799246 | 0.189285 |


Weighted minus U01: overall AP **−0.051065**, recall **−0.074322**; outside AP only **+0.001632**, outside AUC **−0.020413**. Outside AP improves only fold 2. Every overall fold AP drops more than the predeclared 0.02 flag; every corruption mean AP drops more than 0.01. No additional variants are justified.

| Configuration | Fold | Status | AP | ROC-AUC | Recall@FPR≤1% |
|---|---|---|---|---|---|
| F01-I00 | 1 | REUSED | 0.958541 | 0.992675 | 0.934272 |
| F01-I00 | 2 | REUSED | 0.833761 | 0.975087 | 0.720183 |
| F01-I00 | 3 | REUSED | 0.890753 | 0.984176 | 0.860465 |
| U01-I00 | 1 | REUSED | 0.958242 | 0.992894 | 0.929577 |
| U01-I00 | 2 | REUSED | 0.878696 | 0.979490 | 0.802752 |
| U01-I00 | 3 | REUSED | 0.902862 | 0.985638 | 0.888372 |
| U01-W15T | 1 | PASS | 0.925865 | 0.989614 | 0.892019 |
| U01-W15T | 2 | PASS | 0.836186 | 0.973829 | 0.756881 |
| U01-W15T | 3 | PASS | 0.824553 | 0.972319 | 0.748837 |


Three unweighted fold means/sample SD(ddof1) are descriptive, not confidence intervals. This is repeated S03 development, not an independent untouched/temporal/hidden-stream test.

## Objective mass and account evidence

| Fold | N positive | Positive accounts | Dominant positive share AFTER | BEFORE | Max positive weight | Positive weight ESS | All-row weight ESS |
|---|---|---|---|---|---|---|---|
| 1 | 433 | 43 | 0.488775 | 0.884527 | 5.534884 | 155.531617 | 9511.762502 |
| 2 | 428 | 35 | 0.506909 | 0.899533 | 6.614286 | 139.350689 | 9477.744699 |
| 3 | 431 | 30 | 0.528384 | 0.923434 | 7.683333 | 123.542198 | 9241.330949 |


Positive total masses remain 433/428/431 and negative totals 9797/9866/9781. Dominant positive mass changes 383→211.640,385→216.957,398→227.733; other-positive mass changes 50→221.360,43→211.043,33→203.267. Per-fold complete positive/all weight distributions, maxima and masses are in [results.json](results.json). Algebraic weight ESS does not imply independent account diversity. Correcting objective concentration alone did not resolve unseen-account generalization for this fixed treatment; no causal claim is made.

Outside support remains 13/20/30 positives, across 9/17/22 positive-containing accounts. Both threshold definitions are explicit:

| Configuration | Fold | Pos | Neg | AP | ROC-AUC | TP / FP at SUBGROUP threshold | TP / FP at OVERALL-fold threshold |
|---|---|---|---|---|---|---|---|
| F01-I00 | 1 | 13 | 4899 | 0.350762 | 0.898142 | 5 / 4 | 5 / 42 |
| F01-I00 | 2 | 20 | 4831 | 0.050693 | 0.811882 | 2 / 5 | 2 / 43 |
| F01-I00 | 3 | 30 | 4921 | 0.105095 | 0.899668 | 11 / 45 | 8 / 37 |
| U01-I00 | 1 | 13 | 4899 | 0.370025 | 0.902633 | 6 / 45 | 5 / 27 |
| U01-I00 | 2 | 20 | 4831 | 0.048065 | 0.824695 | 2 / 7 | 2 / 37 |
| U01-I00 | 3 | 30 | 4921 | 0.144871 | 0.907763 | 9 / 38 | 9 / 38 |
| U01-W15T | 1 | 13 | 4899 | 0.366612 | 0.895222 | 5 / 5 | 5 / 38 |
| U01-W15T | 2 | 20 | 4831 | 0.081863 | 0.818609 | 2 / 10 | 2 / 44 |
| U01-W15T | 3 | 30 | 4921 | 0.119381 | 0.860022 | 8 / 43 | 8 / 43 |


At subgroup-specific diagnostics, outside summed TP: A12 **18/63**, U01 **17/63**, weighted **15/63**. At the OVERALL-fold diagnostic threshold: A12 **15/63 with 122 FP**, U01 **16/63 with 102 FP**, weighted **15/63 with 125 FP**. Thus A14's18→17 observation concerns subgroup-specific retuning; it does not establish a decline at the overall fold diagnostic. The latter is still label-aware per-model/per-fold analysis, not a common calibrated operating point or selected serving threshold. Subgroup FPR need not remain≤1% when only the overall fold is constrained. One-session differences remain uncertain with sparse support.

| Configuration | Fold | Positive accounts | Mixed-class accounts | Mixed-account mean AP | Mixed-account mean AUC |
|---|---|---|---|---|---|
| F01-I00 | 1 | 9 | 9 | 0.423801 | 0.872956 |
| F01-I00 | 2 | 17 | 17 | 0.488442 | 0.886896 |
| F01-I00 | 3 | 22 | 22 | 0.471694 | 0.911030 |
| U01-I00 | 1 | 9 | 9 | 0.432396 | 0.878127 |
| U01-I00 | 2 | 17 | 17 | 0.429634 | 0.885566 |
| U01-I00 | 3 | 22 | 22 | 0.517992 | 0.915082 |
| U01-W15T | 1 | 9 | 9 | 0.414057 | 0.829453 |
| U01-W15T | 2 | 17 | 17 | 0.365362 | 0.861380 |
| U01-W15T | 3 | 22 | 22 | 0.433111 | 0.844641 |


Outside account-macro AP declines in all three weighted folds. One-class AP/AUC is NOT_REPORTED; account distributions condition on support and are not comparable to session-weighted AP without prevalence context. [Full distributions](results.json) include separate positive-account recall distributions at subgroup and overall-fold thresholds. No account IDs are public.

## Same-fitted raw corruption and serving

| Configuration | Single raw scenario | Mean AP | ROC-AUC | Low-FPR recall |
|---|---|---|---|---|
| F01-I00 | blank_timestamp | 0.896243 | 0.984045 | 0.844430 |
| F01-I00 | invalid_handshake | 0.782539 | 0.973115 | 0.699791 |
| F01-I00 | invalid_retry | 0.842870 | 0.978334 | 0.764341 |
| F01-I00 | truncated_sensor | 0.853767 | 0.975254 | 0.789192 |
| U01-I00 | blank_timestamp | 0.914333 | 0.985953 | 0.879719 |
| U01-I00 | invalid_handshake | 0.825239 | 0.977747 | 0.773399 |
| U01-I00 | invalid_retry | 0.875038 | 0.981862 | 0.804296 |
| U01-I00 | truncated_sensor | 0.882193 | 0.978191 | 0.830498 |
| U01-W15T | blank_timestamp | 0.864126 | 0.978779 | 0.808448 |
| U01-W15T | invalid_handshake | 0.726707 | 0.957684 | 0.631133 |
| U01-W15T | invalid_retry | 0.793642 | 0.968511 | 0.697319 |
| U01-W15T | truncated_sensor | 0.854794 | 0.974705 | 0.784091 |


Existing A12/U01 corruption predictions are reused. New weighted corruption goes through the shared production extractor on the same original held-out rows, one scenario at a time. Full retained-source eligibility/genuine-score coverage; matched comparisons, outside-account behavior at both diagnostic thresholds and account distributions are retained. The treatment worsens all four overall corruption AP means, including invalid-handshake 0.726707 versus U01's0.825239. Recovery coverage does not establish ranking reliability.

Independent recomputation checks **46,104 retained/new held-out prediction rows**, nine fold identities/metrics, train-only literal weight formula/class mass and both threshold definitions, plus 12 new weighted full-corruption checks. Actual isolated nine-pin serving with fit APIs blocked: six private U01/weighted prototype bundles serialize/load and produce finite positive-class scores, batch/single parity≤1e-12; fitted state unchanged. These are intermediate fold bundles, not final artifacts or full T08 closure.

Independent recomputation here means separate verification code by the implementing agent, not an external review or independent retraining claim. The next review gate remains explicit.

## One localized performance investigation

The candidate-only [prototype](../../../src/fraud_pipeline/candidate_fast.py) constructs a single float64 numeric block and three nullable Python-string columns in canonical order. It avoids 66 per-column assignments/casts and removes the first redundant full validation. **Before any score, unchanged U01/A9 preprocessing still validates all 69 slots**: exact header/three UA fields and all 66 non-UA dtypes/constraints, including joint sensor coverage/statistics and permission coverage/count rules. No new parser, duplicate validator, fitted-transform implementation, cached mutable input, batching or worker architecture. Internal allocation helper is explicitly unvalidated until the mandatory transform; public canonical_frame and protected A12 bindings remain unchanged.

![Matched prototype measurements](matched_performance.png)

Matched warm ABBA, same process/bundle/12 raw fixtures per fold, one warmup per block, CPU quota=1 / threads=1: **72.866→27.566ms (62.17% lower)**. All three folds improve. Boundary: raw validation/extraction→genuine score, excludes queue/sink/load/imports; fresh identity per independent fixture. This is not full application throughput/SLA evidence.

Exact canonical values/dtypes on 128 evenly-spaced actual rows and all fixture variants; exact transformed values; schema/order/dtype/missing/corrupted/unseen/all-missing-fold/joint-invariant rejection parity; prediction maxΔ≤1.12e-16 and fitted-state/serialization invariance PASS. **270 relevant synthetic regression tests PASS in33.64s**, including 32 new delta tests. Accepted lifecycle review is retained; streaming/lifecycle code is unchanged. [Independent verification](independent_verification.json).

The first test command could not start because Docker Desktop was stopped. Starting the installed Desktop restored the same existing pinned images; no WSL reset/dependency upgrade or runtime substitution. No classifier fit preceded that recovery. Tests/three-fit run/independent checks then passed without changed settings or model retries.

## Reproduction commands and private prerequisites

Use the existing approved experiment/serving images. Synthetic tests need only repository source and the committed A12 artifact. New fits require the original labelled CSV, accepted frozen Phase1 directory and exact retained A14 candidate registry/bundles/predictions; these are intentionally private. A fresh delta destination is required, with no implicit retry.

```sh
make a15a-test
make a15a-targeted INPUT_DIR=data PRIVATE_DIR=../private-phase1 \
  A14_PRIVATE_DIR=../private-a14 A14_CANDIDATE_RUN=candidates-run02 \
  A15A_PRIVATE_DIR=../private-a15a A15A_REPORT_DIR=../reproduced-a15a
```

Actual authoring runs used the equivalent Docker commands directly (CPU quota=1 / threads=1); new Make wrappers were not separately executed. Training module/arguments: `python -m experiments.final_delta --train /data/train.csv --frozen-dir /frozen --a14-registry /evidence/candidates-run02/serving_registry.json --output /delta/weighted --report /reports`. Mount public source at`/app` read-only, original train/frozen at`/data/train.csv` and`/frozen` read-only, A14 root at`/evidence` read-only, fresh private delta at`/delta` and aggregate output at`/reports`. No stream data is used for fitting.

For independent verification, mount source at`/code` read-only and use `PYTHONPATH=/code/src:/code` in the pinned serving image, with the same data/private mounts. Run `python -m verification.final_delta --train /data/train.csv --frozen-dir /frozen --a14-registry /evidence/candidates-run02/serving_registry.json --delta-private /delta --results /reports/results.json --report /reports/independent_verification.json`. It performs no fitting and produces only private prototype objects plus safe aggregates. This source-mounted compatibility check is not a fresh-checkout/final-release packaging claim. `python -m analysis.final_delta_report` regenerates this report/figure from safe aggregates only.

## Exact integration proposal — NOT IMPLEMENTED / requires approval

Approve **M02 / I00 / U01 major_numeric** and candidate-only fast path as the preferred release. Keep original `artifacts/model.joblib`, `manifest.json`, `feature_schema.json` byte-identical for A12. Proposed new release directory: **`artifacts/releases/ua-major-i00-v1/`**, with the same three physical filenames. No CV bundle becomes final; after approval fit one fresh full-training preprocessor/classifier on 15,368 eligible labelled sessions, no stream input or in-sample generalization claim.

Proposed artifact contract:

| Field / component | Exact proposal |
|---|---|
| Manifest format | `artifact_format="joblib.fitted-inference"`, `artifact_format_version="2.0.0"`, release_id=`ua-major-i00-v1`; reject other versions |
| Payload | `FastCandidateInference(MajorPreprocessor("major_numeric"), fresh LogisticRegression)`; complete fitted state only, no raw records/IDs/predictions/weights/training orchestration |
| Input/model layouts | Source canonical schema 1.0.0 / 69 typed slots; explicit 67-predictor projection;141 transformed slots with exact learned names/order/dtypes |
| Actual encoded order | 63 non-UA numeric values, 63 fixed non-UA masks, 13 structured OHE columns, scaled `ua_major`, then `missing__ua_major`; do NOT regroup into a different 64+64+13 order |
| Schema component | Original canonical 69-source contract + versioned U01 projection/removal/provenance and full transformed 141 layout; all four raw sources meaningfully represented |
| Fitted preprocessing state | Complete A9base manifest; explicit UA median/fallback 0, UA StandardScaler mean/variance/scale/sample count, fixed masks, structured vocabularies+reserved missing/unseen behavior |
| Model/score | Exact effective A10 LR defaults, I00/no weights/resampling/calibration/threshold; binary classes 0/1 and actual positive index; continuous positive 1 score, finite [0,1] |
| Bindings | Training sourceSHA/observed row+class counts, UTCcreation, approved runtime+dependency pins, exact baseline core/schema/preprocessing AND candidate_ua/candidate_fast code hashes, fitted-layout/state fingerprints |
| Integrity | Component sizes/SHA256, normalized estimator-state hashing via existing estimator_state_hash semantics; trusted joblib only, checksum is integrity relative to trusted manifest, not authenticity/sandbox |

Proposed **new inference-only `release_artifacts.load_release()` dispatcher**: inspect manifest version, delegate 1.0.0 to existing untouched `load_artifact()`, validate 2.0.0 strictly before trusted deserialization and validate fitted classes, concrete preprocessor/base/scaler/encoder states, constraints/layout 141 and score interface afterward. Unsupported/missing/corrupt/incompatible fails before acceptance, no repair/refit/automatic model fallback. Expose the existing `.inference`, `.manifest`, `score_outcome`, `predict_canonical` interface. No registry/plugin/hot swapping.

Only after approval wire startup loader once and change CLI/Make default model directory to the new release, keeping explicit `--model-dir artifacts` / `MODEL_DIR=artifacts` as executable A12 fallback. Keep producer/queue/worker/output/accounting contracts unchanged. Loader/manifest/default changes are a concrete approval proposal here, not current implementation or relaxed integrity checks.

## Remaining verification and stopping point

After explicit model/path/format/loader approval: one candidate final refit and private artifact audit; actual final-format pre/post/batch/single/raw/state parity and failure cases; full 4,430 replay with independent reconciliation and eight recoveries; comprehensive T11–T14/T16 fault/saturation/signals/cleanup; controlled selected-release latency/throughput/CPU/memory benchmark; then Phase 6 fresh-checkout/Make/README and final submission review. Reuse valid A12/A14 evidence; no further modeling search. Phase5 is not VERIFIED until these actual gates pass.

Stop at the final decision gate. The additional weighting direction is closed with negative evidence; recommend **unweighted U01 plus the verified allocation prototype**, subject to explicit final integration approval. Baseline remains default; no production promotion, final refit or recruiter submission.
