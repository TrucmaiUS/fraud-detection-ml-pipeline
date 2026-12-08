# Verified baseline model and serving artifact

User authorization A12 accepts the Stage B–E review and selects **Logistic Regression M02 / I00 / F01** for the baseline release. The objective is a complete, reliable and reproducible streaming submission before further model improvements. This is a deliberate baseline, not a permanent modeling freeze or the configuration maximizing every observed metric. **Final-artifact verification PASS; streaming Phase 4 and T09–T17 NOT RUN.**

## Selection and retained evaluation evidence

Average Precision is primary; ROC-AUC is secondary. R@1% is the approved empirical recall at FPR ≤1%, with integer feasibility and whole ties. It is a held-out diagnostic, not a serving threshold. Values below are unweighted means ± sample SD (ddof=1), descriptive rather than confidence intervals. They belong to retained frozen-fold experiments, not an independent evaluation of the all-data artifact.

| Retained configuration | AP mean ± SD | ROC-AUC mean ± SD | R@1% mean ± SD |
|---|---:|---:|---:|
| LR I00/F01 | 0.894352 ± 0.062468 | 0.983979 ± 0.008796 | 0.838307 ± 0.108751 |
| LR ROS/F01 | 0.896322 ± 0.048656 | 0.983850 ± 0.009194 | 0.852054 ± 0.084813 |
| LR I00/F05, no UA | 0.912506 ± 0.041648 | 0.985780 ± 0.006617 | 0.879827 ± 0.073177 |
| HGB I00/F01 | 0.837885 ± 0.099210 | 0.981005 ± 0.009452 | 0.807547 ± 0.134639 |
| MLP I00/F01 | 0.871397 ± 0.067854 | 0.978041 ± 0.012148 | 0.822830 ± 0.109611 |

LR has strong grouped-CV ranking and relatively stable results across candidate families. ROS has slightly higher mean AP, but its improvement is concentrated in fold 2 while AP falls in folds 1 and 3. Neither class balancing nor duplicated sessions creates independent positive-account diversity. I00 retains a simple objective, a small interpretable estimator and reproducible maintenance. In controlled recovery stress it degrades less than HGB for handshake and sensor loss. F01 intentionally retains all four raw feature groups. F05 has stronger predictive metrics and is acknowledged as an alternative hypothesis; it is not the approved baseline.

See the complete [Stage A screening](../stage_a/review.md) and [B–E paired comparisons, ablation, subgroup, recovery and serving evidence](../continuation/review.md). No accepted experiments were rerun for this release.

## Full-training refit and artifact

The [versioned A12 configuration](../../../configs/baseline.a12.v1.json) binds the original source, accepted feature/schema/preprocessing code, effective A10 settings, frozen S03 and retained experiment evidence. The training container receives no stream file. A fresh A9 preprocessor fits all 15,368 eligible original labeled rows, preserving row/label alignment. Exactly one fresh classifier is fitted on the original unweighted distribution. No fold model, class/sample weighting, resampling, calibration, threshold or HPO is used.

LR settings: lbfgs, C=1.0, l1_ratio=0.0 (sklearn 1.8 L2-equivalent), fit_intercept=True, max_iter=1000, random_state=42, default tol=0.0001, class_weight=None. The complete effective settings, including the library default deprecated-parameter sentinel, are in [manifest.json](../../../artifacts/manifest.json); the deprecated penalty argument is not explicitly passed.

Canonical shape: **15,368 × 69**; transformed shape: **15,368 × 145**. The latter contains 66 imputed/scaled values, 66 fixed unscaled pre-imputation masks and 13 training-fitted one-hot columns (including three reserved missing categories). Missing and unseen remain distinct. Numeric medians/fallbacks/scales and vocabulary are fitted only on training data and saved completely in the bundle. LR converged in **23 iterations**, with **zero warnings**. Classes are [0,1], positive label1 at column1. No in-sample predictive metrics are reported.

| Required component | Bytes | SHA-256 |
|---|---:|---|
| [model.joblib](../../../artifacts/model.joblib) | 10,553 | `dc26787a1e1a660bf92ebbfddfafdc4f1bd3d3fd33c43b6697009f0a43c1faa1` |
| [manifest.json](../../../artifacts/manifest.json) | 53,216 | `1a17a3e9bbf6267fbf10fc6fc6463c7c441011137868b969a38add9a82dd4091` |
| [feature_schema.json](../../../artifacts/feature_schema.json) | 50,057 | `4ff7c7690249c08a52f94ca1a05095ddf21a5efe1bcd8ec15056b97061d08061` |

The joblib contains only importable FittedInference, fitted A9 ModelPreprocessor and the final classifier. An object-graph/serialized-content audit found no private session/account IDs, raw rows, training label vectors, predictions, samplers or training orchestration. Learned coefficients, statistics and category vocabulary are intentional fitted model state. Manifest records runtime/dependencies, source fingerprint, canonical/transformed layouts and complete provenance, positive mapping, component checksums and UTC creation.

### Observed post-fit validation failure and correction

The first refit command completed its single classifier fit and serialized the model, then failed its startup estimator-state hash comparison. sklearn 1.8 binary LR constructs coef_ with singleton-axis stride (0,8); joblib restores identical values with stride (1160,8). The default object hash is stride-sensitive. Reconstructing the original stride from loaded values reproduced the recorded pre-serialization hash exactly.

The correction normalizes array copies to C order **for fingerprinting only**. It does not alter fitted values, predictor semantics, source contracts or the serialized model bytes. A regression fixture recreates the actual sklearn representation without fitting another classifier. The initial release is retained privately; the final model SHA is byte-identical. Only manifest state-hash metadata was corrected, and post-fit checks resumed using the same model and saved pre-serialization scores. The one-fit journal records one attempt; there was no second classifier fit.

The fit-only timer was **NOT_RECORDED** because the initial command failed before phase timers were persisted. It was not reconstructed or obtained by refitting. Actual UTC checkpoints bound a **0.621639s** interval covering preprocessing fit/transform, classifier fit, invariant scores and serialization; this is not a fit-only measurement. The entrypoint now persists a post-fit checkpoint before later checks for future authorized reproduction. [Refit/recovery evidence](refit.json) preserves the failure and timing limitation.

## Actual final-artifact verification

- Pre-serialization versus loaded scores on all **15,368** training sessions: maximum absolute difference **0**; no generalization metric computed.
- Isolated pinned serving image: **64 clean training inputs + eight confirmed damaged stream records**, shared raw extraction/typed canonical values/states/eligibility, genuine finite positive-class scores in [0,1]. Raw training scores match the pre-serialization reference; batch/single maximum absolute difference **6.94e-17**, within rtol=atol=1e-12.
- Five eligible synthetic valid/recovered records produce genuine classifier scores. Four ineligible cases (no substantive source, missing ID, unknown-only sources, duplicate identity after failed first occurrence) never enter the classifier.
- Startup and inference execute with fitting APIs blocked. Learned state remains invariant. imbalanced-learn, pytest and matplotlib are absent; training/analysis orchestration is not imported.
- Seven actual invalid-release scenarios fail explicitly: missing model, corrupt model, corrupt schema, unsupported format, incompatible runtime, wrong positive mapping and wrong input dimension. No repair, fitting fallback, fabricated scores or clipping.
- **122 synthetic tests PASS**: 86 retained experiment regression tests and 36 artifact tests, including analytic logistic expectations and the stride regression. Tests fit no predictive estimator.
- Three actual startup loads: 363.650, 137.002, 127.913 ms; median **137.002 ms**. Boundary includes manifest/runtime/source/checksum validation, joblib load and fitted-state/interface checks; excludes imports, uses warm OS cache. No latency SLA or streaming throughput claim.

[Verification JSON](verification.json) contains exact runtime, sizes, score tolerance, observed failure outcomes and timing. The approved serving image was reused unchanged, with all nine accepted pins. Targeted scores for eight damaged records are artifact/recovery evidence, not a full 4,430-row replay or hidden-stream performance.

## Limitations and deferred work

The evaluation is grouped development CV after label-aware exploration and repeated model comparisons, with no untouched independent test, temporal validation or hidden-stream labels. Six accounts contain 583/646 positives. Outside those accounts, LR I00 mean AP is 0.168850 with only 13/20/30 positives per fold; ROC-AUC and low-FPR recall also fall. AP changes with prevalence and subgroup results are exploratory, label-aware and retrospective. Strong overall AP does not establish broad account generalization.

100% recovery/scorable coverage does not guarantee predictive reliability. In the controlled same-fitted LR I00 stress, invalid handshake changes mean AP by −0.111813, truncated sensors by −0.040585 and invalid retry by −0.051481. These artificial single corruptions do not estimate production corruption frequency. Scores are continuous positive-class ranking values, not calibrated real-world fraud probabilities or operational decisions.

Deferred opportunities include actual-stream profiling and safer single-record efficiency work, train-fold-only account-aware learning, more generalizable UA representations, an explicitly specified shortcut study, corruption-aware training and lower-priority modeling optimization. All remain deferred/not authorized; they do not change this baseline. Complete streaming/reliability/packaging and submission-ready documentation first.

## Lifecycle and next interface

The [artifact guide](../../../docs/baseline_artifact.md) gives exact reproduction and public synthetic-check commands. `load_artifact(model_dir)` is a startup-only operation returning `LoadedArtifact`; `score_outcome(outcome)` refuses ineligible input, and `predict_canonical(frame)` reuses fitted state. The caller owns the shared validation/IdentityPolicy and operational accounting. This boundary contains no producer, queue, worker lifecycle or sink.

Load only explicitly trusted joblib releases. Deserialization can execute arbitrary code; checksums establish integrity relative to the manifest, not authenticity or safety of an untrusted pickle. Replacement requires explicit model/config approval, versioned metadata/fingerprint, reproducible refit, compatibility/regression/end-to-end replay and updated evidence. No registry or hot-swapping infrastructure is introduced.

**Next task:** separately authorized Phase 4 implementation using this validated interface. No Phase 4, improvement experiment, alternate refit or recruiter submission was executed in A12.
