# Selected-release integration and Phase 5 verification

**Status: IN PROGRESS.** U01 release integration is complete; the controlled
six-run benchmark and comprehensive serving checks are being executed. This is
not a Phase 6 clean-checkout or submission-ready claim.

The approved release is `ua-major-i00-v1`: Logistic Regression M02, I00 original
distribution, U01 `major_numeric`, artifact format 2.0.0 and the verified
`FastCandidateInference` path. The original `baseline-a12-v1` artifact and protected
feature/preprocessing core remain unchanged. All further model-selection research
is closed. The [A15A review](../a15a/review.md) records the rejected weighting
treatment and the evidence supporting U01.

## Final training and artifact

One fresh preprocessor and exactly one fresh classifier were fitted on all 15,368
eligible labeled training sessions (14,722 negative / 646 positive). Before fitting,
source checksum, exact frozen row identities, label composition, eligibility,
partition/configuration bindings and effective A10 parameters were checked. No
stream data, weighting, resampling, calibration or hyperparameter changes were used.
The fit converged in 23 iterations with zero warnings; classifier fit-only wall time
was 0.085492 s and the complete refit/verification entrypoint took 6.505820 s.
Training scores were used only for invariant and serialization checks, not reported
as independent performance. Pre/post-load full-training predictions differed by 0.

The 69 validated typed source slots project to 67 predictive slots and 141 transformed
columns: 63 non-UA values, 63 non-UA masks, 13 structured one-hot columns, scaled UA
major and its missing mask, in that exact order. The [artifact lifecycle](../../../docs/release_artifact.md)
describes the strict inference-only version dispatcher, fitted state and trusted-joblib
boundary. All three original A12 artifact components are preserved byte-for-byte.

| Final component | Bytes | SHA-256 |
|---|---:|---|
| model.joblib | 10,513 | f78c88ab8a9dc68c92194b4543964458968668b33a8cd77e5b764706eb8476dd |
| manifest.json | 115,744 | 56134ec2eb0a549870fecda2d413d08a72ba8d5a5426ae4eb229c56a23558643 |
| feature_schema.json | 55,890 | 78786aba278e478a67192cd20d30e4702dbd23c1b03c74be21ff7712d3570f64 |

[Effective configuration](effective_config.json), [refit evidence](refit.json),
[pinned-serving artifact verification](artifact_verification.json), and
[packaged integration smoke](integration_smoke.json) contain the aggregate evidence.
The latter checked all exit meanings except comprehensive fault scenarios, which are
reported separately when executed.

## Verification observed so far

- Full applicable synthetic suite: **421 passed, 0 failed/skipped**, through actual
  `make release-test` in the pinned experiment image. This includes the previous
  streaming/continuation/lifecycle suites, 37 new artifact tests and 10 new reliability
  tests. A first run had 400 passes and 11 failures caused by old tests patching the
  previous loader name; updating their injection seam to the dispatcher resolved them.
  Model parameters and production semantics were not changed to address those failures.
- Actual final-format serving: 77 eligible examples genuinely scored, four ineligible
  fixtures rejected before classifier entry, all eight actual stream anomalies included.
  Canonical values/dtypes and fast/authoritative transformed arrays matched exactly;
  maximum batch/single score difference was 6.66e-16 (rtol=atol=1e-12). All fit APIs
  were blocked, fitted state unchanged, experiment dependencies absent.
- Packaged CLI and actual default `make run`: five synthetic rows, one clean and four
  recovered, no failed records, load once, EOF and terminal accounting correct.
- First full selected-release replay: 4,430 genuine scores, 4,422 clean, eight recovered,
  no failed/unfinalized/pending records, EOF true, exit 0, load once and fitted state
  unchanged. Independent original-row/order/identity/multiplicity/status/issue-code
  reconciliation and offline batch scores passed; maximum difference 1.11e-15.
  See [run evidence](benchmark-U01-1.json).

## Controlled measurement protocol

[Versioned protocol](../../../configs/benchmark.release.v1.json): same pinned serving
image, CPU quota 1, BLAS/OpenMP threads 1, original full 4,430-row input, default FIFO
capacity 64, unthrottled replay, and a 128-row warm-up per release. Six measured runs
alternate release blocks in predeclared order. Capacity 8,192 retains every observation
for exact full-run linear p50/p95 quantiles; default capacity 1,024 would use a bounded
uniform reservoir. Each measured output is independently reconciled outside the timing
boundary. Peak child RSS and fresh-container cgroup peak/CPU are captured before that
reference check. The cgroup peak includes the small supervisor plus the CLI child.

Processing duration excludes imports/model startup and summary serialization. Inference
includes actual extraction plus fitted preprocessing/classifier scoring; worker includes
validation/identity through row flush. Queue time begins at successful insertion;
end-to-end begins after the logical record is parsed and includes producer enqueue
blocking. The worker-local extractor profiler remains enabled for both releases, so this
is an instrumented application comparison. Per-record flush is not fsync or a durability
guarantee. Timing is host-specific, not a production SLA or infinite-stream capacity claim.

## Limitations and next gate

Retained grouped development CV favors U01 overall (AP 0.913267 vs A12 0.894352;
ROC-AUC 0.986007 vs 0.983979; low-FPR recall 0.873567 vs 0.838307). UA major remains
a version signal and may retain account dependence. The outside-six group has only
63 positives across three folds and was chosen retrospectively with label knowledge.
Repeated S03 development/selection introduces optimism; there is no untouched labeled
test, temporal test or hidden-stream accuracy evidence. Scores are not calibrated
probabilities or deployment thresholds. Recovery coverage does not establish predictive
reliability. Modeling research is closed rather than silently expanded to address these
limitations.

Reliability/benchmark closure and publication verification remain pending in this
checkpoint. Phase 5 remains IN PROGRESS until all mandatory evidence is complete.
Phase 6 clean-checkout packaging and final recruiter submission remain separately gated.
