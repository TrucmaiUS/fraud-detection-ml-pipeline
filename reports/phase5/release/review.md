# Selected-release integration and Phase 5 verification

**Mandatory Phase 5 technical gates: PASS.** Final fit, versioned artifact,
selected-release replay, reliability verification, actual Make integration and controlled
benchmark are complete. Publication is verified against the exact pushed commit in the
handoff; Phase 6 clean-checkout packaging and final submission review remain separate.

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
The latter checked normal and failed-record output, startup/configuration rejection
and real SIGINT; the comprehensive checks are reported below.

## Executed verification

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

## Observed matched application performance

| Release | Scored/s mean (sample SD), three full runs | Processing mean s | Inference P50 / P95 ms | End-to-end P95 ms |
|---|---:|---:|---:|---:|
| A12 | 12.221 (0.329) | 362.658 | 78.12 / 103.08 | 6014.97 |
| U01 | 31.048 (1.230) | 142.828 | 29.24 / 41.96 | 2483.82 |

U01/A12 mean-throughput ratio is **2.540x**, under the same image, CPU quota1,
single BLAS/OpenMP threads and original full input. Quantiles are means of three exact
per-run quantiles, not pooled estimates; SD is descriptive, not a CI. Peak child RSS
was148.00MiB U01 /148.41MiB A12; container charged-memory peaks were113.55/113.77MiB.
This is the combined representation plus implementation in the actual application,
separate from retained predictive improvements and candidate-only latency experiments.
Earlier A14/A15A percentage reductions are not added.

[Detailed benchmark table, figure, resource boundaries and sensitivity](benchmark.md)
shows queue/backpressure effects. With unthrottled replay the default64 buffer fills,
so end-to-end waiting is much longer than inference. In the short128-row rate20 case,
queue peak1/end-to-end P95 42.53ms and zero producer blocking demonstrate a workload
below service capacity. This short case is a behavior demonstration, not a new full-stream
capacity estimate or a production SLA. Three measured runs include ordinary host variability.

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

Phase 5 technical criteria are complete; anonymous public-byte verification is performed
after pushing the exact repository snapshot. Phase 6 clean-checkout packaging (T15)
and final walkthrough/submission (T17) are NOT RUN and remain separately gated.

## Reliability matrix and actual integration

| Contract / test | Executed evidence | Outcome |
|---|---|---|
| T08 final artifact | Full-training pre/post-load parity; 77 eligible / four ineligible fixtures; eight actual anomalies; exact canonical/transform parity; fit APIs blocked; full state/negative artifact tests | PASS |
| T09 incremental output | Complete regression reran the event-gated real-classifier flush-before-EOF proof; selected-release SIGINT/SIGTERM cases observed a flushed score before signaling, with EOF false | PASS |
| T10 full replay | Three full selected-release runs and three matched A12 runs; independent original input identity/order/multiplicity/status/issues and batch scores checked for every run | PASS |
| T11 startup/artifacts/config | Missing/corrupt/unsupported actual artifacts accept zero records; runtime/schema/layout/hash/class/parameter failures in independent fixtures; invalid CLI configuration | PASS |
| T12 bounded backpressure | Event-gated saturation at capacities 1/2/64; full measured queue peaks64; small q1/q256/rate20 sensitivity; no lost rows | PASS |
| T13 fatal propagation | Producer, validation invariant, inference exception, invalid score, write/flush/close/summary faults; both first-root concurrent orderings via deterministic events; input-close and logging faults | PASS |
| T14 lifecycle | EOF/drain, stale-Empty last-enqueue regression, healthy graceful stop/drain, fatal abort, real SIGINT/SIGTERM, Docker stop with exit130, thread/container cleanup | PASS |
| T16 output/accounting | Five-column schema, finite genuine scores, explicit empty-score failed rows, incremental flush, counters/EOF, no overwrite/append, new-run/restart behavior and independent reconciliation | PASS |
| T15 / T17 | Fresh-checkout packaging / final submission walkthrough | NOT RUN: subsequent phases |

[13 actual-serving fault/signal cases](reliability_serving.json) all passed in the pinned
serving image. Filesystem failures were injected through the real sink/summary interfaces;
there was no destructive disk-exhaustion or power-loss exercise. Fatal tails can be
partial/uncertain and are not represented as successfully finalized rows. Unexpected
implementation/model failures stay fatal rather than becoming recoverable record failures.
The [Make/container evidence](integration_reliability.json) includes actual `make build`,
selected `release-check`, historical `artifact-check`, explicit A12 replay, guards refusing
both frozen training destinations, collision rejection without changing existing CSV bytes,
and Docker SIGTERM healthy drain/exit130 with container cleanup. GNU Make wraps nonzero
application exits as2; the summary retains actual application exit meanings.

The two build contexts have different image IDs. [Direct compatibility evidence](build_compatibility.json)
shows the same Python/dependency versions and **all 16 production source/config files
byte-identical**. Copied file modes differ (native0755 / WSL0777); a reconstructed native
build has the exact original benchmark platform manifest/config. Both benchmark releases
used the same native image throughout. Actual Make integration ran the WSL-built image.
There is no bit-identical image claim and no speedup calculated between unmatched images.

Before publication, a direct Git-blob comparison caught newline normalization of two new
manifest-bound files. Exact `-text` Git attributes now preserve the already verified bytes (including
the training-entrypoint provenance hash);
[all source/config/component bindings match committed Git bytes](publication_bindings.json).
No model bytes, runtime source bytes, classifier settings or learned state changed; no refit
or integrity relaxation occurred. The original A12 loader and all three A12 components,
protected feature/preprocessing core, frozen assignments, original datasets and private
translated notebooks/report remain unchanged.

## Reproduction and evidence boundaries

```sh
make build
make release-check
make run EXPECTED_RECORD_COUNT=4430
make run MODEL_DIR=artifacts EXPECTED_RECORD_COUNT=4430
make artifact-check
make dev-build
make release-test
```

The complete regression suite executed **421 passed / 0 failed / 0 skipped**. The A15A
270 count was scoped; it was not used as a replacement for the complete suite. The
[aggregate verification summary](verification_summary.json) distinguishes unit/regression,
actual-serving, measured runs and subsequent NOT RUN gates. Private raw commands/logs,
score CSVs, original identities, final fit journal/checkpoint and exact frozen evidence
remain outside this repository. The independent replay checker is separate from streaming
orchestration, implemented by the same agent; this is not external independent retraining.

For one measured run with separate writable evidence/report mounts and the pinned image:

```sh
python -m verification.benchmark_release --input /input/stream.csv --model-dir /models \
  --evidence /private/new-benchmark-run --report /reports/new-benchmark.json \
  --case U01 --records 4430 --queue-capacity 64
```

The [protocol](../../../configs/benchmark.release.v1.json) fixes six measured runs,
warm-ups, resources, ordering and sensitivity before execution. The supervisor invokes
the official `python -m fraud_pipeline.streaming` CLI; production modules are baked into
the image, while only verification helpers are source-mounted. The independent reference
runs after measurements. No additional model research, refits or performance optimization
were performed during this verification.

Known limits remain: cooperative cancellation cannot force-stop indefinitely blocked native
calls/external I/O; flush is not fsync, durability or exactly-once delivery; restart starts
again in a new directory; identity memory grows with unique IDs; quantile storage is bounded,
but the whole application is not constant-memory on an infinite stream. No streaming SLA,
production security hardening, independent hidden-label accuracy or calibrated probability
claim is made. No mandatory Phase 5 technical blocker remains.

The smallest next task is independent Phase 5 closure review, then explicit Phase 6
clean-checkout/reproducibility authorization. No recruiter submission has occurred.
