# Phase 4: functioning streaming pipeline

**Implementation and declared smoke checks PASS.** The approved baseline-a12-v1 artifact, feature core, 69-slot schema, A9 preprocessing and 145-input fitted representation are unchanged. No fitting, predictive experiments, optimization or improvement work occurred. Full Phase 5 reliability/benchmark closure and Phase 6 packaging are **NOT RUN**.

## Implementation and reproducible entrypoints

The application uses a main coordinator, one producer, one inference worker and a bounded FIFO. Startup validates configuration, exact input header, output ownership and the trusted artifact before accepting records. The artifact is loaded once. The producer uses production read_csv logical-record semantics incrementally; the worker owns one production IdentityPolicy and calls process_record and LoadedArtifact.score_outcome. No extraction, imputation, encoding or class mapping is duplicated.

Public implementation: [streaming.py](../../src/fraud_pipeline/streaming.py), [stream_metrics.py](../../src/fraud_pipeline/stream_metrics.py), [stream_output.py](../../src/fraud_pipeline/stream_output.py), [independent tests](../../tests/test_streaming.py) and [serving smoke harness](../../verification/streaming_smoke.py). The [runtime guide](../../docs/streaming.md) documents commands, options, output, accounting and limits.

```sh
make build
make run INPUT_FILE=data/stream_sessions.csv EXPECTED_RECORD_COUNT=4430
make stream-test
make stream-smoke STREAM_PRIVATE_DIR=../new-private-smoke STREAM_REPORT_DIR=../new-smoke-report
```

The full-file command is the preliminary reviewer instruction, not a claim it was executed in Phase 4. The authoring actual-data smoke used a private ordered excerpt containing the first 64 ordinary stream records and the eight previously confirmed damaged records. Raw examples, source-index mapping, scores, JSONL logs and run-specific summaries remain private. Synthetic tests/smoke do not require original data or frozen assignments.

## Actual verification results

| Check | Observed result |
|---|---|
| Independent tests | **211 PASS in 25.59s**: 33 streaming +142 feature/preprocessing +36 artifact tests; no predictive classifier fit |
| T09 incremental proof | Real baseline classifier, gated producer; an independently opened scores.csv contains a flushed valid terminal row while producer EOF is false |
| Actual serving image | Linux amd64 / Python3.12.16, unchanged nine dependency pins, one CPU quota, BLAS/OpenMP threads1 |
| CLI normal | PASS — application exit0; 72 original-order rows,64 clean/8 recovered/0 failed; artifact loaded once, fitted state unchanged |
| CLI record_failures | PASS — application exit3; Five genuine scores/four explicit failed rows with empty scores; complete EOF |
| CLI invalid_configuration | PASS — application exit2; Rejected before ingestion |
| CLI missing_artifact | PASS — application exit1; Fatal startup rejection before ingestion |
| CLI SIGINT_before_EOF | PASS — application exit130; Actual process signal; EOF false, 1 accepted/1 finalized, healthy drain |
| Make run | PASS with spaces in host input/output paths; explicit new destination; five genuine scores/four recoveries |
| Shared-path reference parity | PASS — maximum absolute batch-reference versus incremental-output difference 3.89e-16, rtol=atol=1e-12 |
| No training during serving | fit methods blocked in CLI subprocesses; no experiment/analysis imports or imblearn/pytest/matplotlib dependency; fitted-state hash unchanged |
| Counters/EOF | All normal counters72, scored=clean+recovered, finalized=scored+failed, received_not_accepted=0, unfinalized=0; EOF and expected reference independently verified |

The first 25 streaming tests passed; later startup/invalid-score/state checks increased the release suite to211. The suite was repeated after fitted-state and explicit shutdown-event changes; final211PASS. No unexpected test or smoke failure remained. Expected invalid-config/artifact/failure/interruption outcomes are PASS test cases, not silent successes. No accepted EDA/notebook/predictive/refit work was rerun.

## Lifecycle, ownership and accounting

Default queue64 is a modest bounded burst buffer, not an empirically optimized value. Queue operations/coordinator joins poll at50ms. Standard Queue insertion/dequeue hooks record timestamps and pending/accepted transitions under its mutex; no qsize snapshot is used for correctness. Producer completion, graceful stop and fatal abort have separate events. There is no sentinel insertion or queue.join deadlock path. Pacing is monotonic and restarts its interval after a successful enqueue, preventing catch-up after blocking.

Normal EOF drains accepted work and closes output. A graceful interruption stops new ingestion and drains healthy accepted records; a row already read but not accepted remains explicitly counted. Fatal model/input/output/logging/cleanup failures abort unsafe work, preserve the first root phase/type and retain partial/unfinalized accounting. System failures are never converted into failed data records. Counter equality alone cannot establish completion.

Each terminal record is written/flushed immediately with exactly record_index,session_id,risk_score,status,issue_codes. IDs remain original where trustworthy, issue codes are JSON arrays, expected missing alone remains clean, and ineligible records never enter scoring. There is no threshold, fabricated score, clipping, append or implicit overwrite. Unique/default or explicit-new directories protect input/model locations, including direct mount aliases; restarts replay into new output.

Logs are JSON Lines on stderr: startup/progress/recovery/failure/shutdown/completion. Summary generation occurs after drain/close, with best-effort owned-directory handling; the completion event explicitly marks summary writing as pending. A summary filesystem failure returns fatal and emits diagnostics when possible rather than claiming completion. The CSV tail can be uncertain after sink failure; flush does not imply fsync, durability or exactly-once.

Application/Docker exits retain0/1/2/3/130. Actual Make observation: application exit3 is surfaced by GNU Make as recipe failure exit2. The runtime contract and README document that wrapper behavior; exact runtime codes remain in summary.json or direct CLI/Docker.

## Operational measurements and limitations

The final72-row integration smoke observed 6.294s processing time and 11.439 genuinely scored rows/s. Queue capacity2 had peak2, final pending0 and approximately 5.932s producer blocking. These are one finite instrumented integration run on a shared development host, with no warmup/repetition benchmark protocol or SLA claim.

Inference timing observes the actual extractor body plus fitted typed-frame/preprocessing/classifier score path. A temporary worker-local Python profile callback avoids changing protected core code; its dispatch overhead is included. Worker latency spans dequeue→flush; queue waiting insertion→dequeue; end-to-end parsed/received→flush includes enqueue blocking. Processing time starts just before replay/thread start and ends after drain/output close, excluding model startup/summary. Throughput uses genuinely flushed scored rows. Input I/O and pacing are separate; queue-full timing slightly overcounts call/mutex overhead on a full snapshot becoming free.

Six bounded uniform reservoirs (capacity1024, metrics-only seed42) keep exact totals/count/extrema and linear sample quantiles. Quantiles are exact until capacity then approximate without a fixed rank-error bound. Identity tracking remains O(unique session IDs), queue memory depends on capacity and raw record sizes, and bounded FIFO does not imply constant total memory. Shutdown remains cooperative for native/external I/O hangs.

[Smoke JSON](smoke.json), [test/preservation metadata](verification.json), and [Make entrypoint proof](make_entrypoint.json) contain safe aggregates only. Model SHA-256 remains `dc26787a1e1a660bf92ebbfddfafdc4f1bd3d3fd33c43b6697009f0a43c1faa1`; all three artifact components, feature/schema/preprocessing bindings, frozen assignments, accepted evaluation evidence and private VI files are preserved. Docker build context allows only serving source/contracts/requirements; model/data remain runtime mounts.

## Phase 5 readiness — not executed

| Remaining scope | Phase 4 evidence to retain | Remaining Phase 5 work |
|---|---|---|
| Full supplied replay |72-row excerpt, original order and all eight known damage patterns | Full4430 genuine-score reconciliation, IDs/multiplicity/source mapping and independent EOF/reference counts |
| T10 recovery | Independent malformed/ineligible fixtures; eight actual recovered records | Full-file recovery accounting and broader edge cases, no duplicate targeted execution unless needed |
| T11 startup | Missing/incompatible artifact/header/config basic tests; accepted final-artifact failure suite | Full runtime/container rejection/ownership cases |
| T12 saturation | Tiny bounded FIFO/backpressure/no-loss and pacing tests | Broader slow-consumer/full-queue/capacity scenarios and controlled measurements |
| T13/T14/T16 faults/shutdown | First-root preservation, model/sink/producer/summary failures and SIGINT/drain basics | Comprehensive concurrent failure/interrupt/cleanup matrix, actual Docker signal forwarding and exit behavior |
| Benchmark / Phase6 | Instrumented timing boundaries and preserved private traces | Controlled throughput/latency protocol, environment/workload/warmup/repetitions, then clean-checkout packaging |

No Phase5 comprehensive run, Phase6, model refit, predictive optimization, IMP-01–06 execution or recruiter submission occurred. Stop after the Phase4 handoff for independent review and next authorization.
