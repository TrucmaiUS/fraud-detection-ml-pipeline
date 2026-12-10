> Current runtime contract. The default is `artifacts/releases/ua-major-i00-v1`;
> `--model-dir artifacts` selects the preserved full-UA reference explicitly.
> See the [release contract](release_artifact.md) for parser compatibility metadata.

# Streaming application and failure contract

The last-enqueue race is covered by regression tests. Both releases have full-stream
reconciliation; clean-checkout execution and the later optional integration have separate
[packaging](../reports/phase6/review.md) and [integration](../reports/final_integration/review.md)
evidence. Reports under numbered phase directories describe their original checkpoints.

The application uses one main coordinator, one CSV producer, one inference worker and
a bounded standard-library FIFO queue. It loads the selected approved release once before
ingestion. No training, calibration, threshold, feature redesign or model-specific
business logic occurs in the streaming layer.

```text
main: configuration/header/artifact/output ownership -> start -> coordinate -> summary
                  producer -> bounded FIFO -> worker -> scores.csv (flush each row)
                                             |
                             IdentityPolicy + process_record + score_outcome
stderr: structured JSON Lines         separate completion / stop / abort events
```

## Run

Use the supported Linux amd64/Python 3.12.16 Docker environment, Git, a POSIX shell,
GNU Make and GNU coreutils (`realpath`; available in the authoring WSL environment).
Start the Docker Linux engine before these commands. The original supplied data is
not redistributed; reviewer access remains an accepted external prerequisite.

From a fresh repository checkout, provision the supplied **unlabeled** stream manually:

```sh
mkdir -p data
cp "/path/to/supplied/stream_sessions.csv" data/stream_sessions.csv
make build
make run EXPECTED_RECORD_COUNT=4430
```

These are current inference commands. The first implementation smoke used a 72-row excerpt;
the later full replay and fresh-checkout checks are linked above. That early smoke alone
was never evidence for complete supplied-file coverage.

The image contains serving code, the two authoritative schema/preprocessing configs
and the unchanged nine dependency pins. Model and input are read-only runtime mounts;
outputs have a separate writable mount. It needs no training CSV, frozen assignments,
experiment packages or retraining. The JSON `startup` event reports the run path
(`/outputs/<run-id>` in the container, corresponding to `OUTPUT_ROOT/<run-id>` on host).
The directory contains `scores.csv` and `summary.json`. JSON Lines application logs go
to stderr; redirects and raw outputs should remain private.

Examples:

```sh
make run INPUT_FILE="/path/with spaces/stream.csv" OUTPUT_ROOT=outputs \
  QUEUE_CAPACITY=8 REPLAY_RATE=10 RUN_DIR=controlled-run EXPECTED_RECORD_COUNT=4430
```

`RUN_DIR` for Make is a new relative path under `OUTPUT_ROOT`. It must not exist.
The direct CLI also supports an arbitrary new `--run-dir` destination:

```sh
PYTHONPATH=src python -m fraud_pipeline.streaming --input data/stream_sessions.csv \
  --model-dir artifacts --output-root outputs --queue-capacity 64
```

Use the direct Python command only inside the exact pinned supported runtime.
The Docker default command is the same CLI; direct Docker mounts should supply input,
model and writable output paths as demonstrated by the Make recipe.

| Option | Default / behavior |
|---|---|
| `--input` / Make `INPUT_FILE` | `data/stream_sessions.csv`; incremental original logical order |
| `--model-dir` / `MODEL_DIR` | `artifacts/releases/ua-major-i00-v1`; `artifacts` selects A12 explicitly |
| `--output-root` / `OUTPUT_ROOT` | `outputs`; unique UTC/UUID child directory |
| `--run-dir` / `RUN_DIR` | unset; explicit destination must be new, no append/overwrite |
| `--queue-capacity` / `QUEUE_CAPACITY` | 64, positive integer; modest bounded burst buffer, not benchmark-tuned |
| `--replay-rate` / `REPLAY_RATE` | unset = unthrottled; otherwise positive finite sessions/s |
| `--expected-record-count` / `EXPECTED_RECORD_COUNT` | unset; optional nonnegative reference, reconciled independently of EOF |
| `--metric-sample-capacity` / `METRIC_SAMPLE_CAPACITY` | 1024 per latency series, positive integer |

Pacing uses a monotonic clock before reading each row. The next interval starts after
the preceding successful enqueue; input or queue blocking creates no catch-up debt.
`event_ts` is a predictive source, never the scheduling clock. A full queue cooperatively
blocks the producer; records are not dropped to increase throughput.

## Outputs, completion and failures

CSV columns are exactly `record_index,session_id,risk_score,status,issue_codes`.
Indices are 1-based logical records; original trustworthy identity is preserved.
`issue_codes` is a deterministic JSON array inside CSV quoting. A successful terminal
row is written and flushed immediately. `clean` and `recovered` require genuine finite
positive-class scores in [0,1]; expected missing values alone remain clean. An explicit
unrecoverable record is `failed`, with an empty score and appropriate issue codes.
These are processing states, not fraud classifications. No default threshold is applied.

The worker owns one production IdentityPolicy for the replay. It uses the existing
process_record and LoadedArtifact.score_outcome; ineligible outcomes never enter scoring.
Header/schema and lost CSV boundary failures are system failures, while known-boundary
wrong-width records can become explicit failed rows. Model errors, invalid scores,
learned-state mutation, logging/sink/cleanup failures are fatal, not record rejection.

Normal EOF drains accepted work. SIGINT/SIGTERM request graceful stop: no new ingestion,
drain accepted records when healthy, account for rows read but not accepted. A separate
fatal-abort event stops unsafe work. Timed queue operations and 50ms coordinator polls
allow cooperative peer termination. Producer completion is separate from EOF and is
signaled only after no further enqueue; no full-queue sentinel or queue.join is used.
The first root exception is retained; summaries expose phase/type, avoiding raw exception
messages or telemetry. Secondary cleanup errors do not replace the first root.

| Application / Docker exit | Meaning |
|---:|---|
| 0 | Complete EOF/reconciliation, all records genuinely scored |
| 1 | Fatal system failure |
| 2 | Invalid configuration or CLI usage |
| 3 | Complete replay with explicit failed records |
| 130 | User interruption before full completion |

GNU Make itself returns **2 for any failed recipe**, even when the application/Docker
returns 3 or 130. This wrapper behavior was observed, not changed silently. Inspect
`summary.json` for the application exit code, or use the direct CLI/Docker command when
automation needs the exact runtime code. Recovery-only runs return 0.

Startup rejection before directory ownership emits diagnostics without creating a run.
An owned run gets a best-effort summary. Summary writes use a temporary file followed by
replacement inside that owned directory; a filesystem failure can leave no summary or a
temporary file, emits `summary_write_failed` when stderr is usable, and returns fatal.
The `completion` log explicitly says summary writing is pending; it does not guarantee
the later filesystem write. No output retry/truncation is used to fabricate completion.

Flush is not fsync, durable storage or exactly-once delivery. A fatal sink failure may
leave a partial/uncertain output tail; counters advance only after successful row flush.
Restart replays from the beginning into a new directory. Cancellation cannot force-stop
native calls or indefinitely blocked external I/O. No checkpoint/resume or cross-run
deduplication is implemented.

## Accounting and measurements

`scores_computed` counts valid model results; `scored` counts successful scored-row
flushes. They differ on sink failure. `scored=clean+recovered`,
`finalized=scored+failed`, `received_not_accepted=received-accepted`, and
`unfinalized=accepted-finalized`. Completion separately requires actual EOF, no fatal
state, no pending accepted/unaccepted work, and the reference count if supplied.
An unavailable expected count is reported as null, not falsely verified.

| Observation | Boundary |
|---|---|
| Model startup | Actual load_artifact call, including its validation; once before replay |
| Processing time / throughput | Immediately before replay/thread start through drain/output close; includes pacing/backpressure, excludes startup/summary; scored/time |
| Inference latency | Actual shared extractor body plus fitted score_outcome (typed frame/preprocessing/model/score checks) |
| Worker latency | Dequeue through row flush, scored/failed samples separate |
| Queue waiting | Successful insertion through dequeue; excludes producer waiting to enqueue |
| End-to-end | Parsed/received row through flush; includes enqueue blocking, excludes pre-read pacing |
| Producer blocked | Put-call time when a full queue is observed; separate pacing/input I/O totals |
| Queue occupancy | Pending enqueued/not-dequeued records, excluding in-flight worker; exact peak |

Insertion/dequeue timestamps and counters are recorded under the standard Queue mutex.
`full()` snapshots affect observations only, never correctness. Blocked time slightly
overestimates by call/mutex overhead if a full snapshot becomes free before put.
Worker-local Python profiling observes the existing extractor without changing core
code or duplicating extraction; callback dispatch overhead is included in its measurement.
These instrumented smoke timings are not an uninstrumented controlled benchmark.

Each of six latency series stores exact totals/count/min/max and a bounded uniform
reservoir (Algorithm R, metrics-only seed42). Linear p50/p95 are exact up to capacity,
then approximate with no fixed rank-error bound. Metrics memory is O(6×sample capacity).
Identity memory remains O(unique session IDs); queue memory depends on capacity and raw
record sizes. The entire process is not constant-memory merely because its FIFO is bounded.

## Verification and historical evidence

```sh
make dev-build   # If the accepted experiment/test image is not already available.
make stream-test
make build
make stream-smoke STREAM_PRIVATE_DIR=../new-private-smoke STREAM_REPORT_DIR=../new-smoke-report
```

Tests need no supplied data/private assignments and fit no classifier. Synthetic CLI
smoke uses the actual artifact/serving runtime and refuses to reuse its evidence directory.
Raw CSVs/logs/summaries stay private; only the resulting safe aggregate report is public.
The gated real-model test proves a terminal row can be read from disk before producer EOF.
See [Phase 4 evidence](../reports/phase4/review.md) for actual commands/outcomes.

Full 4,430-session reconciliation, fault/signal checks and controlled benchmarks were
completed in the [selected-release verification](../reports/phase5/release/review.md),
followed by the clean-checkout and integration checks linked above. Their reports retain
the original workloads and limits. The subsequent parser correction rebinds compatibility
metadata while preserving both model binaries; see the [rebinding ledger](../artifacts/compatibility_rebinding.a20.json).
It does not make the historical implementation appear to have contained that later fix.
