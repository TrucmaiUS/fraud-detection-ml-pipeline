# Fraud Detection ML Streaming Pipeline

Sessions arrive with imperfect telemetry and need an inspectable risk score as they are
processed. This prototype replays the supplied CSV continuously, recovers usable fields,
and scores each eligible session with a pretrained Logistic Regression. **Running it needs
the unlabeled stream, not training data or retraining.**

One producer feeds a bounded FIFO and one inference worker writes and flushes each terminal
CSV row. This keeps backpressure and failure handling explicit without an external broker.
Training and serving share the sensor, UTC, permission and client-version interpretation;
account-disjoint development folds test transfer beyond the training accounts.

| Main evidence | Result | What it establishes |
|---|---|---|
| Supplied stream replay | 4,430 scores: 4,422 clean, 8 recovered, 0 failed | Coverage and recovery; labels are unavailable |
| Grouped development CV | AP 0.913267; ROC-AUC 0.986007 | Development ranking, after repeated design choices |
| Matched application benchmark | 31.048 scored/s versus 12.221 for the reference | 2.540× on the recorded single-host workload |

**Main uncertainty:** six accounts contain 583 of the 646 positives. Grouped validation
prevents shared accounts, but sparse outside-six support and repeated development leave
unfamiliar-account performance uncertain. Scores are rankings, not calibrated fraud probabilities.

## Choose a review path

| Goal | Shortest path |
|---|---|
| Understand the solution | This overview, [architecture](#architecture-and-inference-lifecycle), then [limitations](#reliability-performance-engineering-and-limitations) |
| Observe it working | [Quick Start](#how-to-run--quick-start); `make demo` needs no private data. Inspect `scores.csv` and `summary.json` after a supplied-file run |
| Examine the engineering decisions | [Streaming walkthrough](notebooks/04_streaming_pipeline.ipynb), especially the pre-EOF output proof; [reliability/performance](notebooks/05_reliability_and_performance.ipynb) for reconciliation and queueing |
| Examine the ML decisions | [Feature walkthrough](notebooks/02_feature_engineering_and_preprocessing.ipynb), focused examples first; [model comparison](notebooks/03_model_training_and_evaluation.ipynb) for selection and uncertainty |
| Follow detailed evidence | [Data audit](notebooks/01_data_audit_and_eda.ipynb), [assignment mapping](docs/requirements.md), and the linked reports below. [Notebook 06](notebooks/06_intelligent_monitoring_and_extensions.ipynb) is supplementary experimental work |

## How to run — Quick Start

Prerequisites: Git, GNU Make, a POSIX shell, internet for the first build, and Docker with
a running Linux-container engine. Supported: **Linux x86-64 / Python 3.12.16**, a digest-pinned
Python base and exact dependencies. Windows development uses WSL with Docker Desktop integration;
ARM/macOS deployment is not verified. Docker installation/startup is manual: follow the official
[Engine installation](https://docs.docker.com/engine/install/) or
[Windows WSL integration](https://docs.docker.com/desktop/features/wsl/) instructions.

```sh
git --version
make --version
docker version
docker info
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
make help
make build
make release-check
# Optional: run without any supplied private dataset:
make demo
mkdir -p data
cp "/path/to/supplied/stream_sessions.csv" data/stream_sessions.csv
make run EXPECTED_RECORD_COUNT=4430
```

The private stream is not redistributed; reviewer access to the supplied file is an explicit
assumption. `make release-check` needs no private data. For a build bypassing old application
and dependency layers, use `make build BUILD_FLAGS="--no-cache --pull"`.

The stderr startup event identifies a **new** run directory under `outputs/`. Inspect its
`scores.csv` and `summary.json`. The supplied stream produced **4,430 genuine scores:
4,422 clean, eight recovered, zero failed**, EOF true, exit0. The exact CSV schema is:

```text
record_index,session_id,risk_score,status,issue_codes
```

Rows are written and flushed incrementally; issue codes are JSON arrays. Failed records have
an empty score. Scores are continuous positive-class ranking scores, not calibrated probabilities
or fraud decisions. Individual output files contain private identities and must stay local.

External paths containing spaces and separate writable output roots are supported:

```sh
make run INPUT_FILE="/path with spaces/stream_sessions.csv" \
  OUTPUT_ROOT="../private output" EXPECTED_RECORD_COUNT=4430
# Optional pacing and a new explicit destination:
make run REPLAY_RATE=20 QUEUE_CAPACITY=64 RUN_DIR=new-run EXPECTED_RECORD_COUNT=4430
```

Default replay is unthrottled. Input/model mounts are read-only; output is separate. Existing
run destinations are rejected: no implicit overwrite or append. Restart replays from the
beginning into a new directory. [Clean-checkout execution evidence](reports/phase6/review.md).

## Performance and verification evidence

The offline batch checker reconciles identity, order, status and genuine scores with the
incremental output. The largest retained score difference is **1.11e-15** against rtol=atol=1e-12.
That checks delivery of the fitted function; it does not measure stream fraud accuracy.

Benchmark: original 4,430 rows, three measured runs/release, 128-row warm-up each, same pinned
image, CPU quota 1, single BLAS/OpenMP threads, AMD Ryzen7 8845H, queue 64/unthrottled. Mean per-run
inference P95 was **41.96ms**; end-to-end P95 was **2.484s** because it includes enqueue blocking
and queueing. Processing throughput excludes startup/summary; resource CPU includes them.
Quantiles use all observations; run SD is descriptive, not a CI. See the
[benchmark](reports/phase5/release/benchmark.md) for CPU/memory, distributions and sensitivity.
These are host-specific instrumented results, not a production SLA.

The [integration checkpoint](reports/final_integration/review.md) records 520 regression
tests and default/optional full-stream correctness replays. The later
[parser correction](reports/quality/parser_recovery.json) adds input-error recovery and
rechecks both retained releases without retraining. [Current checks](reports/quality/review.md). Historical benchmark measurements
were preserved, not repeated or relabeled as new performance results.
The earlier core release also passed 13 actual-serving fault/signal cases.
[Verification matrix](reports/phase5/release/review.md) · [Assignment traceability](docs/requirements.md).

![Retained controlled throughput and queueing latency](reports/presentation/figures/serving_tradeoffs.png)

The reference and selected releases differ in both representation and implementation;
the 2.540× result measures their complete applications, not one isolated optimization.

## Architecture and inference lifecycle

```mermaid
flowchart TD
  CSV[Read-only logical CSV records] --> P[One producer thread]
  P -->|blocking backpressure| Q[Bounded FIFO]
  Q --> W[One inference worker]
  A[Trusted artifact validated once at startup] --> W
  W --> V[Shared validation, identity and extraction]
  V --> E{Eligible before imputation?}
  E -->|yes| M[Fitted preprocessing and classifier]
  E -->|no| F[Failed record, no classifier call]
  M --> O[CSV write and flush]
  F --> O
  C[Main coordinator: lifecycle, first root error, summary] -.-> P
  C -.-> W
```

```mermaid
flowchart TD
  Start[Validate config, header, output ownership and artifact] --> Ready{Valid?}
  Ready -->|no| Reject[Fail before accepting records]
  Ready -->|yes| Replay[Incremental replay]
  Replay --> EOF[EOF: no future enqueues]
  EOF --> Drain[Drain accepted FIFO, flush, join, reconcile]
  Drain --> Done[Exit0 all scored, or exit3 with failed records]
  Replay --> Stop[Interrupt: stop ingestion, drain healthy accepted work]
  Stop --> Interrupted[Exit130 when incomplete]
  Replay --> Fatal[Unexpected input/model/sink/system error]
  Fatal --> Abort[Preserve first root error, abort, partial accounting, exit1]
```

A bounded in-process queue makes backpressure explicit with little infrastructure. It absorbs
bursts but adds shutdown complexity, is not durable and does not increase classifier capacity.
A slow worker blocks ingestion rather than dropping rows. Pacing uses a monotonic clock,
preserves logical order and does not schedule from `event_ts` or create catch-up bursts.
The worker rechecks the queue **after** producer completion: an earlier empty timeout could
precede the final enqueue. Separate done/stop/abort signals avoid full-queue sentinel deadlock.
[Streaming contract](docs/streaming.md) records precise accounting and metric boundaries.

## Data understanding and feature engineering

The supplied synthetic training data has 15,368 sessions/140 accounts/646 positives (~4.2%); stream accounts are
disjoint. Six training accounts contain 583 positives, so account dependence matters beyond
ordinary class imbalance. IDs, labels and operational/parser metadata are excluded from predictors.

![Observed class imbalance and positive-account concentration](reports/presentation/figures/data_concentration.png)

| Source | Representation and rationale |
|---|---|
| Structured |15 numeric values/three normalized categories; keep uncertain `noise_a/b/c` semantics explicit |
| Sensor JSON | Per-sensor presence, mean, variance and sample count plus count; preserve absent/empty/missing/malformed distinctions without mixing statistics across different units |
| Timestamp | UTC hour/weekday sin/cos cycles; keep structured `hour_of_day` independent because its meaning is unspecified |
| Permissions | Deduplicated/order-invariant multi-hot tokens plus distinct valid-token count; distinguish unknown and malformed |
| Client identifier | Normalize three formats, validate OS/channel consistency and predict from major version; all canonical UA components remain validated |

The source contract is **69 typed slots**; the selected projection retains 67 predictive slots.
Its **141 fitted inputs** are ordered 63 non-UA values, 63 fixed unscaled missing masks, 13
structured one-hot columns, scaled UA major and its mask. Medians/scaling/vocabulary learn
from training only; unseen categories never refit. Eligibility uses identity and substantive
observed information **before imputation**. Recovery preserves siblings and does not reconstruct
truncated telemetry. [Feature contract](docs/feature_contract.md) and
[executed feature dictionary](notebooks/02_feature_engineering_and_preprocessing.ipynb).

## Evaluation and model choice

Three frozen StratifiedGroupKFold folds (shuffle/seed42) keep accounts disjoint. Each fold fits
preprocessing only on original training rows; validation retains its natural distribution and
exact rows. AP is primary for rare positives; it uses `sklearn.metrics.average_precision_score`,
not trapezoidal integration of the precision–recall curve. ROC-AUC is secondary. Empirical Recall@FPR≤1%
uses integer false-positive feasibility and tie rules. It is label-aware diagnostic evidence,
not a deployment threshold. Fold means are unweighted; sample SD is not a confidence interval.

Dummy, Logistic Regression, Random Forest, HistGradientBoosting and MLP used fixed configurations.
Controlled imbalance treatments, source ablations, UA representations, account-aware weights
and same-fitted-model raw corruption tests followed. **Unweighted major-only UA Logistic
Regression** improved ranking, difficult-fold behavior and evaluated corruption results without
increasing model complexity. Positive-account weighting reduced objective concentration but
regressed ranking/robustness and was rejected. Selection considered coverage, cost, stability
and maintainability, not the largest AP alone. The artifact is one fresh full-training fit;
no stream learning, resampling, calibration or threshold selection. Training scores only verify
invariants. [Model walkthrough](notebooks/03_model_training_and_evaluation.ipynb) ·
[Retained research](docs/development.md).

## Reliability, performance engineering and limitations

Expected missing values alone stay clean. Unexpected but recoverable damage can produce a
genuine recovered score; unrecoverable identity/substantive-information failures emit an empty
score. Unexpected model/system errors stay fatal. All eight supplied anomalies (two each:
missing timestamp, truncated JSON, malformed handshake and retry) genuinely scored.

Profiling found typed-frame construction and fitted preprocessing dominated classifier cost.
Localized changes removed redundant validation and allocated numeric columns as one block.
The authoritative transform still validates every slot and joint sensor/permission constraints.
Canonical/transform/prediction/rejection parity and fitted-state immutability passed.
Candidate-only microbenchmarks and application measurements have different boundaries;
their reduction percentages are not added.

Application exits: 0 complete/all-scored, 1 fatal, 2 invalid config, 3 complete with failed records,
130 interrupted/incomplete. GNU Make wraps nonzero recipe exits as2; inspect the summary or
direct CLI for the actual application code. Filesystem faults, queue saturation, concurrent
failures, first-root preservation, real SIGINT/SIGTERM and container cleanup were checked.

**Least confidence:** transfer beyond dominant positive accounts. The selected model's
outside-six mean AP is 0.187654, with substantial fold variation and only 63 positives:

| Fold | Evaluated rows | Positives | Prevalence | Model AP | Constant-score AP |
|---|---:|---:|---:|---:|---:|
| 1 | 4,912 | 13 | 0.2647% | 0.370025 | 0.002647 |
| 2 | 4,851 | 20 | 0.4123% | 0.048065 | 0.004123 |
| 3 | 4,951 | 30 | 0.6059% | 0.144871 | 0.006059 |

A constant score has AP equal to positive prevalence in that evaluated subset. AP depends
on prevalence, so the overall-to-subgroup difference is not a pure estimate of generalization
loss. Performance above that reference does not establish reliable transfer: support is
small, fold variation is large, and the subgroup was identified retrospectively using labels. Repeated
S03 development adds selection bias. There is no untouched labeled test, temporal test or
measured hidden-stream accuracy. Truly new-account performance may be materially lower;
UA major may still contain account-specific associations. Recovery does not guarantee ranking.

Operational limits: cooperative cancellation of native calls/external I/O; flush without
fsync/durability/exactly-once guarantees; no checkpoint/resume; identity memory grows with unique
IDs. A bounded queue does not make the whole infinite-stream app constant-memory. At 100× volume,
measure demand first, then consider verified batching/parallel workers, a durable broker,
checkpoints and an idempotent sink with new ordering/parity tests. Production also needs trusted
authenticated artifact delivery, access controls, monitoring/alerts, drift/label feedback and
recovery procedures. These are future requirements, not implemented claims.

## Artifacts, walkthroughs and repository map

`artifacts/releases/ua-major-i00-v1/` includes model.joblib, manifest.json and feature_schema.json.
Strict startup checks runtime/source/config/component hashes, fitted state/layout and
positive-class mapping. A [compatibility ledger](artifacts/compatibility_rebinding.a20.json)
records the later parser fix: both model binaries and schemas retain their original bytes,
while each manifest now binds the corrected parser. **Trusted joblib only:** integrity relative to a manifest is not
publisher authenticity or safe untrusted deserialization. [Lifecycle](docs/release_artifact.md).
The preserved full-version reference is explicit, never an automatic fallback:

```sh
make run MODEL_DIR=artifacts EXPECTED_RECORD_COUNT=4430
make artifact-check
```

| Read / directory | Purpose |
|---|---|
| [01 Data research](notebooks/01_data_audit_and_eda.ipynb) | Raw audit and descriptive understanding |
| [02 Features](notebooks/02_feature_engineering_and_preprocessing.ipynb) | Dictionary and executed preprocessing |
| [03 Training/evaluation](notebooks/03_model_training_and_evaluation.ipynb) | Retained comparisons, selection and limitations |
| [04 Streaming](notebooks/04_streaming_pipeline.ipynb) | Synthetic producer/worker, lifecycle and accounting |
| [05 Reliability/performance](notebooks/05_reliability_and_performance.ipynb) | Reconciliation, faults, profiling and matched measurements |
| [06 Intelligent monitoring](notebooks/06_intelligent_monitoring_and_extensions.ipynb) | Novelty, drift, exact explanations, failed hypotheses and integration boundaries |
| `src/fraud_pipeline/` | Shared extraction/inference, strict loaders and streaming |
| `verification/`, `tests/` | Independent reference checks and synthetic regression |
| `configs/`, `artifacts/` | Versioned contracts and pretrained releases |
| `experiments/`, `analysis/` | Historical developer research and notebook generation |
| `reports/` | Safe aggregate evidence; individual private predictions are excluded |

Optional walkthrough/test reproduction needs the pinned experiment environment, no private
CSV/frozen assignments and no new classifier fits:

```sh
make dev-build
make release-test
make walkthrough-notebooks
```

<a id="reproduce-the-data-research"></a>

[Developer guide](docs/development.md) contains the data-research reproduction commands and
separates optional research from inference. The required
submission is the public repository link containing code, pretrained artifact, Makefile and
README. Individual scores remain local unless explicitly requested through a private channel.

Use the review paths above rather than reading every notebook in order. The full feature
dictionary and canonical-vector reference remain available at the end of notebook 02.
Historical reports retain their original checkpoint results and terminology.

## Optional investigation tools

Exact Logistic Regression explanations are available on demand after provisioning the stream:

```sh
make explain RECORD_INDEX=1 OUTPUT_ROOT=../private-explanation
# Entirely fictional monitoring demonstration; no supplied data required:
make monitoring-demo
```

An explanation reconstructs the fitted logit from transformed-feature contributions; it
is not causal evidence. Novelty, recurring source signatures, distribution monitoring and
NumPy/context reuse remain opt-in experiments, disabled in default scoring. Both novelty
methods missed the numeric-shift objective, and standalone NumPy missed its performance
gate. Behavioral history is feasibility work only.

See the [extension guide](docs/phase7_extensions.md) for trusted private-profile packaging
and commands, and [notebook 06](notebooks/06_intelligent_monitoring_and_extensions.ipynb)
for the positive and negative results. Unfamiliarity, distribution change and recurrence
are investigation signals; none confirms fraud. The original
[verified core checkpoint](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline/tree/0eb47de9e190d4ee3ee5b15ffa067416058e2006)
remains available in history.
