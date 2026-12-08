# Fraud Detection ML Streaming Pipeline

**Status: Phase 0 design and repository setup.** This repository currently contains
environment specifications and bootstrap commands. Data audit, feature extraction,
training, evaluation and streaming inference are not implemented. No trained model,
classification metrics or supplied-stream verification results are available yet.
This is not a runnable submission yet.

## How to run

The supported target is Docker-first **Linux x86-64 / Python 3.12.16**. Install Git,
a POSIX shell, GNU Make, Docker with a running Linux-container engine, and internet
access. Windows development uses WSL with GNU Make and Docker Desktop WSL integration.
ARM, macOS and other deployment routes have not been verified.

Bootstrap commands, from a POSIX shell:

```sh
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
make help
```

`make help` lists the available bootstrap targets and the incomplete application status.
`make build` and `make dev-build` define the serving and experiment image builds;
their project-specific execution has not yet been verified. Both images currently
default to printing the Python version, not running inference.

`make run` deliberately fails while the artifact/application is absent. It never
trains a model or fits preprocessing as a fallback. The final checkout-to-inference
commands and expected scored outputs will be verified and documented when implemented.

### Supplied data

The supplied datasets and original assignment are not redistributed. A reviewer is
assumed to have access to the supplied stream CSV; this external access is not
independently confirmed. To place it at the intended default local path:

```sh
mkdir -p data
cp "/path/to/supplied/stream_sessions.csv" data/stream_sessions.csv
```

Developers will also need the supplied training CSV for audit and training:

```sh
cp "/path/to/supplied/sessions_train.csv" data/sessions_train.csv
```

These are manual provisioning instructions, not a claim that replay is implemented.
`data/` and CSV files are Git ignored and excluded from the Docker build context.
Future pretrained inference will require only the supplied stream, committed final
artifact and documented prerequisites; training data and retraining will not be required.
Configurable external input paths, read-only data/model mounts and separate writable
outputs will be documented with the actual application commands.

## Design direction

The intended architecture is a single process with one CSV replay producer, one
inference worker and a bounded FIFO queue:

```text
CSV replay -> bounded queue -> validation/recovery -> shared features
                                                   -> fitted model -> incremental output
```

Bounded buffering separates ingestion from inference and makes backpressure explicit.
It adds concurrency and shutdown complexity, is not durable across process crashes,
and does not itself increase steady-state inference throughput. No external broker
or distributed orchestration is required.

Recoverable malformed fields should retain genuine inference when enough usable input
remains. Record failures must be accounted for; model/worker/output system failures
must propagate explicitly. Arbitrary replacement scores and silent record drops are
not permitted. These behaviors still require implementation and failure tests.

## Model and evaluation plan

Deliberate feature engineering will address timestamps, sensor JSON, permission lists
and client strings, alongside eligible structured fields. Training and serving will
share deterministic extraction and fitted preprocessing. Identifiers, target labels
and future information are excluded from predictive features.

The candidate pool is Logistic Regression, Random Forest, HistGradientBoosting and a
lightweight MLP, with a Dummy reference. Controlled, fixed-configuration experiments
will examine original class distribution and targeted compatible imbalance strategies,
feature-group ablations and masked-input robustness. No hyperparameter search is planned.

The main evaluation target is unseen accounts. A reproducible split feasibility study
will precede protocol approval and frozen folds. Average Precision is primary and
ROC-AUC secondary; validation samples stay unchanged and learned transforms/resampling
are confined to training partitions. Model and imbalance selection remain pending.
There are no measured predictive results or claims about hidden stream performance.

## Artifact and reproducibility

The planned final artifact is an inference-only `artifacts/model.joblib`, accompanied
by `artifacts/manifest.json` and `artifacts/feature_schema.json`. It will contain fitted
preprocessing and estimator state, without training-only samplers. Manifest/schema,
versions, checksums, fitted state and positive-label mapping must be checked at startup.
Only trusted joblib artifacts may be loaded: deserialization can execute arbitrary code,
and a checksum does not establish authenticity.

The Dockerfile pins the accepted Python base digest. Experiment dependencies are frozen
separately from the bootstrap serving closure. The latter is provisional: actual custom
features and the final fitted artifact may require additional already-tested dependencies,
including pandas. Final dependency closure, artifact round-trip and a fresh checkout run
remain to be verified. A successful image build alone will not establish reproducibility.

## Repository layout and remaining work

```text
Dockerfile                  Separate serving / experiment environment targets
Makefile                    Bootstrap help/build/dev-build and explicit run guard
requirements/serving.txt     Provisional serving dependency closure
requirements/experiment.txt Tested exact experiment dependency freeze
```

Source modules, reproducible audit/split/experiment scripts, independent synthetic tests,
aggregate reports and the approved final artifact will be added when their actual work
begins. Raw records, private identifiers, raw predictions, internal logs and intermediate
models remain outside the public repository.

Before completion, this README will include verified run commands, measured evaluation
results and limitations, failure behavior, artifact lifecycle, latency/throughput evidence,
and what would need to change for production or 100x workloads. Dataset size, arrival rate
and concurrent workload will be distinguished. No production SLA, calibrated real-world
fraud probability, exactly-once guarantee or production readiness is claimed.
