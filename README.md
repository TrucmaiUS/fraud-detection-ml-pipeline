# Fraud Detection ML Streaming Pipeline

**Status: A8 Phase 1 decisions approved; S03 frozen and 69-slot design documented.** Reproducible
raw-first audit, deep EDA, split feasibility scripts and an executed narrative notebook
are available. Phase 2 execution is not yet authorized. Feature extraction for production, training and streaming inference are
not implemented. No trained model, classification metrics or supplied-stream replay
verification results are available yet. Evaluation assignments are frozen privately; public evidence contains aggregates and fingerprints only.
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

`make help` lists the available targets and the incomplete application status.
`make build` and `make dev-build` define the serving and experiment image builds;
the experiment image has been built and used for the analysis below; the actual serving
application and dependency closure remain unverified. Both images currently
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

## Reproduce the data research

After provisioning both supplied CSVs, run from the repository root in a POSIX shell:

```sh
make dev-build
make audit
make splits
make charts
make notebooks
make analysis-check
```

`audit` reads original string representations before any NA/type coercion, then writes
aggregate `reports/phase1/audit.json`. `splits` writes 23 candidate fold/holdout compositions
to `reports/phase1/splits.json`; this is the retained candidate-study snapshot. A8 separately approves S03 in `configs/evaluation.v1.json`.
`charts` creates nine aggregate figures, including the feature association/account-dependence
overview. `notebooks` generates and executes the
[research notebook](notebooks/01_data_audit_and_eda.ipynb) in a fresh Jupyter kernel using
those aggregate results; edit its narrative source in `analysis/notebook.py`.
`analysis-check` runs synthetic analytical tests and scans reports/notebook outputs and
chart metadata for private identifiers and local paths. The analysis does not fit models
or production preprocessing. The [review summary](reports/phase1/review.md) records
findings, A8 approvals, frozen-fold evidence, limitations and conditional research proposals.

Raw anomaly details, account evidence and candidate row assignments are written to
`../internal-evidence/phase1` by default, **outside this repository**. Override `INPUT_DIR`
with a directory containing the two CSVs, and `PRIVATE_DIR` with an external private
directory. Paths with spaces are supported. For example:

```sh
make audit splits INPUT_DIR="../supplied files" PRIVATE_DIR="../private evidence"
```

Data and code are mounted read-only into the experiment container; reviewed aggregate
reports, the notebook directory and external private evidence have separate writable
mounts. No supplied CSV is copied into an image. Jupyter execution and Matplotlib are
experiment-only, fully pinned in `requirements/analysis.txt` with the accepted core
requirements constrained unchanged. A Jupyter server or browser is not required to
execute the notebook. The serving target has no new analysis dependencies.

### Approved S03 freeze and feature design

```sh
make freeze-splits
make verify-splits
make closure-check
```

Freeze uses only the approved S03 splitter, compares retained candidate assignments,
and saves exact source-row indices/identity privately under `PRIVATE_DIR/frozen/s03.v1.json`.
`verify-splits` validates the existing file and never regenerates or overwrites assignments.
The source CSV SHA/order, runtime, configuration, row/group disjointness, both-class support,
exactly-once validation coverage and aggregate fold compositions are bound by
`reports/phase1/evaluation_freeze.json`. All later model/imbalance/approved ablation runs
must load these saved indices; predictive metrics must never change the seed/partitions.
A new reviewer can reconstruct the same assignment fingerprints with the supplied train
CSV and pinned runtime; the historical S01-S08 study is not rerun by these freeze targets.

[Feature schema v1](configs/feature_schema.v1.json) and the
[parser/eligibility contract](docs/feature_contract.md) document 69 approved base slots,
source states, normalization/recovery, pre-imputation eligibility and provenance. They
are declarative design, not a production extractor or fitted preprocessor. Exact fitted
preprocessing/indicators/settings remain deferred; F06 and subgroup diagnostics remain
proposals, not authorized experiments. The full baseline retains all 69 slots.

`analysis-check` publication scanning explicitly covers the public English notebook and
aggregate reports/charts. Internal Vietnamese learning notes remain local. Review every
new staged artifact separately; this scan is not comprehensive privacy certification.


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

The main evaluation target is unseen accounts. A8 approves S03 SGKF3/shuffle=True/seed42
under scikit-learn 1.8.0; exact assignments are frozen and verified. Average Precision is primary and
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
analysis/                   Shared descriptive audit, EDA, split and notebook tools
tests/                      Independent synthetic analysis checks
notebooks/                  Executed aggregate-only research narrative
reports/phase1/             Aggregate JSON, figures and review proposals
requirements/serving.txt     Provisional serving dependency closure
requirements/experiment.txt Tested exact experiment dependency freeze
requirements/analysis.txt   Experiment-only notebook and plotting pins
```

Production feature/model/stream modules and the approved final artifact remain future
work behind the review gates. Raw records, private identifiers, raw predictions, internal
logs and intermediate models remain outside the public repository.

Before completion, this README will include verified run commands, measured evaluation
results and limitations, failure behavior, artifact lifecycle, latency/throughput evidence,
and what would need to change for production or 100x workloads. Dataset size, arrival rate
and concurrent workload will be distinguished. No production SLA, calibrated real-world
fraud probability, exactly-once guarantee or production readiness is claimed.
