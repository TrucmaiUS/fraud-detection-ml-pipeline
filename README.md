# Fraud Detection ML Streaming Pipeline

**Status: selected U01 release and mandatory Phase 5 technical verification complete; Phase 6 packaging remains pending.**
The application replays CSV records incrementally through a bounded FIFO and one inference
worker, flushes every terminal row, and handles recoverable/failed inputs, cancellation,
fatal propagation and operational accounting. The default release is **ua-major-i00-v1**:
M02 Logistic Regression / I00 / U01 major-only UA representation, with 69 validated
canonical slots, 67 predictive slots and 141 fitted inputs. The [versioned artifact
contract](docs/release_artifact.md) describes strict loading and explicit A12 fallback.

The final refit used all 15,368 eligible training rows, exactly one classifier fit and
unchanged effective A10 settings; it converged in 23 iterations without warnings.
Pinned-serving artifact verification, all eight known stream anomalies, packaged CLI/Make
smoke and 421 full-suite regression tests passed. Full selected-release replay, matched
benchmarks and comprehensive reliability checks are recorded in the [Phase 5 report](reports/phase5/release/review.md).

U01 retained grouped development CV AP 0.913267, ROC-AUC 0.986007 and diagnostic
Recall@FPR<=1% 0.873567, versus A12 AP 0.894352. These repeatedly used grouped
**development** folds are not untouched test performance. Sparse outside-dominant-account
support and corruption sensitivity remain limitations. No calibrated probability,
production accuracy or unlabelled-stream accuracy claim is made. See [A14 evidence](reports/phase5/a14/review.md)
and [A15A comparison](reports/phase5/a15a/review.md), which rejected positive-account
weighting. Modeling research is closed for this assignment.

The original [A12 baseline](reports/phase3/baseline/review.md) remains byte-identical and
executable with `make run MODEL_DIR=artifacts`; no automatic fallback occurs.
Phase 6 clean-checkout packaging and final submission review remain separate gates.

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

`make help` lists explicit targets. The serving build includes only code, feature contracts
and nine pinned runtime dependencies; models/input are read-only runtime mounts.
Provision the original supplied stream (external reviewer access is assumed), then run:

```sh
mkdir -p data
cp "/path/to/supplied/stream_sessions.csv" data/stream_sessions.csv
make build
make run EXPECTED_RECORD_COUNT=4430
```

Inspect `outputs/<new-run-id>/scores.csv` and `summary.json`; the JSON startup log gives
the run path. The supplied-file expectation is 4,430 genuine scores (4,422 clean and
8 recovered); actual full-run observations are recorded in the Phase 5 report. The application
accepts generic strict 24-column inputs and reports actual counters/EOF/reference matching.
No training CSV, frozen assignments, experiment packages or retraining is required.

Optional configuration:

```sh
make run INPUT_FILE="/path/with spaces/stream.csv" OUTPUT_ROOT=outputs \
  RUN_DIR=new-run QUEUE_CAPACITY=64 REPLAY_RATE=10 EXPECTED_RECORD_COUNT=4430
```

Default is unthrottled; rate is positive finite and never uses event_ts or catch-up bursts.
Default queue capacity64 is a reasonable bounded burst buffer, not benchmark-tuned.
Explicit run directories must be new; restart replays from the beginning into new output.
The runtime emits exactly `record_index,session_id,risk_score,status,issue_codes`, with
JSON-array issue codes. Clean/recovered require genuine finite label-1 scores; failed
records have empty scores. Processing status is not a fraud classification.

Application/Docker exits are 0 complete/all-scored, 1 fatal, 2 invalid configuration,
3 complete/failed-records and 130 interrupted/incomplete. GNU Make wraps any nonzero
recipe result as2; use the summary or direct CLI/Docker for the exact application code.
[Streaming documentation](docs/streaming.md) records lifecycle, accounting, timing/memory
boundaries and cooperative-cancellation/flush limitations. `make artifact-check` remains
the historical A12 private-data-free smoke; `make release-check` verifies the selected U01
release. The [release lifecycle](docs/release_artifact.md)
separates developer refitting from inference. The application never trains as a fallback.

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

These are manual provisioning instructions; the Phase 4 replay uses shared production validation and inference.
`data/` and CSV files are Git ignored and excluded from the Docker build context.
Pretrained streaming inference requires only the supplied stream, committed artifact and
documented prerequisites; training data and retraining are not required.
External input paths, read-only data/model mounts and separate writable outputs are
implemented in `make run`; see the runtime contract for exact CLI options.

## Reproduce the data research

The commands below reproduce historical developer research; they are **not inference prerequisites**.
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
are implemented in the importable `src/fraud_pipeline` package. The full baseline retains
all 69 slots. A9 additionally approves fixed numeric missing masks in transformed LR/RF/MLP
inputs. F06 remains unexecuted. Bounded retrospective account diagnostics were later
executed and are explicitly labeled exploratory, label-aware development evidence.

`analysis-check` publication scanning explicitly covers the public English notebook and
aggregate reports/charts. Internal Vietnamese learning notes remain local. Review every
new staged artifact separately; this scan is not comprehensive privacy certification.


## Verify production features and preprocessing

The independent synthetic tests require the experiment image and no supplied data or
private assignments:

```sh
make dev-build
make feature-test
```

The actual-data command additionally requires both unchanged supplied CSVs and the existing
frozen S03 file from the approved freeze procedure above. It verifies the saved bindings
without regenerating assignments. Configure separate private Phase 1 and Phase 2 directories:

```sh
make feature-verify INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 FEATURE_PRIVATE_DIR=../internal-evidence/phase2
```

It writes aggregate `reports/phase2/verification.json`; row diagnostics and fitted
preprocessing manifests stay in the external private evidence directory. It preserves
source order and all frozen rows, fits preprocessing only on each training partition,
and transforms validation and stream inputs without learning from them. No classifier
fit or risk-score output occurs. See the [Phase 2 evidence and rationale](reports/phase2/review.md)
and [versioned preprocessing settings](configs/preprocessing.v1.json).

For direct Python imports in the approved dependency environment, set `PYTHONPATH=src`.
`fraud_pipeline.features.extract_record` accepts one exact 24-column mapping;
`fraud_pipeline.validation.extract_dataset` calls that same function for batches and adds
per-dataset identity checks. `canonical_frame` supplies stable order and dtypes.
`ModelPreprocessor` exposes `fit`, inference-only `transform`, output names and provenance.
Eligibility and feature-stage quality are checked before preprocessing; the Phase 4 runtime adds genuine scores and final
`clean`/`recovered` terminal statuses after successful per-record output flush.

### Read the executed feature walkthrough

The [feature engineering and preprocessing notebook](notebooks/02_feature_engineering_and_preprocessing.ipynb)
walks through all 69 base slots, concrete parsing/recovery examples, eligibility, fitted
preprocessing, before/after matrices and fold isolation. It includes executed tables and
nine explanatory figures. All row-level examples are synthetic; supplied-data findings
come from accepted public aggregate evidence. No classifier is trained.

To regenerate it from a fresh Jupyter kernel using the pinned experiment environment:

```sh
make dev-build       # Only if the approved experiment image is not already available.
make feature-notebook
```

Run from the repository root with the Docker/GNU Make prerequisites above. No supplied CSVs,
private frozen assignments, browser or Jupyter server are needed for this target. Generation
and narrative source is `analysis/feature_notebook.py`; production modules and accepted
reports are reused without rerunning full Phase 1/2 verification. Every output is saved in
the notebook. Internal translated learning notebooks remain local and Git ignored.

## Design direction

The implemented architecture is a single process with a main coordinator, one CSV replay
producer, one inference worker and a bounded FIFO queue:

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
not permitted. Basic behavior has independent Phase 4 tests and actual serving-runtime
smoke evidence; the completed Phase 5 reliability matrix adds full replay, injected faults,
real signals/container cleanup and controlled matched performance evidence.

## Model and evaluation plan

### Controlled Stage A experiments

The A10 runner executes only Dummy, Logistic Regression, Random Forest,
HistGradientBoosting and MLP with I00/F01 on the existing three frozen S03 folds.
The fixed settings are in [experiments.stage_a.v1.json](configs/experiments.stage_a.v1.json).
Complete effective estimator defaults are written before any classifier fit. Training
orchestration is separate from the inference-only positive-class score adapter.

```sh
make experiment-test
make stage-a INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 EXPERIMENT_PRIVATE_DIR=../internal-evidence/phase3 STAGE_A_REPORT_DIR=../reproduced-stage-a-results
make stage-a-report STAGE_A_REPORT_DIR=../reproduced-stage-a-results
```

The first target uses independent synthetic fixtures only and does not rerun the retained
feature tests. The second requires the original training CSV and existing private
`PRIVATE_DIR/frozen/s03.v1.json`; it verifies their bindings without regenerating folds.
It does not read the stream CSV. Numeric libraries and RF use one thread/job, the Docker
container has CPU quota 1, and all fits run sequentially. No validation weights/resampling,
outer-fold early stopping, tuning, calibration or serving threshold is used.

Aggregate reports go to `reports/phase3/stage_a`; intermediate fitted fold interfaces,
full private logs and held-out predictions stay in the external experiment directory.
Existing reports are never overwritten. To explicitly reproduce a published run, choose
a new report location, for example `STAGE_A_REPORT_DIR=../reproduced-stage-a-results`.
Stage B–E and Phase 5 selected-release reliability/benchmark verification are complete in their declared scopes; clean-checkout packaging remains a separate Phase 6 gate.

The accepted run produced 15/15 PASS fits and 41/41 new synthetic experiment tests.
LR had the highest AP on all three folds (mean 0.894352, descriptive sample SD 0.062468).
LR + HGB completed the bounded imbalance and ablation studies. The [B–E review](reports/phase3/continuation/review.md)
adds paired per-fold comparisons, fixed account-concentration diagnostics, same-fitted
raw-corruption stress, and actual intermediate serving/serialization evidence.
[Reproduction instructions](docs/phase3_continuation.md) distinguish private actual-data
prerequisites from `make continuation-test`, which needs synthetic inputs only.

The shared feature pipeline extracts UTC cycles, sensor coverage and measurements,
permission sets/counts and UA version components, alongside all structured fields.
Training and streaming serving use the same deterministic extraction and fitted preprocessing. Identifiers, target labels
and future information are excluded from predictive features.

The candidate pool is Logistic Regression, Random Forest, HistGradientBoosting and a
lightweight MLP, with a Dummy reference. Controlled, fixed-configuration experiments
have examined original class distribution and targeted compatible imbalance strategies,
feature-group ablations and raw-input recovery robustness. No hyperparameter search is planned.

The main evaluation target is unseen accounts. A8 approves S03 SGKF3/shuffle=True/seed42
under scikit-learn 1.8.0; exact assignments are frozen and verified. Average Precision is primary and
ROC-AUC secondary; validation samples stay unchanged and learned transforms/resampling
are confined to training partitions. The immutable A12 baseline is LR I00/F01; the approved default release is U01/I00 with major-only UA. Comparative results and limitations are documented in the Phase 5 report.
Stages A–E provide development grouped-CV evidence, with label-aware EDA, repeated model
comparisons and sparse positive-account support. Outside the dominant six accounts,
A12 LR I00 mean fold AP is 0.168850, versus U01 0.187654; successful recovery does not establish prediction reliability. There is no measured hidden-stream performance or future-time guarantee.

## Artifact and reproducibility

The historical A12 release is an inference-only `artifacts/model.joblib`, accompanied by
`artifacts/manifest.json` and `artifacts/feature_schema.json`. It contains fitted A9
preprocessing and the final LR estimator, with no raw records, identifiers, training
label vectors, predictions, samplers or training orchestration. Startup validates
format/runtime/schema/code/checksums, fitted state/layout/provenance, positive mapping
and estimator compatibility; inference never trains on failure.

`fraud_pipeline.release_artifacts.load_release` dispatches once at startup; version 1 uses unchanged `fraud_pipeline.artifacts.load_artifact`. The returned
`LoadedArtifact.score_outcome` refuses ineligible records before classifier inference;
`predict_canonical` accepts a typed canonical frame. Output is the continuous original
label-1 score, finite in [0,1], with no calibration or serving decision threshold.

Only trusted joblib artifacts may be loaded: deserialization can execute arbitrary code,
and checksums establish integrity relative to a manifest, not authenticity or safety.
The preserved A12 model is 10,553 bytes; the selected U01 model is 10,513 bytes.
Batch/single and pre/post-load parity passed at 1e-12 for both releases.
The historical A12 training command exposed a representation-sensitive state-hash error after
its sole fit. The correction and successful verification retained identical model bytes;
no second fit was run and the missing fit-only timer is disclosed in the report.

The unchanged pinned Python base and nine exact serving dependencies passed actual
isolated final-artifact verification. No experiment/sampler/test/plot package is needed
for inference. Full fresh-checkout streaming reproduction remains a later gate; an
image build or artifact-only check does not establish end-to-end runnable submission.

## Repository layout and remaining work

```text
Dockerfile                  Separate serving / experiment environment targets
Makefile                    Explicit run, synthetic checks, environment builds and developer targets
analysis/                   Shared descriptive audit, EDA, split and notebook tools
experiments/                Bounded A–E training, metrics and private evidence orchestration
src/fraud_pipeline/          Shared features/artifacts plus streaming, output and metrics
verification/               Artifact, independent replay, reliability and benchmark verification
configs/                    Versioned evaluation, feature and preprocessing contracts
tests/                      Independent synthetic analytical and production feature checks
notebooks/                  Executed aggregate-only research narrative
reports/phase1/             Aggregate JSON, figures and review proposals
reports/phase2/             Safe aggregate feature/preprocessing verification evidence
reports/phase3/stage_a/     Aggregate Stage A results, effective defaults and review report
reports/phase3/continuation/ Aggregate B–E comparisons and serving evidence
artifacts/                  Immutable A12 fallback plus releases/ua-major-i00-v1
reports/phase3/baseline/     Final refit, artifact verification and baseline rationale
reports/phase4/              Safe aggregate streaming implementation evidence
reports/phase5/release/      Selected release, reliability and matched benchmark evidence
requirements/serving.txt     Verified final baseline inference dependency closure
requirements/experiment.txt Tested exact experiment dependency freeze
requirements/analysis.txt   Experiment-only notebook and plotting pins
```

The selected U01 artifact, streaming application and mandatory Phase 5 reliability/benchmark
checks passed in their declared scopes. Three matched full runs per release measured mean
31.05 scored/s for U01 versus12.22 for A12 (2.54x), CPU quota1, one BLAS/OpenMP thread.
Inference P95 averaged41.96ms; unthrottled end-to-end P95 averaged2.484s because the bounded
queue deliberately backpressures the producer. See the [controlled benchmark](reports/phase5/release/benchmark.md)
for exact boundaries, full observations and host-specific limitations. Fresh-checkout
packaging/reproducibility remains Phase6. Raw records, private identifiers, raw predictions, internal
logs and intermediate models remain outside the public repository.

Phase 6 must verify these instructions from a fresh checkout with supplied input, without
retraining or private local state. Final documentation/submission review remains separately
gated. No production SLA, calibrated real-world fraud probability, exactly-once guarantee
or production readiness is claimed.
