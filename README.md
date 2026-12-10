# Fraud Detection ML Streaming Pipeline

## Project Overview

This project addresses the problem of ranking incoming sessions for suspicious behavior while
delivering their results reliably. Telemetry can be incomplete or malformed, so predictive
modeling and stream handling need to be designed together. The objective is to produce
inspectable session-level risk scores as records arrive and continue past recoverable input damage.

My approach combines data-centric model development with a small streaming system whose
behavior can be checked directly. The resulting prototype uses a pretrained Logistic Regression
and shared feature extraction to process supplied synthetic session data through a bounded
producer–worker pipeline. It replays CSV input continuously and flushes each eligible session's
score without requiring training data or retraining to run inference.

<a id="choose-a-review-path"></a>

## Exploring the Project

The executable pipeline runs independently of the notebooks and already includes a pretrained
model. The public synthetic demo needs no private data. The notebooks explain the development
process and technical decisions, and their saved outputs can be viewed on GitHub without
execution. Reading all six is not a prerequisite for running the system; the paths below
support different interests.

| Interest | Starting point |
|---|---|
| Main findings | [Key Results](#key-results) and [Limitations](#limitations-and-future-work) |
| Running the pipeline | [Quick Start](#quick-start), with a [public synthetic demo](#option-a--public-synthetic-demo) that needs no private data |
| Engineering decisions | [Streaming walkthrough](notebooks/04_streaming_pipeline.ipynb) and [reliability/performance](notebooks/05_reliability_and_performance.ipynb) |
| ML decisions | [Feature examples](notebooks/02_feature_engineering_and_preprocessing.ipynb) and [model comparison](notebooks/03_model_training_and_evaluation.ipynb) |
| Supporting analysis | [Data audit](notebooks/01_data_audit_and_eda.ipynb); [Notebook 06](notebooks/06_intelligent_monitoring_and_extensions.ipynb) covers supplementary experiments |

<a id="problem-statement-and-design-considerations"></a>

## Problem Statement

The inputs are 15,368 labeled training sessions and an unlabeled stream of 4,430 sessions
from different accounts. Each session combines numeric and categorical fields with structured
telemetry. The predictive objective is to rank suspicious sessions using information available
when they arrive.

The streaming objective is to emit session identifiers, scores and explicit processing outcomes
incrementally, preserving usable information when individual fields are damaged. Ineligible
records receive a failed outcome with no score. A positive-class score supports ranking;
it is neither a calibrated fraud probability nor a confirmed fraud decision.

## Key Challenges & Constraints

The following properties of the data and execution setting determine how the solution is
developed and what its results can establish.

| Challenge | Implication for the approach |
|---|---|
| Class imbalance | Only about 4.2% of training sessions are positive, so ranking metrics are more informative than accuracy alone. |
| Account dependence and unseen accounts | Positives concentrate in a few accounts, and client versions may carry account-specific associations. Validation must hold out accounts and inspect positive-account support, without assuming that grouping guarantees external generalization. |
| Heterogeneous telemetry | Sensor JSON, timestamps, permissions and inconsistent client strings need explicit extraction rules shared by training and inference. |
| Missing and malformed values | Expected gaps differ from damage. Recovery preserves valid fields, and eligibility is decided before imputation can fill a vector. |
| Incremental delivery | A computed score is not yet a delivered result. Output must be flushed while ingestion continues, with explicit backpressure and shutdown behavior. |
| Unlabeled streaming input | Replay can establish coverage, recovery and score parity, but predictive evaluation must use labeled development data. |
| Reproducibility | Inference must reuse a packaged model and preprocessing state in a pinned runtime, without fitting from the stream or requiring retraining. |

## Proposed Approach

The development process begins by examining source semantics, missingness and account
dependence. Feature engineering turns the raw telemetry into a stable, named representation,
while preprocessing learns only from training rows within grouped folds. Fixed model
comparisons then assess ranking, robustness and cost without a hyperparameter search.

The methodology connects these development decisions to the later service checks:

```mermaid
flowchart LR
  D[Understand data] --> F[Engineer features]
  F --> M[Compare models]
  M --> P[Package model]
  P --> S[Serve stream]
  S --> E[Evaluate system]
```

After selection, the final configuration is fitted to the full training set and packaged with
its schema and compatibility metadata. Streaming inference loads that bundle once and reuses
the same feature interpretation and learned preprocessing. System evaluation independently
compares delivered rows with offline inference, exercises incremental output and failure
handling, and measures complete-application performance under matched settings. The runtime
architecture later in this document describes record processing rather than this development sequence.

## Key Results

| Evidence | Result | Interpretation |
|---|---|---|
| Grouped development CV | AP 0.913267; ROC-AUC 0.986007 | Ranking on held-out accounts, after repeated development choices |
| Supplied stream replay | 4,430 scores: 4,422 clean, 8 recovered, 0 failed | Coverage and recovery, not predictive accuracy |
| Matched application benchmark | 31.048 scored/s versus 12.221 for the reference; 2.540× | Complete applications on the recorded single-host workload |
| Streaming–batch parity | Largest recorded score difference 1.11e-15; rtol=atol=1e-12 | Delivery agrees with offline inference from the same fitted model |

**Primary uncertainty:** six accounts contain 583 of the 646 positives. Holding out accounts
prevents direct sharing, but sparse support outside those six and repeated development leave
performance on unfamiliar accounts uncertain. The detailed evaluation below preserves that limitation.

<a id="how-to-run--quick-start"></a>

## Quick Start

Choose one terminal workflow below and run each step in order. Wait for each command to
finish successfully before continuing; if it reports an error, resolve it first.

### Step 1 — Environment Setup

The application runs inside a **Linux x86-64 / Python 3.12.16** container with a digest-pinned
base and exact dependencies. Choose either host workflow below; Python and ML dependencies
remain inside the same image. Direct Windows execution was checked in Windows PowerShell
5.1 and PowerShell 7, including full replay through Windows paths with spaces. This verifies
Linux containers hosted on Windows, not native Windows Python. Separate-machine reproduction
and macOS/ARM deployment remain unverified.

<a id="windows-host"></a>

#### Windows — Docker Desktop + PowerShell

Install [Git for Windows](https://git-scm.com/install/windows) and
[Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/), then start
Docker Desktop with Linux containers and its WSL 2 backend. Windows may need the WSL 2 feature
enabled or updated; follow [Docker's backend requirements](https://docs.docker.com/desktop/features/wsl/).
A separate Ubuntu distribution and GNU Make are **not required** for this path.

Open Windows PowerShell 5.1 or PowerShell 7, with `git` and `docker` on PATH. Check that the
Docker client can reach the running Linux engine:

```powershell
git --version
docker version
docker info
```

`git --version` should print a version. `docker version` must show both Client and Server,
and `docker info` must report `OSType: linux` without a connection error.

<a id="linux-host"></a>

#### Linux / WSL — Docker + Make

On a Linux host, install and start Docker Engine using the [instructions for your distribution](https://docs.docker.com/engine/install/),
and configure [Docker access for the user running Make](https://docs.docker.com/engine/install/linux-postinstall/).
For an existing WSL distribution, use Docker Desktop's WSL integration instead. Git, GNU Make
and a POSIX shell must be available in the Linux environment. Make also uses GNU coreutils'
`realpath`. On Ubuntu/Debian, install the host tools with:

```sh
sudo apt-get update
sudo apt-get install -y git make coreutils
```

From the WSL or Linux terminal, check that the tools are available and the Docker client can
reach its running server before continuing:

```sh
git --version
make --version
docker version
docker info
```

The version commands should identify Git and GNU Make. Docker must show both Client and
Server, and `docker info` must report `OSType: linux` without a connection error.

### Step 2 — Clone and Build

Both workflows build the unchanged serving target and validate the provided model without
private data. Internet access is needed for the first build. Start in the directory where
you want to keep the project, then use the commands for your selected terminal below.
After `Set-Location` or `cd`, the working directory is the repository root, containing
`README.md` and `Makefile`. Run all later commands there, in the same terminal session
so the PowerShell variables remain available.

#### Windows PowerShell

```powershell
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
Set-Location fraud-detection-ml-pipeline
$projectRoot = (Get-Location).Path
$modelPath = (Resolve-Path -LiteralPath '.\artifacts\releases\ua-major-i00-v1').Path
$imageName = 'fraud-pipeline-serving:dev'

docker build --platform linux/amd64 --target serving -t $imageName .
docker run --rm --platform linux/amd64 --cpus=1 `
  --mount "type=bind,source=$projectRoot,target=/code,readonly" `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  -e PYTHONPATH=/app/src:/code $imageName `
  python -m verification.release_artifact --model-dir /models --synthetic-only
```

#### Linux / WSL

```sh
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
make help
make build
make release-check
```

The build creates the `fraud-pipeline-serving:dev` image. The final validation command
should print JSON containing `"status": "PASS"` and finish with exit code 0. It requires
neither dataset nor retraining. In PowerShell, inspect `$LASTEXITCODE` immediately after
the command; in Linux/WSL, use `echo $?`.

To rebuild without cached layers, add `--no-cache --pull` to `docker build`, or use
`make build BUILD_FLAGS="--no-cache --pull"` with the Make workflow.

### Step 3 — Choose an Execution Mode

Choose either option from the repository root. Option A requires no input files;
Option B requires the supplied stream CSV. Neither requires the training dataset.

#### Option A — Public Synthetic Demo

This is the recommended first run for visitors without the original datasets. It uses nine
fictional sessions and the pretrained model:

**Windows PowerShell:**

```powershell
docker run --rm --platform linux/amd64 --cpus=1 `
  --mount "type=bind,source=$projectRoot,target=/code,readonly" `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  -e PYTHONPATH=/app/src:/code $imageName `
  python -m verification.synthetic_demo --model-dir /models
```

**Linux / WSL:**

```sh
make demo
```

#### Option B — Full Stream Replay

This mode requires the original supplied `stream_sessions.csv`; the synthetic source CSVs
are not redistributed. The training file, `sessions_train.csv`, is **not required** because
the pretrained model is already included.

**1. Create the input directory.** A fresh clone has no `data/` directory: it is ignored
by Git. From the repository root, run the command for your terminal:

**Windows PowerShell:**

```powershell
New-Item -ItemType Directory -Force -Path '.\data' -ErrorAction Stop | Out-Null
```

**Linux / WSL:**

```sh
mkdir -p data
```

**2. Copy the input manually.** Open the cloned repository's `data` folder in File Explorer
or your Linux file manager. Copy the supplied `stream_sessions.csv` from its current
location and paste it into this folder, keeping that filename. Copy the file itself,
not a folder containing it. The original file is left unchanged. If using WSL, running
`explorer.exe .` from the repository root opens that folder in Windows File Explorer;
then open `data`.

**3. Check the placement.** Your local folders should now look like this:

```text
fraud-detection-ml-pipeline/
├── README.md
├── Makefile
├── artifacts/releases/ua-major-i00-v1/
│   ├── model.joblib
│   ├── manifest.json
│   └── feature_schema.json
└── data/
    └── stream_sessions.csv
```

**4. Verify the file.** Return to the same terminal at the repository root and run the
check for your platform:

**Windows PowerShell:**

```powershell
Test-Path -LiteralPath '.\data\stream_sessions.csv' -PathType Leaf
```

Expected output: `True`.

**Linux / WSL:**

```sh
test -f data/stream_sessions.csv && printf '%s\n' 'Input file ready'
```

Expected output: `Input file ready`. If the check does not show the expected output,
check the filename and folder placement before proceeding.

**5. Run the replay.** Use the commands for your terminal below. Both read the file you
just placed at `data/stream_sessions.csv`.

**Windows PowerShell:**

```powershell
$inputPath = (Resolve-Path -LiteralPath '.\data\stream_sessions.csv' -ErrorAction Stop).Path
$outputPath = [IO.Path]::GetFullPath((Join-Path $projectRoot 'outputs'))
if ($outputPath -eq $modelPath -or
    $outputPath.StartsWith($modelPath.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must not be inside the model directory.'
}
New-Item -ItemType Directory -Force -Path $outputPath -ErrorAction Stop | Out-Null

docker run --rm --init --platform linux/amd64 --cpus=1 `
  --mount "type=bind,source=$inputPath,target=/input/stream.csv,readonly" `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  --mount "type=bind,source=$outputPath,target=/outputs" `
  $imageName python -m fraud_pipeline.streaming `
  --input /input/stream.csv --model-dir /models --output-root /outputs `
  --queue-capacity 64 --metric-sample-capacity 1024 --expected-record-count 4430
```

The input and model mounts are read-only; output uses a separate writable directory. The
host guard rejects output inside the model directory, and the application retains its
startup, output-ownership and collision checks. To pace arrival, append `--replay-rate 20`
to the Docker command. Inspect `$LASTEXITCODE` immediately after `docker run` for its exit status.

**Linux / WSL:**

```sh
make run INPUT_FILE=data/stream_sessions.csv EXPECTED_RECORD_COUNT=4430
```

`INPUT_FILE` defaults to this path in Make, so it can also be omitted.

<details>
<summary>Advanced alternatives: command-line copying, external input and pacing</summary>

The examples in this section require editing. Replace every `REPLACE_WITH_ACTUAL_SOURCE`
path with the real source directory before running it; these are not ready-to-run paths.

**Command-line copying.** After creating `data/`, you may use one of these instead of
the file manager, then return to the placement and existence checks above:

```powershell
Copy-Item -LiteralPath 'C:\REPLACE_WITH_ACTUAL_SOURCE\stream_sessions.csv' -Destination '.\data\stream_sessions.csv' -ErrorAction Stop
```

```sh
cp "/REPLACE_WITH_ACTUAL_SOURCE/stream_sessions.csv" data/stream_sessions.csv
```

For a Windows source accessed through WSL, use its `/mnt/c/...` path instead of `C:\...`.

**External input.** To keep the CSV outside the repository, skip directory creation and
copying. In the Windows replay block, replace only its first `$inputPath` assignment with
the following line, then run the rest of that block unchanged:

```powershell
$inputPath = (Resolve-Path -LiteralPath 'C:\REPLACE_WITH_ACTUAL_SOURCE\stream_sessions.csv' -ErrorAction Stop).Path
```

For Linux/WSL, use an absolute input path; a separate output root is also supported:

```sh
make run INPUT_FILE="/REPLACE_WITH_ACTUAL_SOURCE/stream_sessions.csv" \
  OUTPUT_ROOT="../private output" EXPECTED_RECORD_COUNT=4430
# Optional pacing and a new explicit destination:
make run REPLAY_RATE=20 QUEUE_CAPACITY=64 RUN_DIR=new-run EXPECTED_RECORD_COUNT=4430
```

</details>

### Step 4 — Expected Output

**Synthetic demo.** The terminal prints JSON containing `"demo": "PASS"`, one clean score, four
recovered scores and four intentionally failed records with empty scores. Those failures
exercise an empty session, a missing session ID, unknown-only telemetry and a duplicate ID.
The reported `"exit_code": 3` belongs to the inner streaming run, which completed with failed
records; the demo wrapper itself exits 0. These four rejections are expected, not a failed
setup. Results are printed in the terminal; temporary output storage is deleted when the
demo finishes, so no persistent `outputs/` files are produced. These fictional cases test
handling and delivery, not predictive accuracy.

**Full replay.** The stderr startup event identifies the persistent run directory containing
`scores.csv` and `summary.json`. With the default commands, its container path
`/outputs/run-<generated-id>/` corresponds to `outputs/run-<generated-id>/` in your local
repository. Output files remain there after the container exits. List them from the
repository root:

```powershell
Get-ChildItem -Path '.\outputs\run-*\scores.csv', '.\outputs\run-*\summary.json'
```

```sh
ls outputs/run-*/scores.csv outputs/run-*/summary.json
```

Use the command for your terminal; it should list both files for each completed run.
Open the latest run's `summary.json` to inspect the outcome. For the original supplied
file, the recorded result is `exit_code: 0`, `status: "complete_all_scored"`,
`completion.eof: true` and counters showing **4,430 scores: 4,422 clean, 8 recovered, 0 failed**.
The terminal also emits a completion event; scores are written to CSV, not printed as a table.
Each CSV row uses this schema:

```text
record_index,session_id,risk_score,status,issue_codes
```

Rows are written and flushed incrementally. Issue codes are JSON arrays, and a failed record
has an empty score. Individual full-replay outputs contain private identities and must stay
local. Replay is unthrottled by default. Input/model mounts are read-only. Each run creates a
new child directory under the output root; an existing run destination is rejected rather
than overwritten or appended. Restart replays from the
beginning into a new directory, as demonstrated in the [clean-checkout execution record](reports/phase6/review.md).

<a id="data-understanding-and-feature-engineering"></a>

## Data Understanding

The training set contains 140 accounts and approximately 4.2% positive sessions. Their
concentration in six accounts limits positive-account diversity. Client versions may also
carry account-specific associations even when IDs are excluded.

![Observed class imbalance and positive-account concentration](reports/presentation/figures/data_concentration.png)

This motivates account-disjoint validation and simpler client representations, without
proving memorization. IDs, labels and operational/parser metadata are excluded from predictors.
The [data audit](notebooks/01_data_audit_and_eda.ipynb) explains the evidence and its limits.

## Feature Engineering and Preprocessing

Shared extraction gives training and inference the same interpretation of each source:

| Source | Representation and reasoning |
|---|---|
| Structured fields | Fifteen numeric values and three normalized categories are retained; `noise_a/b/c` have unspecified semantics. |
| Sensor JSON | Sensor count, per-sensor presence, means, variances and sample counts preserve absent/empty/missing/malformed distinctions without mixing unspecified units. |
| Timestamp | UTC hour/weekday sine–cosine cycles preserve adjacency; structured `hour_of_day` remains independent because its meaning is unspecified. |
| Permissions | Order-invariant, deduplicated multi-hot tokens and a distinct valid-token count distinguish known, unknown and malformed input. |
| Client identifier | Three formats are normalized and OS/channel consistency is checked; only major version enters prediction, while all canonical components remain validated. |

Missing and damaged values can both become NaN, but their source states remain distinct.
Eligibility requires a usable identity and substantive observed information **before imputation**.
Valid fields survive damage elsewhere; imputation cannot make an empty session eligible,
and truncated telemetry is not reconstructed.

Medians, scaling and category vocabulary are learned only from training rows and reused at
inference; unseen categories never trigger refitting. The shared extractor defines 69 typed
values, of which 67 feed the selected model's 141 encoded inputs. The [feature reference](docs/feature_contract.md)
and [worked examples](notebooks/02_feature_engineering_and_preprocessing.ipynb) give the exact layout and dictionary.

<a id="evaluation-and-model-choice"></a>

## Model Selection and Evaluation

Validation holds out whole accounts to match the unfamiliar-account setting. Three fixed
StratifiedGroupKFold folds (shuffle, seed 42) fit preprocessing on training rows alone and
preserve validation rows at their natural prevalence. AP measures rare-positive retrieval
using `sklearn.metrics.average_precision_score`, rather than trapezoidal PR-curve integration;
ROC-AUC is secondary. Recall@FPR≤1% is a label-aware diagnostic operating point with whole-tie
and integer false-positive rules, not a deployment threshold. Fold means are unweighted;
sample SD describes variation, not a confidence interval.

Dummy, Logistic Regression, Random Forest, HistGradientBoosting and MLP used fixed configurations.
Comparisons covered imbalance treatments, source ablations, client representations, account-aware
weights and same-model raw-input corruption. I selected **unweighted major-only UA Logistic
Regression** because it improved ranking, difficult-fold behavior and tested corruption results
without adding model complexity. The choice also considered coverage, cost, stability and
maintainability. Positive-account weighting reduced objective concentration but worsened
ranking and robustness, so it was rejected.

The artifact is one full-training fit, not a validation-fold model. Serving performs no learning,
resampling, calibration or threshold selection. Training scores only check invariants;
the [model walkthrough](notebooks/03_model_training_and_evaluation.ipynb) documents the comparisons.

The selected model's mean AP outside the six dominant positive accounts is **0.187654**.
Its per-fold support makes the uncertainty more informative than that mean alone:

| Fold | Evaluated rows | Positives | Prevalence | Model AP | Constant-score AP |
|---|---:|---:|---:|---:|---:|
| 1 | 4,912 | 13 | 0.2647% | 0.370025 | 0.002647 |
| 2 | 4,851 | 20 | 0.4123% | 0.048065 | 0.004123 |
| 3 | 4,951 | 30 | 0.6059% | 0.144871 | 0.006059 |

Constant-score AP equals prevalence within each subset. AP therefore depends on population
composition as well as ranking; the overall-to-subgroup gap is not a pure generalization-loss
estimate. Performance above that reference does not establish reliable transfer: the analysis
is retrospective, variation is large and only 63 positives remain. Recovery coverage likewise
does not guarantee ranking quality.

<a id="architecture-and-inference-lifecycle"></a>

## Streaming Architecture

I selected a bounded in-process queue to separate arrival from scoring with little infrastructure.
One producer reads logical CSV records; one worker scores in order and flushes each result.
The queue absorbs bursts and blocks ingestion when full, but adds neither classifier capacity
nor durable storage.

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

The model is loaded once before accepting records. Normal completion drains the queue;
interruption stops ingestion and drains healthy accepted work. Fatal model/output errors
abort with partial counts and the first root cause. An empty queue alone cannot prove
completion, because a final enqueue may still follow; the worker checks again after producer
completion. Pacing uses a monotonic clock, preserves order and avoids catch-up bursts after
blocking. `event_ts` remains a feature. [Notebook 04](notebooks/04_streaming_pipeline.ipynb)
demonstrates a score visible while the producer is blocked before EOF; the [streaming reference](docs/streaming.md)
defines the counters and timing boundaries.

The default release at `artifacts/releases/ua-major-i00-v1/` contains `model.joblib`, `manifest.json` and
`feature_schema.json`. Startup checks runtime/source/config/component hashes, fitted state/layout
and positive-class mapping. The [compatibility ledger](artifacts/compatibility_rebinding.a20.json)
documents a parser correction: model/schema bytes remained unchanged, while manifests bind the
corrected parser. The [artifact guide](docs/release_artifact.md) explains these checks and why
joblib requires a trusted source: hashes neither authenticate publishers nor make untrusted
deserialization safe.

With the Linux/WSL workflow, the full-version reference remains an explicit choice, never
an automatic fallback:

```sh
make run MODEL_DIR=artifacts EXPECTED_RECORD_COUNT=4430
make artifact-check
```

<a id="performance-and-verification-evidence"></a>

## Reliability and Performance

Expected missingness alone stays clean. Recoverable damage receives a genuine score when
usable information survives; unrecoverable identity or substantive-information failures emit
an empty score. Model/system errors remain fatal. All eight supplied anomalies scored:
two each of missing timestamp, truncated JSON, malformed handshake and malformed retry.
An offline checker compares output identity, order, status and scores with batch inference.
[Quality checks](reports/quality/review.md) cover parser recovery, both releases and the
538-test suite; [13 serving fault/signal cases](reports/phase5/release/review.md) and
[integration checks](reports/final_integration/review.md) cover failure and optional replay behavior.

Profiling showed that preparing inputs cost much more than calling Logistic Regression.
Removing repeated validation and building numeric columns together preserved all value and
joint sensor/permission checks, transforms, predictions, rejections and fitted state. Component
timings guided optimization; the application benchmark measured its effect. Their speedup
percentages have different boundaries and cannot be added.

The benchmark replayed 4,430 rows with three measured runs per release and 128-row warm-ups,
one CPU, single BLAS/OpenMP threads, queue capacity 64 and unthrottled arrival, on an AMD
Ryzen7 8845H in the same pinned image. Mean per-run inference P95 was **41.96ms**, compared
with **2.484s** end-to-end, which includes enqueue blocking and queue waiting. Independent
P95 values are not additive. Throughput excludes startup/summary; resource CPU includes them.
Quantiles use all observations; run SD is descriptive, not a confidence interval.

![Recorded controlled throughput and queueing latency](reports/presentation/figures/serving_tradeoffs.png)

The 2.540× comparison includes representation and implementation differences, rather than
one isolated optimization. These host-specific measurements are not a production SLA.
The [benchmark report](reports/phase5/release/benchmark.md) details CPU/memory, distributions
and queue sensitivity; [Notebook 05](notebooks/05_reliability_and_performance.ipynb) explains the decisions.

Application exits distinguish complete/all-scored (0), fatal failure (1), invalid configuration
(2), complete with failed records (3) and interruption before completion (130). GNU Make wraps
nonzero recipe exits as 2; consult the summary or direct CLI for the application code.
Checks include filesystem faults, queue saturation, concurrent failures, first-root preservation,
real SIGINT/SIGTERM and container cleanup.

<a id="reliability-performance-engineering-and-limitations"></a>

## Limitations and Future Work

**Data and evaluation.** The small number of positive-heavy accounts limits independent
support. Repeated use of development folds adds selection bias; there is no untouched labeled
test, temporal test or measured stream accuracy. UA major may still encode account-specific
associations, and unfamiliar-account performance may be materially lower. More varied labeled
accounts and an untouched evaluation would provide stronger evidence before further model tuning.

**Implementation scope.** Cancellation is cooperative for native calls/external I/O. Flush
does not provide fsync, durability or exactly-once delivery; restart has no checkpoint/resume.
Identity memory grows with unique IDs, so a bounded queue does not make an infinite-stream
application constant-memory. Scores remain uncalibrated, with no deployment threshold.

**Future engineering.** At 100× volume, workload measurement should precede batching or parallel
workers, a durable broker, checkpoints and an idempotent sink, each with new ordering/parity
tests. Production use would also need authenticated artifact delivery, access controls,
monitoring/alerts, drift and label feedback, and recovery procedures. These are possible
extensions of the prototype, not implemented capabilities.

<a id="artifacts-walkthroughs-and-repository-map"></a>

## Repository Guide

Supporting code, checks and evidence are organized as follows:

| Directory | Purpose |
|---|---|
| `src/fraud_pipeline/` | Shared extraction/inference, strict loaders and streaming |
| `verification/`, `tests/` | Independent reference checks and synthetic regression |
| `configs/`, `artifacts/` | Versioned contracts and pretrained releases |
| `experiments/`, `analysis/` | Historical research and notebook generation |
| `reports/` | Aggregate evidence; individual private predictions are excluded |

The following developer commands use the Linux/WSL + Make workflow. Its pinned experiment
environment reproduces walkthroughs and tests without private CSVs, private fold indices
or new classifier fits:

```sh
make dev-build
make release-test
make walkthrough-notebooks
```

<a id="reproduce-the-data-research"></a>

The [developer guide](docs/development.md) separates historical research reproduction from inference.
Individual scores remain local unless requested through a private channel.

## Optional Investigation Tools

The following optional commands use Linux/WSL + Make. Exact Logistic Regression explanations
can be generated after provisioning the stream:

```sh
make explain RECORD_INDEX=1 OUTPUT_ROOT=../private-explanation
# Entirely fictional monitoring demonstration; no supplied data required:
make monitoring-demo
```

Explanations reconstruct the fitted logit; they are not causal evidence. Novelty, recurring
source signatures, distribution monitoring and NumPy/context reuse remain opt-in experiments,
disabled in default scoring. Both novelty methods missed the numeric-shift objective, and
standalone NumPy missed its performance target. Behavioral history remains feasibility work.
The [extension guide](docs/phase7_extensions.md) covers trusted private-profile packaging and
commands; [Notebook 06](notebooks/06_intelligent_monitoring_and_extensions.ipynb) preserves the
positive and negative results. Unfamiliarity, change and recurrence are investigation signals,
not confirmed fraud.
