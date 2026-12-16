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

![Live scoring dashboard with actual progress, recovered inputs, pipeline counters and output delivery](reports/presentation/figures/terminal_live.png)

*Operational status from a genuine replay, with recovered inputs visible. Its observed
processing rate does not replace the controlled benchmark.*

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
| Interview demonstration | [Interactive Demo](#interactive-demo): monitoring, multi-session explanations and saved-result inspection |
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
| Selected model: grouped development CV | **AP 0.913267 · ROC-AUC 0.986007 · Recall@FPR≤1% 0.873567** | Held-out development accounts after repeated selection; low-FPR recall is diagnostic, not a deployment threshold |
| Supplied stream replay | 4,430 scores: 4,422 clean, 8 recovered, 0 failed | Coverage and recovery, not predictive accuracy |
| Matched application benchmark | 31.048 scored/s versus 12.221 for the reference; 2.540× | Complete applications on the recorded single-host workload |
| Streaming–batch parity | Largest recorded score difference 1.11e-15; rtol=atol=1e-12 | Delivery agrees with offline inference from the same fitted model |

**Primary uncertainty:** six accounts contain 583 of the 646 positives. Holding out accounts
prevents direct sharing, but sparse support outside those six and repeated development leave
performance on unfamiliar accounts uncertain. The detailed evaluation below preserves that limitation.

## Interactive Demo

> The interactive dashboards and demo launchers were added after the original submission
> to support interview demonstrations. The submitted version is preserved under the
> [`assignment-submission` tag](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline/tree/assignment-submission).
> Model artifacts, evaluation results, prediction behavior and existing output contracts remain unchanged.

### Monitoring Dashboard

Three complementary views show **group-balanced novelty**, **recurring patterns supported
by matching sessions and distinct accounts**, and **population-level monitoring warnings**.
Novelty measures unfamiliarity relative to a reference, separately from fraud risk. Monitoring
is advisory, remains opt-in and does not modify the classifier's risk scores.
Live risk monitoring and a persistent final summary show the genuine-score distribution,
maximum and Top 5 HIGH sessions. Scores display out of 100; color bands are illustrative,
not validated decision thresholds or calibrated fraud probabilities.

![Synthetic Monitoring Dashboard with novelty, recurring support and population warnings](reports/presentation/figures/risk_monitoring_synthetic.png)

### Explainability Dashboard

Compare multiple sessions and switch records without restarting Docker. Signed feature-group
sums show which fitted terms increase or decrease the logit and therefore the risk score.
The dashboard verifies `intercept + contributions = logit` and `sigmoid(logit) = risk score`.
This is exact fitted-model attribution, not causal explanation. Clean describes input quality,
not legitimacy.
The same display formatter and risk bands are used across the terminal views; raw scores and
full-precision reconstruction remain unchanged.

![Synthetic multi-session comparison with signed group contributions and exact reconstruction](reports/presentation/figures/risk_explain_synthetic.png)

*Both images are genuine terminal captures using fictional inputs. They demonstrate the
interface and arithmetic, not real-world detection accuracy.*

### Demo quick start

With Docker running, use these commands from the repository root. The first invocation
builds the pinned serving image if needed; subsequent invocations reuse it. No host Python
or retraining is required.

Start from a fresh clone (or update an existing clone with `git pull --ff-only`):

```sh
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
```

For an immediate run without private files, use `.\demo synthetic` on Windows or
`./demo synthetic` on Linux/WSL. Open `.\demo` / `./demo` for the menu and choose **3**.
Fictional explanations use `.\demo explain -Synthetic` / `./demo explain --synthetic`.

| Windows PowerShell / Command Prompt | Linux / WSL | Action |
|---|---|---|
| `.\demo` | `./demo` | Open the interactive menu |
| `.\demo synthetic` | `./demo synthetic` | Monitoring with fictional data; no private resources |
| `.\demo monitoring` | `./demo monitoring` | Supplied stream and a trusted compatible private reference |
| `.\demo explain` | `./demo explain` | Input-relative low, middle and high score positions |
| `.\demo explain 1,5,10` | `./demo explain 1,5,10` | Compare selected logical records |
| `.\demo inspect` | `./demo inspect` | Browse saved results without replaying inference |

The public synthetic workflow works from a clean checkout. For fictional explanations use
`.\demo explain -Synthetic` or `./demo explain --synthetic`. Actual-data commands require the
supplied stream; monitoring additionally requires private reference configuration and trusted
pins. No synthetic data is silently substituted. See [demo setup, controls and walkthroughs](docs/demo.md)
for these prerequisites and the local configuration examples. Inspect Previous Results reads
only runs created in that checkout. The original verification, streaming and Make workflows remain below.

<a id="how-to-run--quick-start"></a>

## Quick Start

The human-friendly terminal is the recommended first run. It presents actual verification,
recovery and output-delivery results from the pretrained model inside Docker. The observer
remains opt-in: the original CLI, Docker CMD and structured JSON interfaces are unchanged.
[Developer and automation alternatives](#developer-and-automation-workflows) remain available.

Choose Windows PowerShell or Linux/WSL and follow the steps in order. Stop and resolve an
error before continuing. No training data, retraining or host Python is needed.

### Step 1 — Environment Setup

The application runs inside a **Linux x86-64 / Python 3.12.16** container with a digest-pinned
base and exact dependencies. Choose either host workflow below; Python and ML dependencies
remain inside the same image.

#### Verified Execution Environments

| Environment / Verification               | Status   |
| ---------------------------------------- | -------- |
| Windows PowerShell 5.1 + Docker Desktop  | Verified |
| PowerShell 7 on Windows + Docker Desktop | Verified |
| Ubuntu (WSL 2) + Docker + Makefile       | Verified |
| Linux x86-64 container (Python 3.12.16)  | Verified |
| Fresh Git checkout into a new directory  | Verified |
| Docker build without cached layers       | Verified |

The original submitted implementation passed these checks. Its serving image, built with
`--no-cache --pull` also passed artifact validation and the public synthetic demo.
Retained full-replay checks produced **4,430 genuine scores: 4,422 clean, 8 recovered,
0 rejected and 0 unfinished**. Record identity, order, statuses, issue codes and full-precision
scores matched the retained verified output exactly; the largest recorded streaming–batch
score difference was **1.11e-15** (`rtol=atol=1e-12`).

All local execution checks ran on the **same physical Windows host**, including Ubuntu under
WSL 2. They verify Linux containers hosted on Windows, rather than native Windows Python or
independent physical-machine full-replay reproduction.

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

Start in the directory where you want to keep the project. After changing directory, run
all later commands from the repository root. Internet access is needed for the first build.

**Windows PowerShell:**

```powershell
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
Set-Location fraud-detection-ml-pipeline
docker build --platform linux/amd64 --target serving -t fraud-pipeline-serving:a22 .
```

**Linux / WSL:**

```sh
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
docker build --platform linux/amd64 --target serving -t fraud-pipeline-serving:a22 .
```

The separate tag matches the terminal launchers and uses the same serving target and pins.
A cache-free rebuild can add `--no-cache --pull` to `docker build`.

<a id="step-3--choose-an-execution-mode"></a>

### Step 3 — Verify the Pretrained Artifact

**Windows PowerShell:**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/terminal.ps1 check
```

**Linux / WSL:**

```sh
sh scripts/terminal.sh check
```

Expect six established checks and final **PASS / ARTIFACT VERIFIED**, with exit 0: runtime
compatibility, integrity, feature dimensions, inference parity, fitted-state preservation
and dependency isolation. Synthetic checks do not replace full replay. `powershell` invokes
Windows PowerShell 5.1; substitute `pwsh` to use an installed PowerShell 7. Execution-policy
bypass applies only to that process, not the machine's policy.

<a id="option-a--public-synthetic-demo"></a>

### Step 4 — Run the Public Synthetic Demo

This first demonstration needs no private input. It deliberately exercises **nine fictional
sessions: one clean, four recovered and four rejected**.

**Windows PowerShell:**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/terminal.ps1 demo
```

**Linux / WSL:**

```sh
sh scripts/terminal.sh demo
```

![Actual synthetic demonstration with nine named cases, five genuine scores, four intentional rejections and a verified PASS](reports/presentation/figures/terminal_demo.png)

*The rejected cases intentionally exercise unusable data or identities. Their `failed`
processing status is not a system crash; no fabricated score is assigned.*

The inner pipeline exits **3** because it completed with rejected records. The original demo
verifier and observer exit **0** after the expected assertions and diagnostic persistence pass.
Unexpected execution or presentation failure produces a nonzero result and a clear failure
message. Original JSON retains full score precision and issue codes. These fictional cases
demonstrate handling and delivery, not predictive accuracy.

<a id="option-b--full-stream-replay"></a>

### Step 5 — Prepare the Input and Run Full Replay

This mode requires the supplied `stream_sessions.csv`, which is not redistributed. The
training file, `sessions_train.csv`, is **not required**; the pretrained model is included.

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

**5. Run the replay.** Both commands read the file just placed at `data/stream_sessions.csv`.

**Windows PowerShell:**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/terminal.ps1 run -ExpectedRecordCount 4430
```

**Linux / WSL:**

```sh
sh scripts/terminal.sh run --expected-record-count 4430
```

`UNFINISHED` means accepted minus finalized, including in-flight work; it is not queue occupancy.
Ctrl+C requests graceful drain and reports interruption if replay is incomplete. Use at least
80 columns × 22 rows for the live dashboard; smaller or redirected output uses readable plain
text. [Terminal controls and definitions](docs/terminal.md) cover snapshot age, observed rate,
colors and optional overrides.

<a id="step-4--expected-output"></a>

### Step 6 — Expected Results and Output Inspection

Successful full replay reports **4,430 genuine scores, 4,422 clean, 8 recovered, 0 rejected,
0 unfinished**, child exit 0 and observer exit 0. EOF, the saved summary and observer
diagnostics must confirm completion; a 100% bar alone is insufficient.

![Actual completed full replay with 4430 scores, 4422 clean, 8 recovered, no rejected or unfinished records and both exits zero](reports/presentation/figures/terminal_complete.png)

*Completed execution with closed scores, saved summary and diagnostics. Paths are neutral
and relative to the execution directory; individual private predictions are not shown.*

Each command creates `outputs/terminal-.../` by default. Full replay stores:

| File | Contents |
|---|---|
| `run/scores.csv` | Original full-precision terminal ledger, written and flushed incrementally |
| `run/summary.json` | Original counters, EOF/completion, artifact identity, timing and errors |
| `presentation.json` | Observer/child exit, diagnostic errors and cleanup state |
| `stdout.log`, `stderr.jsonl` | Unmodified child output; stderr may also include traceback text |

After full replay, list the score and summary files from the repository root:

```powershell
Get-ChildItem -Path '.\outputs\terminal-*\run\scores.csv', '.\outputs\terminal-*\run\summary.json'
```

```sh
ls outputs/terminal-*/run/scores.csv outputs/terminal-*/run/summary.json
```

Open the latest run's `summary.json` locally. Expect `exit_code: 0`,
`status: "complete_all_scored"`, `completion.eof: true` and the counts above. The unchanged
CSV schema is `record_index,session_id,risk_score,status,issue_codes`; failed rows have empty
scores. Identities and individual predictions must stay private. Files persist after container
removal. Restart creates a new run; no overwrite, append or checkpoint/resume is implied.

Check/demo retain original JSON and observer diagnostics too. The original synthetic verifier
deletes its temporary scoring CSV; its genuine scores remain in `stdout.log`. Neither demo
output nor completed replay establishes stream predictive accuracy.

<a id="standard-makefile-workflow"></a>

### Standard Makefile Workflow — Linux / WSL

The terminal remains the recommended human-friendly experience. For the standard Makefile
path, complete the [Linux/WSL prerequisites](#linux-host), then clone and enter the repository
as in [Step 2](#step-2--clone-and-build). Run these commands in order:

```sh
make build
make release-check
make demo
```

Expect a successful image build, artifact verification `PASS`, and demo `PASS` after its
intentional four rejections (inner exit 3, demo verifier exit 0). Next, complete the existing
[input preparation and file checks in Step 5](#option-b--full-stream-replay), then run:

```sh
make run EXPECTED_RECORD_COUNT=4430
```

Make uses `fraud-pipeline-serving:dev` and the original structured JSON workflow. Expect
4,430 scores, 4,422 clean, 8 recovered, 0 failed and application exit 0. Outputs are
`outputs/run-.../scores.csv` and `summary.json`; [Step 6](#step-4--expected-output) explains
the same completion fields and privacy precautions. Make wraps nonzero recipe exits as 2;
the application's summary retains its own exit code.

<a id="developer-and-automation-workflows"></a>

<details>
<summary>Developer and automation workflows: original CLI, JSON, Make and advanced input</summary>

The observer is optional. Original verification entrypoints, `fraud_pipeline.streaming`,
Docker CMD and Make targets remain unchanged. The visible [Makefile workflow](#standard-makefile-workflow)
above uses the original JSON commands; `make help` lists available targets.
For direct Windows Docker commands, external input, pacing and clearly marked editable copy
examples, use the [original JSON workflow reference](docs/terminal.md#original-json-workflow).
Input/model mounts and output protection remain in place. No UI is needed by automation.

</details>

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

### Validation Strategy

Validation holds out whole accounts to match the unfamiliar-account setting. Three fixed
StratifiedGroupKFold folds (shuffle, seed 42) fit preprocessing on training rows alone and
preserve validation rows at their natural prevalence. These are repeatedly used development
folds, not an untouched test set. Fold means are unweighted; sample SD describes variation,
not a confidence interval. The same frozen partitions support the comparisons below.

### Evaluation Metrics

| Metric | Why it is used | Interpretation and boundary |
|---|---|---|
| **Average Precision (AP), primary** | Positives are rare, so precision across positive retrieval levels matters more than correct classification of abundant negatives. | `sklearn.metrics.average_precision_score` weights precision by recall increments. It is not trapezoidal PR-AUC or precision at one threshold. Constant-score AP equals prevalence. |
| **ROC-AUC, secondary** | Complements AP with pairwise ranking discrimination over false-positive rates. | Measures whether positives rank above negatives, with half credit for ties. Strong ROC-AUC can coexist with weak rare-positive retrieval; it is not a calibrated fraud probability. |
| **Recall@FPR≤1%, diagnostic** | Tests positive coverage under a low false-positive constraint. | Empirical maximum recall at FPR≤1%, respecting whole score ties and an integer false-positive budget. Thresholds use held-out labels for diagnosis only; no deployment threshold is selected. |

With approximately **4.2% positives**, always predicting negative would achieve about **95.8%
accuracy while detecting none of the positives**. Accuracy alone would conceal this failure.
The 1% constraint is a diagnostic choice, not a claimed production requirement or SLA.

### Model Comparison

The initial fixed **I00/F01** comparison used no weighting/resampling and retained full-version
UA features (major/minor/patch). Every family used its documented train-only preprocessing;
these are end-to-end approach comparisons, not each algorithm's best possible result.

| Initial family / configuration | AP | ROC-AUC | Recall@FPR≤1% |
|---|---:|---:|---:|
| Dummy prior reference — M01/I00/F01 | 0.042040 | 0.500000 | 0.000000 |
| Logistic Regression — M02/I00/F01 | **0.894352** | **0.983979** | **0.838307** |
| Random Forest — M03/I00/F01 | 0.811787 | 0.964480 | 0.741406 |
| HistGradientBoosting — M04/I00/F01 | 0.837885 | 0.981005 | 0.807547 |
| MLP — M08/I00/F01 | 0.871397 | 0.978041 | 0.822830 |

![Initial fixed model-family comparison showing three development folds and unweighted AP and ROC-AUC means](reports/phase3/stage_a/comparison.png)

*Each point is a development fold; segments are means, not confidence intervals. This initial
family screen precedes the later representation and imbalance studies.*

LR led AP on all three initial folds, ahead of the next mean AP, MLP's 0.871397. It also
had the lowest recorded three-fold classifier-fit time among predictive candidates (0.234s;
preprocessing is a separate cost). I retained LR for the later controlled comparisons on
that evidence. The [initial family report](reports/phase3/stage_a/review.md) and
[Notebook 03](notebooks/03_model_training_and_evaluation.ipynb) retain configurations and fold results.

Later work was separate: [imbalance treatments, source ablations and same-model corruption](reports/phase3/continuation/review.md)
tested specific hypotheses; [UA representations and account-aware weights](reports/phase5/a14/review.md)
then refined the LR procedure. Those results are not new family-screening scores.

### Final Model Selection

I selected **unweighted major-only UA Logistic Regression, M02/U01/I00**, released as
`ua-major-i00-v1`. It retains meaningful client-version information while removing minor/patch
predictors and their masks; all four raw feature sources remain represented and validated.

Compared with the full-version UA LR reference, U01 improved AP on folds 2 and 3, including
the difficult second fold, and reduced descriptive AP SD from 0.062468 to 0.040781. It was
not uniformly better: fold 1 AP and its low-FPR recall declined slightly. Same-fitted
invalid-handshake stress AP improved from 0.782539 to 0.825239, but remained below U01's
clean-input AP. Recovery coverage therefore does not establish ranking robustness.

The choice considered those paired results, source coverage, serving cost, parity and fitted-state
checks rather than generic simplicity or the highest AP alone. The committed artifact is one
full-training fit of the selected procedure on 15,368 labeled rows, not a retained validation-fold
model. Serving performs no learning, resampling, calibration or threshold selection.

### Final Evaluation Results

**Selected development-fold means: AP 0.913267 · ROC-AUC 0.986007 · Recall@FPR≤1% 0.873567.**

| Configuration | AP | ROC-AUC | Recall@FPR≤1% |
|---|---:|---:|---:|
| Full-version UA LR reference — M02/F01/I00; `baseline-a12-v1` | 0.894352 | 0.983979 | 0.838307 |
| Selected major-only UA LR — M02/U01/I00; `ua-major-i00-v1` | **0.913267** | **0.986007** | **0.873567** |

The paired mean improvements are **+0.018915 AP**, **+0.002028 ROC-AUC** and **+3.526
percentage points of low-FPR recall** (83.8307% → 87.3567%). AP indicates stronger rare-positive
retrieval across recall levels; it does not mean 91.3% precision at a chosen threshold.
ROC-AUC indicates strong positive-versus-negative ranking. The recall diagnostic means an
average 87.36% of positives were covered at each fold's label-aware operating point within
its ≤1% false-positive budget; it is not a deployable threshold or a stream detection rate.

These values match the retained [paired representation results](reports/phase5/a14/results.json)
and [selected-release report](reports/phase5/release/review.md). They describe **development-fold
evaluation after repeated selection**, not independent test-set results, training accuracy
of the final artifact or accuracy on the unlabeled replay stream.

### Generalization Analysis

The selected model's mean AP outside the six dominant positive accounts is **0.187654**.
Its per-fold support makes the uncertainty more informative than that mean alone:

| Fold | Evaluated rows | Positives | Prevalence | Model AP | Constant-score AP |
|---|---:|---:|---:|---:|---:|
| 1 | 4,912 | 13 | 0.2647% | 0.370025 | 0.002647 |
| 2 | 4,851 | 20 | 0.4123% | 0.048065 | 0.004123 |
| 3 | 4,951 | 30 | 0.6059% | 0.144871 | 0.006059 |

Constant-score AP equals prevalence within each subset. AP therefore depends on population
composition as well as ranking; the overall-to-subgroup gap is not a pure generalization-loss
estimate. Above-reference AP does not establish reliable transfer: this is retrospective,
variation is large and only 63 positives remain. Summed fold/subgroup-diagnostic true positives
were 17/63 for U01 versus 18/63 for the full-version reference, despite higher mean subgroup AP.
Those subgroup thresholds also use labels and are not deployment thresholds.

Weighting results require a separate distinction. Inverse account-frequency treatments
redistributed **total training objective mass**, but did **not** reduce dominant-account
positive-class mass; it increased slightly. A separate tempered positive-account treatment
did reduce dominant positive-class concentration while preserving class totals, yet overall
AP fell to 0.862201 and corruption results worsened, so it was rejected. The
[account-weight evidence](reports/phase5/a14/review.md) and
[tempered-weight report](reports/phase5/a15a/review.md) preserve those negative findings.
Lower concentration alone is not evidence of better generalization.

My best available estimate for unseen accounts is the account-disjoint development evaluation,
read alongside the weaker, unstable outside-six results. I expect some ranking signal, but
aggregate AP, ROC-AUC and low-FPR recall may be materially lower when new accounts differ in
prevalence, telemetry or positive-pattern mix. I am least confident about the limited diversity
of positive accounts: only 63 positives lie outside the dominant six. These results do not
justify assuming unchanged aggregate performance on new accounts.

There is no untouched labeled test, temporal test or measured hidden-stream accuracy.
UA major may still carry account-specific associations. Recovery coverage likewise does not
guarantee ranking quality.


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

The recommended observer launches this unchanged CLI and reads authoritative events/results.
It is outside the producer–queue–worker data path; original JSON and CSV remain available.

The model is loaded once before accepting records. Existing failure behavior is:

| Condition | System behavior |
|---|---|
| Recoverable malformed input | Preserve usable fields, emit a genuine score with `recovered` status and issue codes, then continue. |
| Unusable records | Emit `failed` with no score and explicit issue codes, then continue; completed replay with such rejections exits 3. |
| Model loading failure | Reject startup before accepting records; report the error and return nonzero. |
| Slow consumers and backpressure | A full bounded queue blocks the producer cooperatively; records are not dropped to inflate throughput. |
| Interruption and graceful drain | Stop ingestion and drain accepted work when healthy; incomplete replay reports interruption (application exit 130). |
| Fatal inference or output errors | Abort unsafe work, retain partial counts and the first root cause, and return nonzero. Partial output is not successful completion. |

An empty queue alone cannot prove completion, because a final enqueue may still follow;
the worker checks again after producer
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
[Retained quality checks](reports/quality/review.md) cover parser recovery, both releases and the
historical 538-test suite; [13 serving fault/signal cases](reports/phase5/release/review.md) and
[integration checks](reports/final_integration/review.md) cover failure and optional replay behavior.
The final applicable regression suite, including terminal presentation tests, passed **569 tests**
with no failures or skips. This complements actual replay and terminal inspection rather than replacing them.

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
