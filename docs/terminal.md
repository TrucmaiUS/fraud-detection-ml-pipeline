# Terminal Workflow Reference

For the unified monitoring and multi-session explanation menu, use [the interview demo guide](demo.md).
The original A22 observer and all low-level commands below remain available.
Its risk values share the [demo formatter, illustrative bands and final summary](demo.md#live-risk-and-final-summary).
Both terminal launchers prioritize the read-only checkout source when reusing a cached
compatible image, so the current presentation is used without rebuilding on every invocation.
Raw inference and original machine-readable outputs keep their existing contracts.

For environment preparation, cloning, image build, verification, demo and input placement,
follow the recommended [README Quick Start](../README.md#quick-start). This reference covers
controls, metric definitions, delivery/error semantics and the original JSON interfaces.
The presentation layer remains opt-in and uses the same pretrained model and pinned runtime.
No host Python, additional serving dependency or retraining is needed.

## Launcher options

Run from the repository root. Windows options include `-InputFile`, `-OutputRoot`, `-ModelDir`,
`-Image`, `-QueueCapacity`, `-ExpectedRecordCount`, `-ReplayRate` and `-Plain`. Paths may contain
spaces. `powershell` runs Windows PowerShell 5.1; `pwsh` selects an installed PowerShell 7.
`-ExecutionPolicy Bypass` affects that process only.

The Linux/WSL launcher accepts `INPUT_FILE`, `MODEL_DIR`, `OUTPUT_ROOT` and `SERVING_IMAGE`;
arguments after `check`, `demo` or `run` are passed to the observer. Both launchers default
to `fraud-pipeline-serving:a22`. For example, after provisioning the default input:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/terminal.ps1 run -ExpectedRecordCount 4430 -ReplayRate 20
```

```sh
sh scripts/terminal.sh run --expected-record-count 4430 --replay-rate 20
```

Pacing is optional; default replay is unthrottled. It changes arrival timing, not the model.
Terminal definitions below distinguish observed display rates from controlled benchmarks.

## Reading the dashboard

The interactive dashboard groups the model release and system state above a prominent progress
bar, three outcome cards, performance, pipeline activity, recent events and output delivery.
Green means successful processing, amber means recovery or expected rejection/interruption,
and red means an unexpected execution or presentation failure. Rejection is not a crash or a
fraud classification. Counter cards use large digits when space permits and compact values
in shorter windows. Empty recent events occupy one line; actual events use up to five rows
depending on the available height. It redraws at most four times per second.
Redirection, a dumb terminal, `NO_COLOR`, or a terminal smaller than 80 columns by 22 rows
selects plain output, with at most one progress update every five seconds and a final report.
The launchers forward the host's `NO_COLOR` preference. PowerShell `-Plain` also disables Docker TTY allocation. Resize before launching; the observer
uses the terminal size detected at startup.

| Display | Definition |
|---|---|
| Progress | Actual finalized records / caller-supplied expected count; unknown count is indeterminate. Reaching 100% still requires EOF and persisted-summary verification. |
| Received | Parsed input records, before enqueue success. |
| Accepted | Records successfully enqueued. |
| Scored | Genuine scores successfully written and flushed. |
| Finalized | Scored rows plus explicit failed rows written and flushed. |
| Clean / recovered / rejected | Original `clean`, `recovered`, `failed` processing statuses; no fraud/legitimate labels or decision threshold. |
| Accepted but unfinished | Accepted minus finalized, including in-flight work. This is not queue occupancy. |
| Observed rate | Last observed finalized counter divided by observer elapsed seconds since child launch, including startup and shutdown. Displayed as `finalized/s`; it is not the historical benchmark throughput. |
| Snapshot age | Time since the last authoritative counter event. The core emits progress after 100 finalized rows or a five-second check at record completion; slow/stalled inference can leave older snapshots. |

The observer keeps only the five most recent recovery/rejection/failure events. Counters use
core snapshots, then the persisted final summary; the display never extrapolates them from
elapsed time or issue events. During startup or before the first counter snapshot, counts are
shown as pending. No artificial execution delay is added.

## Outputs, errors and interruption

Each command creates a new `outputs/terminal-.../` directory by default. `/outputs` printed by
the container maps to the launcher's host `OutputRoot` / `OUTPUT_ROOT`. The launchers supply
this mapping so the dashboard displays the usable host directory. Without an explicit mapping,
direct module execution labels the container path instead of guessing a host location.

- `stdout.log` and `stderr.jsonl`: original child output, retained without rewriting. Raw
  stderr can include traceback text as well as JSON events. The demo JSON contains its exact
  synthetic scores and all issue codes; the original verifier removes its temporary CSV.
- `presentation.json`: observer status, original child exit, cleanup state and any presentation error.
- `run/scores.csv` and `run/summary.json`: unchanged scoring ledger and summary for replay.
  Check/demo do not produce a persistent replay ledger.

`scores.csv WRITING` means the score file is open and finalized rows have been flushed;
`CLOSED` means the final summary confirms output close. `summary.json SAVED` and diagnostics
availability are shown separately. Final completion is reported only after the original child
exits, its persisted summary passes reconciliation and observer diagnostics are persisted.
The demo and artifact final PASS are also printed after diagnostic persistence; a persistence
failure produces final FAIL while preserving the actual child result. The pre-summary
completion event alone cannot establish output delivery.
On the supplied stream, successful completion is 4,430 scores, 4,422 clean, 8 recovered,
zero rejected and zero unfinished records. Record identities, order, statuses, issue arrays
and score strings matched the retained verified ledger in the presentation full replay checks.

Original child exit meanings remain 0 (all scored), 3 (complete with rejected records),
1 (fatal), 2 (configuration) and 130 (interrupted before full completion). The demo's outer
verifier returns 0 after validating its expected inner 3. Presentation failure returns nonzero,
even if the pipeline itself returned 0; the separate child exit is retained for diagnosis.

Ctrl+C stops input and requests draining of accepted work. SIGINT and SIGTERM are forwarded
to the child process group. The PowerShell launcher also stops its own container if host
attachment is cancelled. After a signal or observer failure, the observer allows 30 seconds
for cooperative cleanup, then force-terminates the child group and reports failure. This
escalation can leave partial output; it does not turn the core's cooperative I/O cancellation
into a durability guarantee.

Raw child output goes directly to files, independently of terminal consumption. Terminal
writes have a one-second stall limit; a failed/stalled display cannot report successful
pipeline execution. Diagnostics still depend on writable storage. Flushing scores is not
fsync, power-loss durability or exactly-once delivery. Keep supplied inputs and replay
predictions private; do not publish generated session directories.

## Original JSON workflow

The original `fraud_pipeline.streaming`, `verification.release_artifact`,
`verification.synthetic_demo`, Docker CMD and Make targets are unchanged. Use these for
developer tools and automation. The observer is not part of this path.

### Windows PowerShell: direct Docker

After building the image and provisioning input through the README, initialize these real
repository-relative paths and run the original artifact verifier. This example reuses the
recommended image tag; set `$imageName` to `fraud-pipeline-serving:dev` if using a Make-built image.

```powershell
$projectRoot = (Get-Location).Path
$modelPath = (Resolve-Path -LiteralPath '.\artifacts\releases\ua-major-i00-v1').Path
$imageName = 'fraud-pipeline-serving:a22'

docker run --rm --platform linux/amd64 --cpus=1 `
  --mount "type=bind,source=$projectRoot,target=/code,readonly" `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  -e PYTHONPATH=/app/src:/code $imageName `
  python -m verification.release_artifact --model-dir /models --synthetic-only
```

Original synthetic demo (JSON; verifier exit 0 after expected inner exit 3):

```powershell
docker run --rm --platform linux/amd64 --cpus=1 `
  --mount "type=bind,source=$projectRoot,target=/code,readonly" `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  -e PYTHONPATH=/app/src:/code $imageName `
  python -m verification.synthetic_demo --model-dir /models
```

Original full replay, using the default provisioned input. Keep the output guard and
read-only mounts; inspect `$LASTEXITCODE` immediately after the command.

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

Raw replay writes `outputs/run-.../scores.csv` and `summary.json`; its JSONL events go to
stderr. This differs from observer sessions under `outputs/terminal-.../run/`.

### Linux / WSL: Make

Use the [README automation alternative](../README.md#developer-and-automation-workflows).
Make retains its original `fraud-pipeline-serving:dev` default and JSON-facing commands.
`make run MODEL_DIR=artifacts EXPECTED_RECORD_COUNT=4430` explicitly selects the preserved
full-version reference; there is no automatic model fallback. Make wraps nonzero recipe
exits as 2, so consult the original summary for the application's own status.

<details>
<summary>Advanced alternatives: command-line copying, external input and pacing</summary>

The examples in this section require editing. Replace every `REPLACE_WITH_ACTUAL_SOURCE`
path with the real source directory before running it; these are not ready-to-run paths.

**Command-line copying.** After creating `data/`, you may use one of these instead of
the file manager, then return to the README placement and existence checks:

```powershell
Copy-Item -LiteralPath 'C:\REPLACE_WITH_ACTUAL_SOURCE\stream_sessions.csv' -Destination '.\data\stream_sessions.csv' -ErrorAction Stop
```

```sh
cp "/REPLACE_WITH_ACTUAL_SOURCE/stream_sessions.csv" data/stream_sessions.csv
```

For a Windows source accessed through WSL, use its `/mnt/c/...` path instead of `C:\...`.

**External input.** To keep the CSV outside the repository, skip directory creation and
copying. In the raw Windows replay block above, replace only its first `$inputPath` assignment with
the following line, then run the rest of that raw block unchanged:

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


### Direct module and presentation checks

The optional presentation module is `python -m fraud_pipeline.terminal check|demo|run`
inside the serving container. Verification entrypoints require the repository's `verification/`
package mounted on `PYTHONPATH`, as the launchers already do. The original JSON interfaces
need no observer. No host Python is required for either Docker workflow.

Synthetic observer acceptance can run there with
`python -m verification.terminal_smoke --model-dir /models --evidence /outputs/new-smoke-dir`.
Choose a new evidence directory. These checks remain separate from historical performance
research; no presentation-overhead benchmark is claimed. The visual renderer uses standard
library ANSI styling only; no Rich package or new serving dependency is installed.
