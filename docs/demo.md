# Interview Terminal Demonstration

These dashboards and launchers are a post-submission presentation enhancement. The original
submitted solution is preserved at the [`assignment-submission` tag](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline/tree/assignment-submission).
The fitted models, evaluation results, default scoring behavior and existing CSV/JSONL
contracts are unchanged. Monitoring and explanations remain explicitly opt-in.

Use Docker Desktop with Linux containers on Windows, or a Linux/WSL Docker engine. The
launcher uses the existing pinned Linux amd64 / Python 3.12.16 serving target and committed
`ua-major-i00-v1` model. Host Python, new dependencies, services and retraining are unnecessary.
Run from this checkout. The accepted default serving path stays separate and unchanged.

## Fresh checkout

With Git and Docker's Linux engine running:

```sh
git clone https://github.com/TrucmaiUS/fraud-detection-ml-pipeline.git
cd fraud-detection-ml-pipeline
```

Windows PowerShell or Command Prompt:

```powershell
.\demo synthetic
.\demo explain -Synthetic
.\demo inspect
```

Linux/WSL:

```sh
./demo synthetic
./demo explain --synthetic
./demo inspect
```

The menu (`demo` / `./demo`) offers the synthetic monitoring workflow as option3.
Actual means the supplied assignment stream, itself generated synthetically; it does not
mean production telemetry. Option1 additionally needs a trusted private reference. Option2
uses supplied input by default; the explicit synthetic flag above needs no private input.
Option4 reads results saved by prior invocations in this checkout and performs no inference.
An empty checkout has no previous results until its first run completes. Option5 exits.

If `demo` is missing in an older checkout, run `git pull --ff-only` from that repository's
root. First use builds the pinned image automatically; cached compatible images reuse
the current read-only checkout source. Review the private setup below for actual modes.

## Start here

```powershell
.\demo
```

Choose **1 Actual Stream Monitoring**, **2 Multi-session Explainability**,
**3 Synthetic Monitoring Demo**, **4 Inspect Previous Results**, or **5 Exit**.
Enter `b` in a dashboard to return to the menu. Each command is followed by Enter.
The menu and record navigation share one Docker invocation; switching records never reloads
the model or restarts Docker. The completed dashboard stays visible while you discuss it.

| PowerShell / Command Prompt | Linux / WSL | Purpose |
|---|---|---|
| `.\demo synthetic` | `./demo synthetic` | Fictional monitoring reference and 265 fictional records |
| `.\demo monitoring` | `./demo monitoring` | Actual supplied stream with a trusted compatible private reference |
| `.\demo explain` | `./demo explain` | Representative score positions from the available input |
| `.\demo explain 1,5,10` | `./demo explain 1,5,10` | Explicit logical record indices |
| `.\demo explain 1-8` | `./demo explain 1-8` | Inclusive range; at most 64 selected records |
| `.\demo inspect` | `./demo inspect` | Inspect saved results, including earlier observations and checks |

First use builds `fraud-pipeline-serving:a24` if absent. Later invocations reuse it. Source
and configuration are mounted read-only from this checkout; image OS/architecture and exact
model runtime dependencies are checked. The original strict model loader still validates
artifacts before scoring. A runtime mismatch requires rebuilding the existing serving target,
not changing pins or model manifests. Original `scripts/terminal.ps1`, Make, Docker CMD and
machine-readable commands remain available.

## Private configuration

For actual input, place the supplied unchanged file at `data/stream_sessions.csv`, or set
`input_file` below. Training data is unnecessary. Actual explanations and monitoring results
are private, even though the source dataset was generated synthetically.

Windows reads ignored `.demo.local.json` in the repository root. Configure the reference
directory and **trusted** pins from an approved packaging result. This is an editable example;
replace the uppercase values before using actual monitoring:

Copy [.demo.local.json.example](../.demo.local.json.example) to `.demo.local.json` on Windows,
or [.demo.local.env.example](../.demo.local.env.example) to `.demo.local.env` on Linux/WSL.
The examples use ignored `.local/monitoring-reference`; provision the trusted compatible
profile there or set its private path. Use trusted packaging evidence for both pins.
The public repository includes neither the supplied input nor private reference payloads.

```json
{
  "profile_dir": "REPLACE_WITH_TRUSTED_PROFILE_DIRECTORY",
  "profile_manifest_sha256": "REPLACE_WITH_TRUSTED_MANIFEST_SHA256",
  "reference_id": "REPLACE_WITH_EXPECTED_REFERENCE_ID"
}
```

Optional string keys are `input_file`, `model_dir`, `output_root` and `image`. Defaults are
repository-relative `data/stream_sessions.csv`, `artifacts/releases/ua-major-i00-v1`, `outputs`
and image `fraud-pipeline-serving:a24`. Relative paths resolve against the repository even
when the launcher is invoked from another directory. Paths containing spaces are supported.
`model_dir` may relocate the same verified U01 release; the original commands support the
preserved A12 artifact separately.

Linux/WSL reads ignored `.demo.local.env` with **LF** line endings and shell-quoted values:

```sh
DEMO_PROFILE_DIR='REPLACE_WITH_TRUSTED_LINUX_PROFILE_DIRECTORY'
DEMO_PROFILE_MANIFEST_SHA256='REPLACE_WITH_TRUSTED_MANIFEST_SHA256'
DEMO_REFERENCE_ID='REPLACE_WITH_EXPECTED_REFERENCE_ID'
```

Optional variables are `DEMO_INPUT_FILE`, `DEMO_MODEL_DIR`, `DEMO_OUTPUT_ROOT`, `DEMO_IMAGE`.
Use WSL `/mnt/...` paths, rather than Windows drive syntax. This is a trusted local shell
configuration, not a file to source from an unknown sender.

Actual mode requires `private_training_reference`; synthetic profiles cannot stand in for it.
Missing input, incorrect pins, altered bytes or incompatible bindings fail explicitly. There
is no automatic repair or synthetic fallback. If an accepted legacy profile is incompatible,
use the existing explicit offline `verification.package_monitoring_profile` workflow in the
[extension guide](phase7_extensions.md#opt-in-application-and-failure-boundary). It validates
trusted origin bytes and fitted support, copies the identical payload and creates a new
compatible wrapper. Do not edit a manifest to force acceptance. New trusted pins belong
only in ignored local configuration. Checksums do not make unknown pickle content safe.

## Monitoring walkthrough

The overview separates **primary delivery counters**, **individual novelty -> recurrence**,
and **population distribution checks**. Blue/cyan denotes analysis, amber denotes advisory
signals, green denotes verified completion and red denotes execution/presentation failures.
Synthetic intentionally failed records are explicit input outcomes, not model predictions.
Risk panels additionally use green/yellow/orange/red for the explicitly labelled display bands.

### Live risk and final summary

Risk scores are displayed **out of 100**, with two decimal places. A positive value below
0.01 display points appears as `<0.01`; a sub-100 value that would round to 100 appears as
`>99.99`. The maximum uses four decimal places, with corresponding `<0.0001` / `>99.9999`
endpoint guards. An absent score is `N/A`. The original ledger and full explanation JSON
retain the unchanged raw 0–1 values and precision.

| Display band | Raw-score comparison | Display range | Color |
|---|---|---|---|
| LOW | `0 <= raw < 0.2` | `[0,20)` | Green |
| MEDIUM | `0.2 <= raw < 0.5` | `[20,50)` | Yellow |
| ELEVATED | `0.5 <= raw <= 0.8` | `[50,80]` | Orange |
| HIGH | `0.8 < raw <= 1` | `(80,100]` | Red |

Bands use the **unrounded raw score**, so a displayed 20.00 can still belong to LOW.
These illustrative visualization bands are not validated production decision thresholds.
Scores are uncalibrated ranking outputs; HIGH counts do not count confirmed fraud.
Input quality is independent: a HIGH RISK session can be CLEAN or RECOVERED.

During replay, Risk Monitoring shows genuine scored sessions, HIGH count/rate, running
maximum and the four-band distribution. The rate denominator excludes failed unscored
records. Latest complete ledger rows can lead periodic pipeline counter snapshots during
live replay; both reconcile at completion. Larger terminals also show the most recent HIGH observation. After replay, the
initial view becomes **Final Risk Summary**, including Top 5 HIGH sessions ordered by raw
score descending, with lower record index breaking ties. It remains on the normal screen
after exit. Short terminals retain the full summary in scrollback rather than clipping it.

The presentation process reads newly appended ledger bytes once, independently of inference.
Aggregation retains four counters, a running maximum, five top rows and three recent HIGH
rows; display IDs are sanitized and capped at 128 characters. Record reads are bounded to
64 KiB. Capture errors mark presentation incomplete after the worker finishes, without
stopping that worker. No raw score, output order, recovery rule or ledger field is changed.
Saved-result inspection makes one forward pass through the retained ledger and loads no model.

![Synthetic final risk summary; all values derive from its genuine scores](../reports/presentation/figures/risk_summary_synthetic.png)

| Control | What it shows |
|---|---|
| `v` | Risk summary with distribution and Top 5 HIGH sessions |
| `o` | Unified overview |
| `n` / `p` | Next / previous high-novelty observation, wrapping at the ends |
| `row 123` | Any captured observation, including non-high novelty and failed inputs |
| `r` | Support accumulation: first three observations per signature, plus recurring totals |
| `w` | Next emitted warning check; wraps after the final check |
| `check 2` | A specific population check, including candidate-only checks |
| `b` / `q` | Back to menu / leave a directly launched dashboard |

Robust Group Distance applies feature deviations, means within six source groups, then an
equal mean across groups. The upper-tail rank is `(1 + count(calibration >= score))/(n + 1)`;
ties are conservative. Rank <=1% marks high novelty. The displayed high-novelty rate uses
**observations actually evaluated for novelty**, not received or finalized rows. Dominant-driver
bars count only high-novelty observations. Risk and novelty in detail refer to the same
logical record; a primary CSV join separately verifies that row's actual delivery.

High-novelty observations enter a bounded 256-observation history. Matching dominant-group
signatures become recurring only with at least three sessions and two distinct accounts.
Support is shown at observation time; earlier observations are not retroactively relabeled.
Novelty/recurrence panels display no account IDs, session IDs or lookup digests. The separate
risk summary reads session IDs from the primary ledger; actual captures must stay private.
Coarse repeated signatures
are investigation support, not validated fraud clusters.

Distribution monitoring is a separate population view: window 512, eligible minimum 128,
stride 128, two consecutive candidate checks and a four-check cooldown per condition.
The overview counts checks with emitted warnings, not the number of warned features.
Inspection shows observed metrics and the relevant fixed threshold, distinguishing candidate
conditions from emitted conditions. A reference distribution change does not establish concept
drift or predictive degradation. The synthetic demo illustrates functionality, not detection accuracy.

![Synthetic monitoring captured from a genuine PowerShell ConPTY run](../reports/presentation/figures/risk_monitoring_synthetic.png)

[Support accumulation capture](../reports/presentation/figures/a24_recurrence.png) ·
[Population warning capture](../reports/presentation/figures/a24_distribution.png)

## Explainability walkthrough

`n` / `p` changes the selected record; `row INDEX` selects one of the requested records.
The table follows the selection and displays several records together. Larger selections
use a sliding overview of up to five records while retaining all selected results in JSON.
Selection is capped at 64 records to keep the browser bounded and usable.

Representative selection scores eligible observations in bounded batches of 128, loads the
model once, and chooses the minimum, lower median and maximum score. Equal scores use the
lowest record index; duplicate representatives collapse. Failed rows cannot be representatives.
These are relative positions within this input, with no classification thresholds or confirmed
fraud labels implied by representative selection. Display bands above are a separate illustrative
view. Only selected outcomes are revisited for attribution; existing representative
scores are reused, and only those selected vectors are retained. The finite selection pass
holds O(n) score/index pairs and the unchanged identity policy retains O(unique IDs).

The six signed group bars use **SUM** of coordinate contributions in logit space. Top positive
and negative terms distinguish `V:` numeric transformed values, `M:` missing indicators and
`C:` categorical one-hot coordinates. Intercept + all 141 contributions reconstructs the logit;
sigmoid(logit) reconstructs the genuine fitted-model score with `rtol=atol=1e-12`.
The complete JSON retains all coordinates and full precision. Failed selected inputs display
no score or reconstruction. Rounded captions are for reading; verification uses full precision.
The table and selected detail share the same 0–100 formatter and raw-score display bands;
novelty ranks and group deviations retain their own units. Reconstruction is verified in raw
logit/score space before the display is scaled and rounded. No scientific notation is needed
to read the terminal risk values; full-precision machine interfaces remain available.

**Exact fitted-model attribution in logit space, not causal explanation.**
**Clean indicates input quality, not legitimacy.** Novelty group deviations are different
quantities from classifier group contributions. Scores are uncalibrated ranking outputs.

![Synthetic multi-session explanations captured from a genuine PowerShell ConPTY run](../reports/presentation/figures/risk_explain_synthetic.png)

For an explanation presentation without private input, use `.\demo explain -Synthetic` on Windows
or `./demo explain --synthetic` on Linux/WSL. These fictional recombinations use published
marginal medians, as in Notebook 06, with deliberate variations. They are not real sessions,
jointly typical examples, labeled predictions or evidence of detection performance.

## Output and terminal behavior

Each new demonstration owns a fresh ignored `outputs/demo-.../` directory. `presentation.json`
records worker exit, completion, interruption, cleanup and presentation errors. Monitoring
retains unchanged `run/scores.csv`, `summary.json`, `extensions.jsonl`, `extensions_summary.json`,
plus separate `observations.jsonl` containing presentation-only diagnostics. Explanations
retain `explanations.json`. Raw worker stdout/stderr are separate files. Actual files must
stay private; public captures use fictional inputs only.

Use `demo inspect` to read these files through the existing two dashboards; no inference or
reference loading is required. The catalog uses `n` / `p` to page through older results;
completed captures precede partial runs. A completed run is shown only after persisted summaries,
accounting and optional-reference checks succeed and presentation status is saved. Advisory
observations precede primary flush and do not independently assert finalized delivery.
The synthetic worker's expected inner exit 3 is retained; the completed presentation exits 0.
Interrupted incomplete runs exit 130; execution/presentation/configuration failures are nonzero.

Prefer approximately **110 columns x 38 rows**. Compact mode omits large digits in shorter
windows. Narrow terminals use plain output and scrollback, preserving meaningful fields.
Explainability also condenses its captions in wide windows below36rows. If a frame still
exceeds the viewport, it uses normal scrollback while preserving supported colors and
Unicode artwork. ASCII mode translates borders/bars to `+`, `-`, `|`, `#` and `=`.
The browser refreshes its dimensions from the current terminal after evidence preparation
and when navigating, so a resized window does not retain stale launch-time dimensions.
`NO_COLOR`, redirected output, a dumb terminal or `-Plain` (Windows) / `--plain` (Linux)
disable live ANSI output. `-Ascii` / `--ascii` selects ASCII bars/borders; unsupported Unicode
also falls back. Noninteractive direct commands print a final dashboard and exit.
Ctrl+C requests the original graceful drain; the parent forwards signals and bounds worker
cleanup, while the Windows launcher stops only its own container if attachment is cancelled.
Navigation occurs after capture; it never pauses the inference worker. Files grow with the run;
live state uses fixed-size counters and recent-event buffers. Flush is not crash durability.

Synthetic process verification is `make presentation-smoke`; it checks actual subprocesses,
default CSV byte parity, observation joins, exact reconstruction, saved-result inspection,
plain output and real SIGINT cleanup. [Retained local verification](../reports/presentation/risk_visualization_verification.json)
records executed checks and capture provenance. PNGs render unmodified actual ConPTY VT streams;
they are terminal execution captures, not native-window screenshots or UI mockups.
