# Baseline artifact lifecycle and reproducibility

> Historical guide for the full-UA reference artifact. Its gate/default statements describe that checkpoint.
> The current default, completed verification and later parser rebinding are documented in the
> [release guide](release_artifact.md) and [packaging evidence](../reports/phase6/review.md).
> Reproduce archived experiments from their recorded implementation commit in a separate checkout.

The approved release is `baseline-a12-v1`: LR M02 / I00 original distribution /
F01 full canonical schema / exact A9 preprocessing / effective A10 estimator settings.
See the [baseline report](../reports/phase3/baseline/review.md) for observed evidence,
selection trade-offs, the post-fit hash correction and the fit-timing limitation.

## Check the committed artifact without private data or training

Prerequisites: Git, POSIX shell, GNU Make, Docker Linux engine with amd64 support,
and internet for the pinned image build. Windows authoring uses WSL and Docker Desktop.
Run from the repository root:

```sh
make build
make artifact-check
```

Expected: `Artifact check PASS: baseline-a12-v1 ;5 genuine synthetic scores,4 ineligible rejected;no fitting or streaming`.
The serving target uses the approved Python 3.12.16 base digest and nine exact dependency
pins. If the already-built accepted image is available, the authoring check is:

```sh
make artifact-check SERVING_IMAGE=fraud-pipeline-serving:a11
```

No training CSV, stream CSV, private frozen assignments, experiment packages or retraining
is needed for this check. This verifies the artifact boundary. Phase 4 now provides `make run`; see the
[streaming guide](streaming.md). Neither target trains as a fallback.

## Reproduce training only when explicitly authorized

The developer entrypoint is `python -m experiments.final_baseline`. It requires the original
training CSV and retained private Phase 1 frozen S03 evidence. It checks source/order,
labels, eligibility, exact runtime, accepted implementation/schema/preprocessing/evaluation
fingerprints and effective LR parameters before fitting. It does not regenerate partitions.

Use new empty output/evidence directories to preserve the accepted baseline:

```sh
make dev-build
make artifact-test
make final-train INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 \
  MODEL_DIR=../reproduced-baseline-model \
  BASELINE_PRIVATE_DIR=../reproduced-baseline-private \
  BASELINE_REPORT_DIR=../reproduced-baseline-report
```

The target fits a fresh preprocessor on all 15,368 labeled rows, then exactly one fresh LR
classifier. The stream is not mounted. No CV re-execution, weighting/resampling,
calibration, threshold, tuning or in-sample generalization metric occurs. A private
one-fit journal is written before estimator.fit; an existing journal or release is an
explicit failure, never an automatic retry or overwrite. A fitted-state checkpoint
persists timing/convergence before later serialization checks.

Actual private-input verification is separate from fitting. It prepares 64 deterministic
training examples with their pre-serialization scores and the eight previously confirmed
damaged stream records, then evaluates the actual artifact in the inference-only image:

```sh
make baseline-prepare INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 \
  BASELINE_PRIVATE_DIR=../reproduced-baseline-private
make baseline-verify MODEL_DIR=../reproduced-baseline-model \
  BASELINE_PRIVATE_DIR=../reproduced-baseline-private \
  BASELINE_REPORT_DIR=../reproduced-baseline-report
```

`data/` must contain the unchanged supplied CSVs for this verification target. Original
data, frozen assignments, private workloads, raw scores and detailed logs are not public.
Retained Stage A–E public aggregates/fingerprints are required by preflight, but accepted
experiments are not rerun. The authoring release completed one fit; its initial command
failed after serialization on a stride-sensitive hash and verification resumed with
unchanged model bytes. The source now includes the tested representation-only correction;
there was no second classifier fit to obtain a clean command log or recover a timer.

## Startup and inference interface for Phase 4

Set `PYTHONPATH=src` in the pinned runtime. Load once before ingestion:

```python
from fraud_pipeline.artifacts import load_artifact
from fraud_pipeline.validation import IdentityPolicy, process_record

artifact = load_artifact("artifacts")
identity = IdentityPolicy()  # One policy per input dataset/replay.
# raw_record is a RawRecord supplied by the shared validation layer.
outcome = process_record(raw_record, identity)
if outcome.eligible:
    score = artifact.score_outcome(outcome)
# The streaming orchestrator accounts for ineligible outcomes without classifier calls.
```

The example describes the interface, not a running producer/queue/worker/sink. The
caller's dataset-level identity reservation and operational accounting are separate from
deterministic extraction. `predict_canonical(frame)` supports an already validated typed
69-column frame. `score_outcome` refuses ineligible records before the classifier.
Scores use fitted classes_ to select original label 1, are floating finite [0,1], and are
continuous ranking scores. They are not calibrated probabilities or thresholded decisions.

Required components are `model.joblib`, `manifest.json`, and `feature_schema.json`.
Startup checks manifest format, runtime/pins, implementation and schema versions,
component bytes/SHA-256, fitted state/layout/provenance, estimator parameters/dimensions,
binary classes/positive mapping and the probability interface. Missing/corrupt/incompatible
releases raise ArtifactLoadError before ingestion. Unexpected per-call score invariants
raise ScoreInvariantError. Neither path repairs, clips, fabricates a score or fits a model.
Inference transforms reuse fitted state and never learn vocabulary/statistics from inputs.

Load only a trusted release. Joblib deserialization can execute arbitrary code; checksums
do not authenticate a manifest or make an untrusted pickle safe. Artifact contents were
audited for the baseline, not certified safe for arbitrary replacement files.

Training/experiments, fitted artifact, loading, shared extraction, streaming orchestration and
output accounting remain separate. Replacement needs explicit model/config approval,
versioned metadata/fingerprint, reproducible refit, compatibility/regression/replay and
updated documentation. Preserve this baseline commit and evidence. No registry, plugin
framework or hot swapping is required. Comprehensive Phase 5/6 work and improvement experiments require
separate authorization.
