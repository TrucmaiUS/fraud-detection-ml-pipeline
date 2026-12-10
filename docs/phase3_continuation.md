# Reproduce bounded Phase 3 B–E experiments

> Historical guide for the fixed class-treatment and source-ablation experiments. Its gate/default statements describe that checkpoint.
> The current default, completed verification and later parser rebinding are documented in the
> [release guide](release_artifact.md) and [packaging evidence](../reports/phase6/review.md).
> Reproduce archived experiments from their recorded implementation commit in a separate checkout.

The [aggregate review](../reports/phase3/continuation/review.md) records completed A11
experiments. This command set does not authorize additional runs, final refit or streaming
implementation. It never automatically regenerates frozen assignments or retrains Stage A.

Use the accepted Linux amd64/Python 3.12.16 Docker environment and exact dependency pins.
Prerequisites: Docker Linux engine, GNU Make and a POSIX shell (WSL on Windows).
Build environments with `make dev-build build`. No original data, intermediate bundles or
private frozen assignments are redistributed by this public repository.

Synthetic regression and A11 tests need no private inputs and fit no predictive estimator:

```sh
make continuation-test
```

Actual-data reproduction requires these **retained private inputs**:

- Original supplied `sessions_train.csv`, unchanged source/order.
- Phase 1 evidence directory containing `frozen/s03.v1.json` and `accounts.csv`.
- Accepted Stage A evidence root containing the `stage-a-*` run, its exact effective
  parameters, fifteen fitted fold bundles, predictions and reuse identities.
- A new private writable continuation evidence directory outside the repository.
- A new empty writable aggregate-output directory. Completed reports are never overwritten.

Set these paths once in a POSIX shell; values below are illustrative provisioning paths:

```sh
export INPUT_DIR=/path/to/supplied-data
export PRIVATE_DIR=/path/to/retained-phase1-evidence
export STAGE_A_EVIDENCE_DIR=/path/to/accepted-stage-a-evidence
export CONTINUATION_PRIVATE_DIR=/path/to/new-private-continuation-evidence
export CONTINUATION_REPORT_DIR=/path/to/new-empty-aggregate-output
mkdir -p "$CONTINUATION_PRIVATE_DIR" "$CONTINUATION_REPORT_DIR"

make continuation-train
make continuation-diagnostics
make continuation-serving
make continuation-isolated
make continuation-report
```

Targets pass one CPU quota and one BLAS/OpenMP thread, execute sequentially and preserve
the existing three S03 partitions. Model parameters remain exactly the Stage A settings.
`continuation-train` performs 18 I01–I03 fits and 30 I00 ablation fits (optional HGB guard
at 600 seconds), fitting preprocessing on original training rows before treatment.
Any retained-source eligibility loss stops the affected comparison for policy review.
Do not loosen verification or regenerate private state to bypass a failed binding.

`continuation-diagnostics` verifies retained checksums and prediction identities, fixes
at most one competitive extra treatment per family, evaluates the predefined account
groups using existing predictions, and re-extracts four raw-corruption scenarios with
unchanged fitted models. `continuation-serving` measures the declared finite raw-record
workload and writes a **private** workload for inference-only compatibility checks.
`continuation-isolated` loads those actual bundles in the serving image, without
imbalanced-learn/test/plot dependencies or training orchestration imports.
`continuation-report` uses aggregates only and performs no model operation.

The accepted authoring run used `fraud-pipeline-experiment:dev`; the isolated serving
build used `fraud-pipeline-serving:a11`. Override `SERVING_IMAGE` when reproducing that
tag, or use the default built by `make build`. Both serving and experiment targets
use the unchanged pinned Python base digest. Serving now includes the exact approved
pandas/dateutil/tzdata/cloudpickle inference closure; no dependency was upgraded.

Review outputs before any publication. Only aggregate JSON/figures/reports are public.
Raw predictions, row/account assignments, sampled source indices, weights, trusted
joblib bundles, private workloads and detailed logs remain outside the repository.
Both Vietnamese notebooks remain internal and ignored. These are intermediate fold
bundles; no final artifact or full T08/streaming closure is implied.
