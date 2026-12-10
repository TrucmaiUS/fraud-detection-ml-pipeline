# A14 targeted experiments and verification

> Historical guide for the bounded candidate comparison. Its gate/default statements describe that checkpoint.
> The current default, completed verification and later parser rebinding are documented in the
> [release guide](release_artifact.md) and [packaging evidence](../reports/phase6/review.md).
> Reproduce archived experiments from their recorded implementation commit in a separate checkout.

This package stops at model review. The default remains `baseline-a12-v1`, LR I00/F01. No candidate final refit/promotion or comprehensive selected-release stress/benchmark has been executed. Read the [decision report](../reports/phase5/a14/review.md) for observed results and limitations.

## Prerequisites and test commands

Use the existing pinned Linux amd64/Python3.12.16 images, Docker, shell and GNU Make. The serving dependency set is unchanged. Original CSVs, private frozen S03 assignments and retained intermediate predictions/bundles are not redistributed.

```sh
make build
make dev-build                 # Only if the approved experiment image is absent
make a14-test
```

The authoring host's WSL/Ubuntu launch failed before starting the new Make test target; the equivalent Docker command below completed324tests. This does not establish a fresh-checkout Phase6 result.

```sh
docker run --rm --platform linux/amd64 --cpus=1 \
  --mount "type=bind,source=$(pwd),target=/app,readonly" \
  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 fraud-pipeline-experiment:dev \
  python -m pytest -q -p no:cacheprovider \
  tests/test_phase5.py tests/test_targeted.py tests/test_streaming.py \
  tests/test_features.py tests/test_preprocessing.py tests/test_artifacts.py \
  tests/test_experiments.py tests/test_continuation.py
```

Tests use synthetic records and the committed baseline artifact; they do not need the original datasets/private assignments, and never fit a predictive classifier.

## Full immutable-baseline reference

Provision the supplied stream as described in the README. Use an explicit NEW destination; input/model mounts are read-only. Application/Docker exits0/1/2/3/130; GNU Make wraps failed recipes as2.

```sh
make run INPUT_FILE=data/stream_sessions.csv OUTPUT_ROOT=../private-replay \
  RUN_DIR=a14-reference EXPECTED_RECORD_COUNT=4430 QUEUE_CAPACITY=64
```

The independent reconciler is separate from streaming orchestration. With `../private-replay/a14-reference` already generated:

```sh
mkdir -p ../reproduced-phase5-a14
docker run --rm --platform linux/amd64 --cpus=1 \
  --mount "type=bind,source=$(pwd),target=/code,readonly" \
  --mount "type=bind,source=$(pwd)/data/stream_sessions.csv,target=/data/stream.csv,readonly" \
  --mount "type=bind,source=$(pwd)/artifacts,target=/models,readonly" \
  --mount "type=bind,source=$(cd ../private-replay/a14-reference && pwd),target=/replay,readonly" \
  --mount "type=bind,source=$(cd ../reproduced-phase5-a14 && pwd),target=/reports" \
  -e PYTHONPATH=/app/src:/code fraud-pipeline-serving:dev \
  python -m verification.replay_reference --input /data/stream.csv \
  --model-dir /models --run-dir /replay --report /reports/baseline_replay.json
```

Expected counts are reconciliation references. The evaluator derives observed counts from original records, checks every output index/ID/order/multiplicity/status/issues, genuinely computes offline batch scores, compares at1e-12 and verifies component/source hashes and fitted-state invariance. It never trusts summary counts alone. The unlabelled stream provides no predictive accuracy evidence.

## Targeted predictive runs (explicit; private prerequisites required)

The [versioned registry](../configs/experiments.targeted.a14.v1.json) fixes12newLRfold fits: two UA variants and two account-weight formulas. F01/F05 are reused without retraining only after source/frozen/config/layout/bundle/prediction identities match. All new fitting uses the training CSV only; stream data is not mounted.

```sh
make a14-targeted INPUT_DIR=data \
  PRIVATE_DIR=../private-phase1 \
  STAGE_A_EVIDENCE_DIR=../private-stage-a \
  CONTINUATION_PRIVATE_DIR=../private-continuation \
  A14_PRIVATE_DIR=../private-a14 \
  A14_REPORT_DIR=../reproduced-phase5-a14 \
  A14_CANDIDATE_RUN=candidates
```

The private Phase1 directory must contain the accepted `frozen/s03.v1.json` and `accounts.csv`; StageA/continuation directories must contain exact accepted run documents, predictions and fold bundles. Source fingerprints must match; no assignment regeneration or silent missing-fold omission. A new candidate destination is required; no automatic retry with altered settings. An external reproduction without retained private evidence must first obtain it through the approved private access process. The command is not an instruction to rerun already-accepted work during authoring.

The original run used source commit`0e7ee55` after a metadata-only prefit setup correction. A later localized candidate validation optimization and retained-prediction copying improve serving/reproducibility without any new fit. Before/after implementation fingerprints and all18fold/72stress score parity are recorded in the report. The current runner reproduces the same candidate methodology/settings and keeps all fitted outputs private.

## Serving, component and before/after checks

Reusable modules (run with `python -m ... --help` in the pinned images):

- `verification.targeted_results`: original training/frozen/account table, private candidate registry and public results; independent row/label/account/weight/metric recomputation and post-optimization full/stress parity. No fitting or training imports.
- `verification.candidate_serving`: private registry, new private round-trip output directory, aggregate report; actual serialization, batch/single parity, genuine scores, blocked fit APIs and inference-only dependencies. Optional repeated `--candidate U01-I00` filters configurations.
- `verification.runtime_profile`: input/model/report; warm component diagnosis with separately labelled cProfile. `--operational-only` measures isolated queue/metric/log/CSV-sink costs.
- `verification.candidate_performance`: private registry, `--reference-module` containing the old candidate source and aggregate report. The before source is available at `0e7ee55:src/fraud_pipeline/candidate_ua.py`; use a file outside the repository. ABBA same-process/same-workload comparison, no predictive fit.
- `analysis.targeted_report`: regenerates tables and three figures from safe aggregate JSONs, requires only the experiment/analysis environment.

For candidate verification, mount the public repository at`/code` read-only, use `PYTHONPATH=/code/src:/code` and mount the private registry root at the same`/evidence` path used when it was generated. The registry intentionally retains private absolute *container* paths internally; it is not a public deliverable. Mount outputs separately. This source-mounted dependency verification is not a fresh-checkout/final-artifact packaging claim.

Private candidate inference composes the existing extractor/A9 preprocessing with a separate major-version projection. It does not change canonical69-slot extraction or the baseline loader. Experimental candidate bundles are intentionally incompatible with the final baseline artifact contract until explicit model/feature-contract approval and versioned final-artifact integration.

## Remaining gate

Review U01-I00 versus A12 with the outside-account low-FPR trade-off, F05 assignment coverage, negative weighting evidence, robustness and serving costs. Explicit approval is required before candidate full-training refit or default promotion. Comprehensive selected-release replay/fault/saturation/signals/CPU-memory/benchmark and clean-checkout verification remain subsequent work, not completed by these exploratory checks.
