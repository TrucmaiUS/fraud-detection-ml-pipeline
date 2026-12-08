# Phase 2: shared production features and preprocessing

The shared production extractor and A9 preprocessing policy pass feature-stage
verification on the approved Linux x86-64/Python 3.12.16 environment. No classifier
has been fitted, no predictive metric computed, and no risk score emitted. This is
not a completed stream replay or a final runnable submission.

## Observed supplied-data accounting

| Outcome | Training | Stream |
|---|---:|---:|
| Input / canonical rows | 15,368 / 15,368 | 4,430 / 4,430 |
| Eligible before imputation | 15,368 | 4,430 |
| Ineligible | 0 | 0 |
| Feature-stage clean | 15,368 | 4,422 |
| Feature-stage recovered | 0 | 8 |
| Expected blank sensor_consistency | 634 | 181 |
| Expected blank battery_level | 1,005 | 327 |

The eight damaged stream records exactly match the private Phase 1 row identities
and damaged fields: two blank timestamps, two invalid sensor JSONs, two malformed
handshake values and two malformed retry counts. All retain other substantive inputs.
No additional issue records, unexpected unknowns, nested partial recovery cases or
evaluation-coverage changes were observed in these supplied files. Expected missingness
is distinct from those eight records. Source files and the existing frozen assignment
document retain their accepted SHA-256 fingerprints.

Both matrices contain 69 explicitly ordered slots: 66 nullable float64 values and
3 nullable string categories. Absent sensors have zero presence and missing statistics;
invalid sensor payloads have missing coverage as well. The two invalid timestamps yield
four missing cyclic values each. The complete per-feature missingness, source-state
counts, issue counts, provenance checks, fold bindings and output layouts are in
[verification.json](verification.json). No feature matrices, private IDs or assignments
are published.

## Why these features and transforms

`fraud_pipeline.features.extract_record` is the single deterministic raw path used by
batch extraction and the single-record serving-compatible interface. Dataset structure,
original index/identity and first-occurrence reservations are handled separately in
`validation.py`. Unexpected implementation/invariant exceptions propagate as failures.
The code distinguishes genuine zeros, absent sensors, genuine empty objects, missing
inputs, unknown-only inputs and damaged measurements. Eligibility uses substantive
observed source states before any imputation, never a finite-feature count.

Sensor coverage and sensor-specific mean/variance/sample counts preserve different units
and nested evidence. Valid siblings survive isolated damaged statistics; ambiguous
duplicate keys do not choose a first/last value, and truncated JSON is not reconstructed.
Exact decimal validation protects integer counts before float64 conversion. UTC hour and
weekday cycles use periods 24 and 7 with Monday=0; structured hour stays independent.
Permissions use order-invariant distinct tokens, counting valid unknown tokens without
making unknown-only input eligible. UA contributes version components; parsed OS/channel
only support metadata checks, with no cross-source filling or overwriting. These choices
represent the four raw groups deliberately; their predictive contribution remains untested.

| Candidate | Numeric values | Extra numeric masks | Scaling | Observed full encoded dimension |
|---|---|---:|---|---:|
| Logistic Regression / MLP | Training median, fallback 0 if all missing | Fixed 66 | StandardScaler on values only | 145 |
| Random Forest | Training median, fallback 0 if all missing | Fixed 66 | None | 145 |
| HistGradientBoosting | Native NaN | None | None | 79 |
| Dummy | One compatible constant input | None | None | 1 |

All predictive candidates use dense float64 categorical one-hot blocks with training-only
vocabularies plus an always-present reserved missing category. Unseen nonmissing values
use an all-zero block, distinct from missing. The observed vocabularies give 13 categorical
columns across all three folds, so dimension is model-specific rather than 69. Exact
settings live in [preprocessing.v1.json](../../configs/preprocessing.v1.json); the fitted
output names, categories and full transformed provenance are deduplicated by layout hash
in the aggregate report. Numeric statistics and detailed fitted manifests stay private.

Imputation substitutes only missing positions. An all-missing training column retains its
slot and uses constant 0 when a median is unavailable; observed validation/serving values
are preserved. Fixed masks come from canonical missing values before imputation and are
never scaled. HGB keeps native missing values. Static F00-F05 checks remove every value,
mask and one-hot dependency of a removed group while retaining legitimate structured
sources. No predictive ablation or feature elimination was run.

## Executed checks and limits

`make feature-test` passes **142 independent synthetic production tests** without original
datasets or private folds. Coverage includes header reorder/schema failure, known-boundary
bad rows, identity reservation/duplicates, numeric decimal boundaries, sensor ambiguity and
partial recovery, UTC normalization/cycles, permission grammar/sets, all three UA layouts,
source-state eligibility counterexamples, metadata exclusion and train/serve feature parity.
Preprocessing checks cover fixed masks, all-missing columns, missing/unseen categories,
independent held-out perturbations, unchanged learned state and complete ablation provenance.

`make feature-verify` reads both supplied datasets, checks all-record batch/single-record
feature/state/eligibility parity and determinism, and validates exact saved S03 bindings.
For each of three original folds and five candidates, it fits preprocessing only on the
training partition, transforms original validation rows without reweighting/drop/refit,
and verifies held-out perturbations cannot alter fitted state. An independent repeated
training-only fit produces the same manifest. These are **15 fold/candidate checks and
30 preprocessing-only fits**, with zero predictive estimator fits. Stream transformation
uses already-fitted state only and leaves it unchanged. Private assignment checksum:
`54cd9ae3f528fb256b9c829183739a9717d5f8e1df1cb960dc04f515e23c57ed`.

Synthetic all-missing and unseen fixtures are needed because those edge cases are not all
present in actual folds. HGB's retained NaNs are intentional. Static default audit found
HGB `early_stopping='auto'`; Phase 3 must explicitly disable it. MLP's default disabled
early stopping must stay disabled unless a separately reviewed group-safe inner protocol
is required. No hidden internal validation or classifier fitting occurred here.

Full T08 fitted-classifier score parity and final artifact round-trip remain deferred;
T09-T17 streaming/reliability/final packaging are not promoted by this evidence. The
4,430 eligible stream records are not 4,430 risk scores. Recovery/finite transforms do
not establish predictive reliability. Sensor units, structured-hour semantics, permission
blank business meaning and version lifecycle remain uncertain. Grouped CV is development
evaluation after EDA/selection, not an untouched test; Phase 1 concentration limits remain.

The next gate is independent Phase 2 review and explicit Phase 3 authorization. Before
predictive runs, fix exact estimator configurations, metrics/integrity settings already
approved in the evaluation contract, imbalance formulas/ratios before corresponding runs,
and compute/stop conditions from authorized initial-fit evidence. F06, subgroup diagnostics,
final model/refit/artifact and streaming execution remain outside this phase.
