# Approved U01 release

`artifacts/releases/ua-major-i00-v1/` contains unweighted Logistic Regression with the
numeric-major UA representation. The three physical
components are `model.joblib`, `manifest.json` and `feature_schema.json`. The original
`artifacts/` reference model and schema remain byte-identical and executable. Both current
manifests bind the corrected parser; the original manifests remain in Git history.

## Parser compatibility update

The later parser correction handles unrepresentable JSON numbers and excessive nesting.
Numeric damage stays local where valid siblings can be parsed; structurally unparseable
sensor payloads become invalid, and the existing eligibility gate decides whether other
sources support scoring. Programming errors and model/schema invariants remain fatal.

Only `implementation_sha256.src/fraud_pipeline/features.py` changed in each model manifest.
Model binaries, feature schemas, learned preprocessing/estimator state, training provenance
and original creation timestamps are unchanged. The [compatibility ledger](../artifacts/compatibility_rebinding.a20.json)
records the original checkpoint, old/new manifest and parser hashes, and the reason for
rebinding. It identifies a later compatibility update, not a new model fit or revised
historical experiment. Strict loader checks remain in force.

Private monitoring profiles also bind the model manifest. A profile packaged before this
update must be repackaged offline with its trusted original reference payload and new pins;
no reference fitting is needed. Old pins are deliberately rejected. See the
[profile packaging instructions](phase7_extensions.md).

All 69 typed canonical source slots are validated. The predictive projection retains
67 slots: the 63 non-UA numeric values, three structured categories and UA major.
UA minor/patch remain subject to canonical validation but do not enter predictors.
The fitted 141 columns are ordered **63 numeric values, 63 unscaled missing masks,
13 structured one-hot columns, scaled UA major, UA-major missing mask**. Medians,
scalers and category vocabularies were fitted on the original training rows only.
The protected shared extractor and A9 base preprocessing are unchanged.

`fraud_pipeline.release_artifacts.load_release(model_dir)` is the inference-only
startup dispatcher. Version 1 delegates to the unchanged A12 loader. Version 2
checks the exact supported release, runtime pins, implementation/configuration
bindings, components and canonical/projection schema before deserialization, then
the concrete fitted objects, full preprocessing state, learned layout/provenance,
normalized estimator state, binary classes and positive-class mapping. Missing,
corrupt, incompatible and unsupported artifacts fail explicitly. Startup does not
fit, repair or automatically fall back. `score_outcome()` rejects ineligible inputs;
`predict_canonical()` and single-record scoring share the fitted validating transform.

**Trusted artifacts only:** joblib can execute code during loading. Checksums detect
changes relative to a trusted manifest; they establish neither publisher authenticity
nor safe loading of untrusted pickle content.

## Run and verify

The supported environment is the pinned Linux amd64 serving image, Python 3.12.16.
From the repository root in a POSIX shell with GNU Make and Docker:

```sh
make build
make release-check
make run EXPECTED_RECORD_COUNT=4430
# Explicit immutable A12 fallback, never automatic:
make run MODEL_DIR=artifacts EXPECTED_RECORD_COUNT=4430
make artifact-check
# Complete synthetic regression suite; needs the experiment image, no private inputs:
make dev-build
make release-test
```

`MODEL_DIR` selects runtime inference. Historical `final-train`, `baseline-verify`
and `artifact-check` use the separate `A12_MODEL_DIR` (default `artifacts`). An existing
A12 model is rejected before historical training starts. Changing runtime defaults
therefore cannot redirect A12 reproduction into the U01 release directory.

Final training is a separate explicit developer action requiring the original private
training source and frozen S03 evidence. The accepted release already exists and
must not be retrained to run inference. For an independently requested reproduction,
choose new destinations outside the frozen releases and retain the one-fit journal:

```sh
make release-train INPUT_DIR=data PRIVATE_DIR=../private-phase1 \
  RELEASE_DIR=../reproduced-release RELEASE_PRIVATE_DIR=../private-release \
  RELEASE_REPORT_DIR=../reproduced-release-report
```

The entrypoint verifies the original source checksum, row identities, label support,
eligibility, frozen partition/configuration bindings and exact effective A10 LR
parameters before one fresh full-training fit. Existing components or a fit journal
prevent an automatic refit. No weighting, resampling, calibration or stream learning
occurs. Training scores verify invariants/parity only; in-sample predictive metrics
are not reported as generalization evidence. Original byte hashes and UTC timestamps
identify the published fit; a later reproduction need not have identical serialized
bytes or timestamps.

Scores are continuous positive-class ranking scores, not calibrated probabilities,
fraud decisions or production thresholds. U01's retained grouped development CV is
stronger overall than A12, but sparse outside-dominant-account evidence, repeated
development on S03 and the absence of an untouched labeled test remain limitations.
Successful malformed-input recovery establishes score coverage, not reliable ranking.

The [original release report](../reports/phase5/release/review.md) records its verification
and benchmark conditions. [Clean-checkout packaging](../reports/phase6/review.md) and
[selective integration](../reports/final_integration/review.md) were completed afterward;
those reports retain their checkpoint identities. Current parser compatibility is described above.

The two new manifest-bound files and the recorded training entrypoint retain their
verified CRLF bytes using exact `-text`
Git attributes. The general repository policy remains LF. Before publication, Git
blob SHA-256 values are compared directly with every manifest implementation/config
binding and physical artifact component. This prevents newline normalization from
creating a workspace-only release; no integrity check is relaxed.
