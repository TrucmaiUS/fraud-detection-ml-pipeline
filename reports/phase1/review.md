# Data research and split feasibility review

Status: analysis executed; **protocol/feature approval and assignment freeze pending**.
No predictive model, final-fit preprocessor, production extractor or streaming pipeline
was built in this phase. The [executed notebook](../../notebooks/01_data_audit_and_eda.ipynb)
contains the methodology, complete structured-field tables, raw-feature research,
visualizations, interpretations, alternatives and limitations. [Audit JSON](audit.json)
and [split JSON](splits.json) contain machine-readable aggregate evidence.

## Verified input facts and descriptive findings

- Raw CSV audit: 15,368 labelled rows / 25 columns, 4,430 stream rows / 24 columns;
  140 versus 40 accounts, no cross-file session/account overlap, no duplicate IDs,
  records or detected structural errors. Source fingerprints match the supplied bytes.
- Labels: 14,722 normal and 646 suspicious sessions (4.2035%). Fifty-four accounts contain
  positives; six account groups contain 583/646 positives (90.2477%). Only 63 positives
  remain outside these six groups. Oversampling cannot create independent accounts.
- Ordinary blanks: sensor consistency 634/181 and battery level 1,005/327 in train/stream.
  Stream has eight independently detected anomaly records: two blank timestamps,
  two invalid JSON payloads, two `N/A` handshake values and two `-` retry values.
  No additional anomalies were found by the implemented validators; undocumented business
  constraints are not certified. Train has no detected malformed records.
- Eight sensor types, nested `mean/var/n`, and ten permission types are observed in both
  files. No supplied payload has a nested schema/type/count/variance problem beyond the
  two invalid stream JSONs. Permissions have no blanks, duplicate/empty tokens or ordering
  variation. Sensor means/variances have unspecified physical units and stay separate.
- Mean sensor count is 5.0021 for normal and 4.3204 for suspicious sessions; mean permission
  count is 4.0240 versus 4.8916. These are descriptive, not fraud rules or feature importance.
  Sensor count and structured sensor consistency have Spearman rho 0.0324, so they are not
  obviously redundant by this marginal descriptor.
- All valid timestamps are UTC. Train has 7,678 adjacent decreases; stream has zero after
  omitting its two blanks. Exact structured-hour/UTC-hour matches are 616/15,368 and
  207/4,428 valid timestamps. Every account has varying modulo-24 offsets. Neither local
  timezone, timestamp error nor spoofing is established; retain separate provenance.
- All UA strings parse in three formats. Normalized OS/channel have zero mismatches with
  their structured copies. Major, minor and patch versions are each constant within all
  140 training accounts; session associations may reflect account identity/context.
- `noise_a` has 93.78% between-account variance. Its session/label Spearman rho is 0.0982,
  versus -0.0089 outside the six heavy-positive groups, and account-centered Pearson is
  0.0022. `noise_b/c` have small marginal rank associations. No noise field is removed or
  declared useless/leaky on these observations.
- Structured redundancy includes duration/step-ratio rho -0.711 and handshake/step-ratio
  rho 0.670. Sensor consistency has 4,272 finite values exactly at 1; this legitimate
  concentration differs from missingness. IQR tails are review flags, not removal rules.
- Train-stream KS differences are largest for `noise_a` (0.1843), UA major (0.1693), UA
  minor (0.1341), UTC hour (0.1288) and sensor consistency (0.1211). Timestamp coverage
  overlaps. These are input-composition differences without causal or hidden-label claims;
  stream data does not fit preprocessing or select predictors/models.

All retained prior-audit quantities/locations checked in private agree. The deeper account,
offset, redundancy and distribution findings extend the earlier audit. The external
three-fold preliminary preference is supported by the independent study, but full external
assignments/compositions were not supplied, so exact external partition parity is unverified.

## Composition-only split comparison

Policies: seed 42 fixed before predictive metrics; 20% holdout; shuffled SGKF 3/4/5/6;
temporal validation at/after **2026-10-18T17:54:06.967186Z**, the 80th-percentile order
statistic, with tied timestamps kept together. Top-six positive groups are a reporting
diagnostic, not a split-construction input. No model was trained to select a split.

| Study | Validation sessions | Validation positives | Validation accounts | Overlap | Utilization / limitation |
|---|---|---|---|---|---|
| S01 row-stratified | 3,074 | 129 | 140 | 140 | 100%; same accounts, wrong primary target |
| S02 grouped holdout | 3,002 | 101 | 28 | 0 | 100%; one heavy-positive group in validation |
| S03 SGKF3 | 5,138 / 5,074 / 5,156 | 213 / 218 / 215 | 47 / 46 / 47 | 0 | 100% per fold; two heavy groups each |
| S04 SGKF4 | 3,773–3,914 | 123–197 | 34–36 | 0 | 100%; one/two heavy groups, prevalence 3.206–5.125% |
| S05 SGKF5 | 2,999–3,149 | 101–173 | 27–29 | 0 | 100%; one/two heavy groups, prevalence 3.296–5.494% |
| S06 SGKF6 | 2,525–2,603 | 88–131 | 23–24 | 0 | 100%; one heavy group each, prevalence 3.386–5.137% |
| S07 temporal | 3,074 | 129 | 140 | 140 | 100%; future sessions, recurring accounts |
| S08 all-future + purge | 3,074 | 129 | 140 | 0 | Training empty; infeasible |
| S08 group-first + time | 586 | 19 | 28 | 0 | 68.09%; 4,904 rows discarded, different joint target |

Every feasible candidate has both classes in training and validation. Full train/validation
counts, negatives, prevalence, positive-containing/heavy group support, temporal ranges,
overlap, utilization and candidate assignment hashes are in the JSON and notebook.

**PROPOSED primary protocol: S03**, pinned scikit-learn 1.8.0, 3 folds, shuffle=True,
random_state=42, grouping by account. Validation prevalence 4.146/4.296/4.170%, with
213/218/215 positives, balances heavy-group support better than the alternatives here and
uses every row for validation once without increasing the experiment workload. It still
has very limited independent positive-account diversity. Selected CV is development evidence,
not an untouched independent test, a confidence interval or future-time validation.

## Review decisions before freeze or dependent implementation

The notebook's proposal matrix records evidence, rationale, alternatives and limitations:

1. Approve the primary split, then authorize exact private assignment freeze with data,
   policy and runtime fingerprints. No selected evaluation configuration is published yet.
2. Approve required named dataset columns and the detailed source/provenance/feature
   contract: structured inputs, per-sensor count/presence/statistics, separate UTC cyclic
   candidates, permission set/count/multi-hot and UA version components. Redundant parsed
   OS/channel and raw format treatment require an explicit decision, not a signal claim.
3. Approve missing/unknown/malformed/valid-empty semantics and substantive usable-information
   eligibility before imputation. All eight supplied damaged records retain other usable
   input groups, but recovery scoring remains unimplemented/unverified.
4. Review fold-only imputation/encoding/scaling directions for the four approved models;
   stable all-missing dimensions and unknown handling precede production feature code.
5. Keep synthetic/account-aware strategies conditional. Mixed binary/count/category/sensor
   constraints make unconstrained interpolation unsafe; no rounding, ratio, weight formula
   or additional experiment is authorized by this report.

Remaining semantic uncertainties include sensor units, structured-hour generation, empty
permission meaning, version lifecycle and causes of input-composition differences. Labels
were inspected in EDA; later learned feature selection/transforms must protect fold isolation
and disclose development/selection limitations. No predictive contribution or causality is
established here.

## Reproduction and verification

See the repository [README](../../README.md#reproduce-the-data-research) for exact commands,
input provisioning and private evidence paths. Main logic runs without notebook execution
order. The notebook consumes only aggregates and was executed with a fresh kernel under
Linux x86-64/Python 3.12.16. Experiment-only Jupyter/Matplotlib additions preserve the
approved core pins and do not enter serving. Nine PNG charts were visually inspected,
including the requested feature association/account-dependence summary in notebook section 11.

- T01: PASS — independent source/hash/schema/count/raw-quality evidence and unchanged inputs.
- T02: feasibility invariants executed; final protocol approval and assignment freeze pending.
- E08: S01–S08 study executed; approved common frozen-partition gate pending.
- Synthetic analytical tests: 14 passed, including pairwise-observed account centering.
  Reports/notebook metadata, outputs and charts
  passed the private-identifier/local-path publication scan.
- Predictive models, fitted preprocessing, production feature tests, masked-input scoring,
  final artifact and supplied-stream replay: NOT RUN in Phase 1.

Phase 1 remains **IN PROGRESS, review package ready — not VERIFIED**. Independent review,
user protocol/contract decisions and the appropriate explicit transition remain required.
