# Data research and split feasibility review

Status: **A8 independent review accepted; D01/D02/D03 directions approved. S03 assignments frozen and verified.** Canonical design is documented; Phase 2 execution is not authorized.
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

**APPROVED A8 primary protocol, now frozen: S03**, pinned scikit-learn 1.8.0, 3 folds, shuffle=True,
random_state=42, grouping by account. Validation prevalence 4.146/4.296/4.170%, with
213/218/215 positives, balances heavy-group support better than the alternatives here and
uses every row for validation once without increasing the experiment workload. It still
has very limited independent positive-account diversity. Selected CV is development evidence,
not an untouched independent test, a confidence interval or future-time validation.

## Approved design, research proposals and remaining deferrals

A8 approves the 69 canonical base slots, before model-specific encoding or separately
reviewed predictive indicators. The [versioned feature schema](../../configs/feature_schema.v1.json)
and [deterministic parser/eligibility design](../../docs/feature_contract.md) define the
complete ordered names/provenance, state tables and edge-case acceptance criteria.
Recognized-only sensor count differs intentionally from all-valid-token permission count;
blank permission input is missing; unknown-only source states never alone confer eligibility.
UA never overwrites/fills a structured source. No production extractor is implemented.

Model-specific training-fold-only preprocessing directions are approved. Exact imputation,
additional predictive indicators, encoding/scaling/estimator/inner-validation settings,
ratios/weight formulas remain deferred to Phase 2 or before their corresponding Phase 3
runs. I04/I05 remain conditional; no HPO, extra family or full Cartesian experiment matrix.

The notebook's four-group taxonomy is illustrative, not a feature ranking/removal rule.
Counterchecks show within-account Pearson r of retry/step about +0.0914/+0.0188;
consistency/handshake -0.1515/+0.1317; noise_a/process +0.0022/+0.0049. UA major/minor/patch
are constant within training accounts. Storage-free ratio has 82.7% between-account
variance and within-account r +0.0105. Outside-heavy Spearman reflects a different
prevalence/population and only 63 positives. Account dependence, potential memorization
and data leakage are separate concepts; these observations prove none of causality,
actual leakage or predictive contribution. The full 69-slot baseline is retained.

H01 session-level telemetry information; H02 shortcuts/unseen-account effects; H03 overall
AP hiding sparse-positive-account limitations; H04 nonlinear/interacting information in
weak marginal features: **all remain predictively unverified**. The notebook links each
hypothesis to approved future evaluation, without extra runs in Phase 1.

**Subgroup diagnostic: PROPOSED, review before execution.** Reuse existing frozen-fold
held-out predictions; exclude the same development-defined six positive-heavy accounts,
with no extra fits or change to primary selection metrics. Report coverage, class/account
support and prevalence; calculate AP/ROC only with both classes and Recall-at-FPR using
the fixed diagnostic support/tie rules. Means/SD require all three folds. Membership is
label-aware development context, not an untouched test; population/prevalence changes
limit comparisons. Current potential held-out support (not predictive results):

| Fold | Outside-heavy sessions | Negatives | Positives | Accounts | Positive-containing accounts |
|---|---:|---:|---:|---:|---:|
| 1 | 4,912 | 4,899 | 13 | 45 | 9 |
| 2 | 4,851 | 4,831 | 20 | 44 | 17 |
| 3 | 4,951 | 4,921 | 30 | 45 | 22 |

**F06: PROPOSED/CONDITIONAL, NOT AUTHORIZED.** F01 without noise_a, process_count,
storage_free_ratio and all three UA version slots = 63 base slots. Keep sensor consistency
for further study, not proven importance. Only after workload assessment and separate
approval: one representative, same frozen folds/configuration/imbalance/seed, retrain the
reduced representation, remove all associated indicators/interactions/transforms, reuse
F01 only on exact match, report paired per-fold AP/ROC-AUC differences with development
selection limitations. It neither replaces F00-F05 nor changes final-submission features
or Parts 2/3 priority. No F06 or subgroup metric computation was executed here.

Remaining semantic uncertainties include sensor units, structured-hour generation, business meaning of blank
permission inputs (represented as missing by A8), version lifecycle and causes of input-composition differences. Labels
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
- T02: PASS — A8-approved S03 saved assignments verified for rows/groups/classes/order and exactly-once validation coverage.
- E08: PASS — retained full study plus approved exact S03 freeze, fingerprints and common-partition requirement; no predictive experiment reuse is claimed yet.
- Analytical/freeze tests: 18 passed, including saved-partition corruption/group-isolation/class/coverage cases.
  Reports/notebook metadata, outputs and charts
  passed the private-identifier/local-path publication scan.
- Predictive models, fitted preprocessing, production feature tests, masked-input scoring,
  final artifact and supplied-stream replay: NOT RUN in Phase 1.

The [approved evaluation configuration](../../configs/evaluation.v1.json) fixes metric
definitions before predictive experiments: AP primary; ROC-AUC secondary; Recall at empirical
FPR<=1% over distinct-score thresholds plus predict-none, whole score ties/no interpolation,
integer 100*FP<=N_negative, maximize recall then lower FPR/higher threshold. Both classes and
at least 100 negatives are required for that diagnostic; otherwise NOT_REPORTED with support.
Fold mean is unweighted; descriptive SD uses ddof=1 and is not a CI. No silent missing-fold
omission. These are calculation conventions, not a production threshold or new selection metric.

The [aggregate freeze manifest](evaluation_freeze.json) binds original source/order/config/
runtime to private indices and full fold compositions. Validation positive-containing accounts
are **11/19/24**, despite 213/218/215 positives and two heavy groups per fold. Inverse-Simpson
concentration is not a statistical effective sample size. Distribution differences do not
establish concept drift, label shift or hidden-stream performance. Publication checks are
scoped reviews, not comprehensive privacy certification.

Phase 1 closure evidence and the next executable plan are recorded in the internal handoff.
**Phase 2 execution remains unauthorized.** Production feature/model/stream verification
must not be inferred from this data/design/freeze closure.
