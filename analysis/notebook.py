"""Build and execute the narrative notebook from aggregate script results."""

from pathlib import Path
import hashlib
import platform

import nbformat as nbf
from nbclient import NotebookClient


def build():
    cells=[]

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""
# Session data: independent audit and feature research

**A8 Phase 1 closure: approved 69-slot feature design and frozen S03 evaluation protocol.**

Production extraction/preprocessing/model/stream verification remains NOT RUN; Phase 2 execution is not authorized.

The research questions are: what does each source actually contain; which raw distinctions
must recovery preserve; which associations depend on a few accounts; and which validation
partitions can support the unseen-account target? No predictive model is trained here.

`analysis.audit` and `analysis.splits` perform the analysis independently of this notebook.
This notebook loads only their aggregate JSON outputs; it never displays raw records,
account/session identifiers or detailed partition assignments. Charts are linked to the
same aggregate-derived PNG files rather than duplicated as opaque embedded attachments.

The original CSVs are opened read-only with `csv.reader(strict=True)` before any pandas
NA/type conversion. Blank, literal `N/A`, literal `-`, nonfinite and malformed values
remain distinct. Subsequent numeric summaries use only finite parsed values. Tukey 1.5 IQR
flags describe tails, not invalid records; no rows/features are removed. SD uses ddof=1.
Correlations, Cramer's V and eta-squared are descriptive; no independent-session p-values
are claimed in this repeated-account dataset. Vocabulary discovery is exploratory, never
preprocessing fitted on stream data.
""")
    code("""
import json
from pathlib import Path
import pandas as pd
from IPython.display import display
from analysis.common import NUMERIC, CATEGORICAL
from analysis.tables import (integrity_table, numeric_table, class_table,
                             categorical_table, split_table, missing_table, shift_table)
root = Path.cwd()
audit = json.loads((root/'reports/phase1/audit.json').read_text())
splits = json.loads((root/'reports/phase1/splits.json').read_text())
pd.set_option('display.max_rows', 60)
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: f'{x:.5g}')
display(pd.Series(audit['method'], name='Method and runtime').to_frame())
""")
    md("""
## 1. Can the supplied files be trusted as inputs?

The identity/schema/count audit is independent of the earlier audit. The expected header
is checked by names; original ordering is also recorded. SHA-256 fingerprints below bind
the result to the input bytes. Logical records, rather than physical lines, are counted.
There are no duplicate session identifiers, exact records or records identical after
removing identifiers; cross-file account and session intersections are empty.
""")
    code("""
display(integrity_table(audit))
display(pd.DataFrame({name: {'SHA256': audit['integrity'][name]['sha256'],
                           'schema_matches': audit['integrity'][name]['schema_matches'],
                           'structural_errors': audit['integrity'][name]['structural_error_count']}
                     for name in ('train','stream')}))
display(pd.Series(audit['integrity']['cross_dataset_overlap'], name='Cross-file overlap').to_frame())
display(pd.DataFrame({name: audit['integrity'][name]['anomalies_by_field'] for name in ('train','stream')}).fillna(0))
""")
    md("""
**Prior-audit reconciliation:** counts, label totals, hashes, missingness, account separation,
positive concentration, sensor/permission vocabularies, timestamp hour-match counts, UA
formats and eight anomaly locations/types agree with the retained prior audit. The script
discovered anomalies without matching a known list. A separate private evidence check
compares positions/types after analysis. No further anomaly was observed by these validators;
this is not certification of undocumented business rules. Train has no detected malformed
records. The eight stream cases are two blank timestamps, two invalid JSON payloads and
four nonblank invalid numeric tokens. Private locations/examples stay outside this notebook.
""")
    code("""
for name in ('train','stream'):
    print(name, 'numeric parsing states')
    display(pd.DataFrame(audit['integrity'][name]['numeric_states']).T.fillna(0).astype(int))
display(pd.DataFrame(audit['integrity']['train']['numeric_lexical_forms']).T.fillna(0).astype(int))
display(pd.DataFrame({name: {'raw UA cardinality': audit['integrity'][name]['ua_raw_cardinality'],
                            'normalized UA cardinality': audit['integrity'][name]['ua_normalized_cardinality']}
                     for name in ('train','stream')}))
""")
    md("""
## 2. What are the structured distributions and unusual concentrations?

All 15 numeric fields appear below, including `noise_a/b/c`. The machine-readable report
also contains p05/p25/p75/p95, IQR, finite/integer/negative/zero counts, repeated-value
frequencies (minimum count five), class-specific distributions and top-value share. All
structured categorical fields are examined in section 4. Count integrality is checked
only for count-named fields; no unsupported business limits are invented for other fields.

No structured numeric field is constant or meets the descriptive 99% top-value review
threshold. Some fields are strongly skewed or have IQR tail flags; neither justifies
automatic clipping/removal. `sensor_consistency` has a substantial repeated value at 1,
and its missingness is separate from this valid endpoint.
""")
    code("display(numeric_table(audit))")
    md("""
![Class-conditional distributions](../reports/phase1/figures/structured_distributions.png)

Each class is normalized separately, avoiding domination by the normal-session count.
Histograms use all finite training values and common bins; a low-frequency tail can be
hard to see, so quantiles remain necessary. Strong session-level separation in handshake,
retry, sensor consistency or duration is a hypothesis for grouped validation, not proven
predictive contribution. Labels were inspected during development, so later CV cannot be
described as an untouched independent test.
""")
    code("display(class_table(audit, list(NUMERIC)))")
    md("""
## 3. Are missingness patterns and feature relationships meaningful?

Two fields contain ordinary blanks in train. Joint patterns and class rates below preserve
that distinction from malformed stream tokens. Missingness indicators are candidates to
review with the feature contract; operational issue codes will remain side-channel metadata.
The report includes missingness by category and the distribution of account-level missing
rates. Missing-value correlations with their own observed values are undefined and stored
as null, rather than interpreted as zero association.
""")
    code("""
display(missing_table(audit))
display(pd.DataFrame(audit['train']['missingness']['patterns']))
display(pd.Series({'missingness_phi': audit['train']['missingness']['phi']}).to_frame())
matrix = pd.DataFrame(audit['train']['spearman'])
pairs = [(a,b,matrix.loc[a,b]) for i,a in enumerate(NUMERIC) for b in NUMERIC[i+1:]]
display(pd.DataFrame(sorted(pairs,key=lambda x:abs(x[2]),reverse=True)[:12],
                     columns=['field_a','field_b','Spearman_rho']))
display(pd.Series(audit['train']['structured_category_pairs_cramers_v'],name='Cramers V').to_frame())
""")
    md("""
![Feature relationships](../reports/phase1/figures/relationships.png)

The report provides Pearson and Spearman for every explored numeric field and eta-squared
for every structured numeric/category pair. Redundancy between structured sensor consistency
and sensor count should be inspected alongside per-sensor statistics, not replaced by an
unjustified sum of sensor means/variances. Correlated fields can encode different processes.
Candidate interactions include retry with handshake duration, count with per-sensor presence,
and permission presence with total count. They remain hypotheses; adding interactions would
require explicit provenance and fold-safe preprocessing, not an EDA significance filter.
""")
    code("""
display(pd.DataFrame({'sensor_consistency_rho': matrix['sensor_consistency']}).loc[
    [c for c in matrix if c.startswith('sensor:') or c=='sensor_count']])
""")
    md("""
## 4. Do categorical fields carry distinct information?

Category counts, class prevalence and unadjusted Cramer's V are population descriptions.
`unknown` is an observed literal category for connection type, not a pandas missing value.
The report records rare categories using a stated 1% descriptive threshold; there is no
automatic rare-category grouping or supervised transformation. OS/build channel redundancy
with UA is audited explicitly below.
""")
    code("display(categorical_table(audit, list(CATEGORICAL)))")
    md("""
## 5. What is actually inside sensor_payload?

Eight sensor keys are observed. Each valid payload maps sensor names to `mean`, `var`, `n`;
types, finite values, duplicate JSON keys, missing/extra nested keys, variance nonnegativity
and nonnegative integral sample count are checked. Train has no empty/invalid/nested-invalid
payload in these checks; stream has two invalid JSON payloads. Invalid JSON is excluded
from sensor-absence denominators, not treated as a valid zero-sensor reading.

Per-sensor means and variances have unspecified physical units and are kept separate.
Presence/count and separate per-sensor `mean/var/n` are the A8-approved base representation. Absence, valid empty,
missing statistic and malformed payload must be distinguishable in the future contract.
Partial valid-JSON recovery should retain unaffected statistics; truncated JSON must not
be reconstructed. Fewer sensors is not intrinsically suspicious.
""")
    code("""
display(pd.DataFrame({name:audit['integrity'][name]['sensor_vocabulary'] for name in ('train','stream')}))
display(class_table(audit, ['sensor_count']+[c for c in audit['train']['numeric'] if c.startswith('sensor:')]))
display(pd.DataFrame({name:audit[name]['numeric']['sensor_count']['all'] for name in ('train','stream')}).drop(index=['quantiles','repeated_top_values_min_count5']))
""")
    md("""
![Sensor and permission class coverage](../reports/phase1/figures/raw_coverage.png)

![Sensor and permission co-occurrence](../reports/phase1/figures/cooccurrence.png)

Jaccard uses joint presence divided by union, with diagonals equal to one for observed
tokens. It describes co-occurrence, not importance. The report includes joint counts,
per-class presence and account-centered/equal-account summaries. Associations can be driven
by account composition, and a missing sensor is not evidence of fraud on its own.
""")
    md("""
## 6. Do event_ts and hour_of_day mean the same thing?

The supplied definition identifies `event_ts` as UTC. All nonblank timestamps parse with
timezone information; the observed suffix is UTC. Train is not ordered; stream is nondecreasing
after excluding its two blank timestamps. UTC hour/weekday and the structured hour field
have separate provenance. Exact match counts are 616/15,368 and 207/4,428 valid stream
timestamps. These low match rates do not establish a bug, local timezone or spoofing.

Offsets vary within every account; no account has a single modulo-24 offset. This argues
against assuming a fixed per-account timezone correction, while leaving generator semantics
unknown. Preserve the two sources, avoid overwrite/timezone-mismatch features, and consider
a targeted temporal ablation only through later review within the approved workload.
""")
    code("""
keys=['minimum_utc','maximum_utc','valid_count','exact_hour_matches',
      'adjacent_decreases_ignoring_missing','tied_timestamp_excess','accounts_single_offset','maximum_modal_offset_share']
display(pd.DataFrame({name:{k:audit[name]['temporal'][k] for k in keys} for name in ('train','stream')}))
from analysis.tables import weekday_table
weekdays = weekday_table(audit)
display(weekdays)
assert weekdays.sum().to_dict() == {'train':15368, 'stream':4430}
assert weekdays.loc['Missing timestamp', 'stream'] == 2
display(pd.DataFrame(audit['train']['temporal']['hour_offset']['by_class']).T)
""")
    md("![Separate temporal sources](../reports/phase1/figures/temporal_provenance.png)")
    md("""
## 7. What does the permission list encode?

Ten permission tokens are observed in both files. The audit checks lexical structure,
duplicate tokens, empty tokens, normalization changes and ordering, and compares ordered
strings with canonical sets. The supplied lists are lexicographically ordered without
duplicates; that observation is not an order contract for future clients. A set representation
with explicit count/multi-hot fields is approved under A8. No external vocabulary or missing-vs-empty
sentinel contract is supplied, so an empty future string remains semantically ambiguous.
No permission is assigned a suspicious/sensitive meaning from its name.
""")
    code("""
display(categorical_table(audit, [c for c in audit['train']['categorical'] if c.startswith('permission:')]))
display(pd.Series(audit['train']['permission_combinations']['top20_set_counts'],name='Combination count').to_frame())
display(pd.DataFrame({name:{k:v for k,v in audit[name]['permission_combinations'].items() if k not in ('top20_set_counts','count_distribution')}
                     for name in ('train','stream')}))
""")
    md("""
## 8. How much new information does client_ua provide?

Three anchored, case-insensitive formats parse all supplied client strings. After normalization,
OS and channel agree with the structured fields in every row. Retaining both copies as
predictors would duplicate observed information; parsed copies can support validation metadata.
Major/minor/patch components preserve version structure without ordinal-encoding the raw string.
Unknown formats map to missing version components with metadata under the approved contract.

UA major version is constant within all 140 training accounts; inspect the component-level
account evidence below before interpreting its session association. A client version can
act as an account signature without being an identifier column. Format or version is not
assumed predictive, and no field is removed here.
""")
    code("""
display(pd.DataFrame({name:audit['integrity'][name]['ua_formats'] for name in ('train','stream')}))
display(pd.DataFrame({name:{k:audit['integrity'][name][k] for k in ('ua_os_mismatch','ua_channel_mismatch','ua_raw_cardinality','ua_normalized_cardinality')}
                     for name in ('train','stream')}))
display(categorical_table(audit, ['ua_format','ua_major','ua_minor','ua_patch']))
display(class_table(audit,['ua_format','ua_major','ua_minor','ua_patch']))
""")
    md("""
## 9. Are session associations concentrated in a few accounts?

There are 646 positives among 15,368 sessions (4.2035%), but 583 positives (90.2477%) belong
to six accounts. Fifty-four accounts contain a positive; the remaining 48 positive-containing
accounts contribute just 63 positives. All accounts have at least one negative. Positive
session shares yield an inverse-Simpson effective count around 7.11 accounts; this concentration
descriptor is not a formal sample-size estimate or uncertainty interval.

Random oversampling can change the optimization objective, not create independent accounts.
Keep group-aware validation; review ordinary class weighting first. Conditional account-aware
weighting needs a justified train-only formula, normalized weights, extremes and objective-shift
analysis. No formula, ratio or sampler is selected in Phase 1.
""")
    code("""
keys=['accounts','positive_containing_accounts','mixed_label_accounts','all_positive_accounts',
      'top6_positives','top6_share','outside_top6_positives','effective_positive_account_count_inverse_simpson']
display(pd.Series({k:audit['accounts'][k] for k in keys},name='Account evidence').to_frame())
display(pd.Series(audit['accounts']['sessions_per_account']['quantiles'],name='Sessions/account quantiles').to_frame())
display(class_table(audit,['handshake_ms','sensor_consistency','sensor_count','permission_count',
                           'noise_a','noise_b','noise_c','ua_major']))
""")
    md("""
![Account concentration and variance](../reports/phase1/figures/account_dependence.png)

`noise_a` has approximately 93.8% between-account variance, weak account-centered label
correlation, and a much weaker session association outside the six heavy accounts.
`noise_b/c` show small marginal rank associations here. These are evidence about dependence,
not proof of usefulness, uselessness or leakage. Keep them available pending approved
fold-safe validation/ablation. The same caution applies to version and other stable account
attributes. Excluding six accounts is a sensitivity description with only 63 positives left,
not a substitute evaluation set or a new selection procedure.
""")
    md("""
## 10. How do train and stream inputs differ?

The account populations are disjoint but timestamp ranges overlap. KS statistics and normalized
Wasserstein distances below describe input differences; no p-values are interpreted as if
sessions were independent. `noise_a`, UA components, UTC hour and sensor consistency warrant
distribution-risk reporting. Category differences and missing/malformed rates also matter.
Account-equal means in the JSON help distinguish session weighting from composition.
These observations do not identify causes, hidden fraud prevalence or stream classification
performance. Stream values never fit vocabulary/preprocessing or select predictors/models.
""")
    code("""
display(shift_table(audit)[['ks_statistic','wasserstein_over_train_iqr',
                           'missing_rate_difference_stream_minus_train','train_mean','stream_mean']].head(18))
display(pd.DataFrame({name:{k:v for k,v in data.items() if k in ('total_variation','unseen_stream_categories')}
                     for name,data in audit['train_stream']['categorical'].items()}))
display(pd.DataFrame({name:{k:audit['integrity'][name][k] for k in ('timestamp_states','sensor_issues','permission_quality')}
                     for name in ('train','stream')}))
""")
    md("![Train-stream comparisons](../reports/phase1/figures/train_stream.png)")
    md("""
## 11. Notable features: label association and account dependence

This summary separates two descriptive questions: how a feature is marginally associated
with the label, and how much of its observed variation lies between accounts. The nine
fields below mirror the requested overview; they are an illustrative subset, not an
exhaustive ranking or a selected predictor list. Values come from the existing training
EDA aggregates, without new model fitting or stream-based selection.

![Label association and account dependence](../reports/phase1/figures/feature_highlights.png)

Positive Spearman rho means higher values tend to accompany label 1; negative rho means
higher values tend to accompany label 0. This is **not model feature importance**, evidence
of incremental predictive contribution, or a causal interpretation.
""")
    code("""
from analysis.tables import feature_highlights
display(feature_highlights(audit).round(4))
display(class_table(audit, ['storage_free_ratio','ua_minor','ua_patch']).round(4))
""")
    md("""
Within this subset, `sensor_consistency` and `handshake_ms` have the largest absolute
marginal rank associations. Their values describe the supplied training population;
they do not establish generalization to unseen accounts.

`ua_major` is constant within each training account, so its between-account variance
share is 100% and its within-account correlation is undefined. `noise_a` and
`process_count` also have large between-account shares (about 93.8% and 89.2%). In
contrast, sensor and permission counts have only about 2.0% and 2.3% between-account
variance, although this does not establish independence or predictive usefulness.

The table includes marginal rho after excluding the six positive-heavy accounts and a
separately labelled within-account **Pearson** correlation. These are different diagnostic
views, not directly interchangeable measures. Only 63 positives remain outside the six
accounts, so the sensitivity comparison is neither a replacement evaluation nor a
feature-removal rule. Keep fold-safe grouped validation and the approved review gates.

### Four provisional groups for further research

These nine features can provisionally be organized into four groups. The descriptions
are relative to this illustrative subset, not formal correlation/dependence thresholds
or an approved feature-selection rule. Account dependence here means the between-account
share of observed variance, not the probability that a feature leaks account identity.

#### Group 1 — Notable association, lower account dependence

| Feature | Spearman rho | Between-account variance share |
|---|---:|---:|
| `retry_count` | +0.262 | 19.2% |
| `step_ratio` | +0.228 | 23.4% |

This group is of particular research interest. Both features have a notable marginal
association with the label, while most observed variation remains within accounts at
the session level. They are candidates for studying whether session-level behavior can
help detect spoofing-related suspicious activity and generalize to new accounts.
Neither capability is established before training and group-aware evaluation; the
confirmed suspicious label does not by itself identify spoofing as its cause.

#### Group 2 — Notable association, higher account dependence

| Feature | Spearman rho | Between-account variance share |
|---|---:|---:|
| `sensor_consistency` | -0.324 | 83.3% |
| `handshake_ms` | +0.304 | 58.5% |

These features may be useful, but require caution. Low sensor consistency could reflect
spoofing-related behavior; alternatively, some accounts may generally have low sensor
consistency and also contain many positive sessions. Whole-dataset correlation does
not distinguish these explanations, establish a spoofing mechanism or prove predictive
contribution on unseen accounts.

#### Group 3 — Weaker association, very high account dependence

| Feature | Spearman rho | Between-account variance share |
|---|---:|---:|
| `ua_major` | +0.148 | 100.0% |
| `noise_a` | +0.098 | 93.8% |
| `process_count` | +0.077 | 89.2% |

This group warrants checking the risk of account-specific shortcuts. In particular,
`noise_a` has clear account-level structure despite its name. It should be assumed
neither to be independent random noise nor to be predictively useful. High account
dependence is a diagnostic concern, not proof that a fitted model takes a shortcut.

#### Group 4 — Weaker association, lower account dependence

| Feature | Spearman rho | Between-account variance share |
|---|---:|---:|
| `permission_count` | +0.109 | 2.3% |
| `sensor_count` | -0.105 | 2.0% |

These individual features do not show strong marginal rank correlation, but could
provide complementary information alongside other features. Low correlation does not
imply uselessness: nonlinear relationships and feature interactions are possible.
Their existence and contribution remain hypotheses for fold-safe evaluation, not
findings established by this grouping. No feature is selected or removed here.

### Independent-review counterchecks and research hypotheses (A8)

The taxonomy is exploratory, not a ranking, model importance or a feature-selection
rule. Account dependence is observed variance structure; account memorization is a
possible model behaviour; data leakage is an information-flow/evaluation-integrity
violation. One does not establish the others.

- `retry_count` and `step_ratio` differ: within-account Pearson r is about +0.0914
  versus +0.0188, despite both having notable marginal Spearman association.
- `sensor_consistency` and `handshake_ms` retain within-account Pearson r around
  -0.1515 and +0.1317; high between-account variance does not erase these descriptions.
- `noise_a` and `process_count` have near-zero within-account r (+0.0022/+0.0049).
  All three UA version components are constant within training accounts, so their
  within-account correlations are undefined, not zero.
- `storage_free_ratio`, not in the illustrative nine-field taxonomy, also has 82.7%
  between-account variance; within-account r is +0.0105 and outside-heavy marginal
  Spearman is approximately -0.0004. The extra table above includes it and UA minor/patch.

These are different correlation measures and populations, not directly comparable
predictive effects. Outside-heavy correlations also change prevalence/population
composition and leave only 63 positives; they do not isolate a causal account effect.
The approved baseline retains all 69 slots, including every structured noise field.

| Hypothesis | Existing motivation | Future evidence within approved scope | Status |
|---|---|---|---|
| H01: Some telemetry may contain session-level discriminative information | Marginal and within-account associations | Frozen grouped Stage A evaluation and approved F00-F05 group ablations | Predictive verification NOT RUN |
| H02: Account-dependent predictors may create shortcuts or affect unseen-account generalization | Version constancy and high between-account variance | Grouped-fold stability; any F06 requires separate approval | Predictive verification NOT RUN |
| H03: Overall AP may hide limitations on sparse-positive accounts | Six groups dominate positives; remaining support is small | Proposed held-out prediction subgroup diagnostic below | PROPOSED, execution not yet reviewed |
| H04: Weak marginal features may contribute via nonlinear relationships/interactions | Marginal association does not measure joint information | Approved family comparison/group ablations; no new feature search or automatic removal | Predictive verification NOT RUN |

**Subgroup diagnostic proposal, not authorized execution:** reuse existing Stage 3 held-out
predictions from the exact frozen folds, with no new model fits. Membership excludes the
same six positive-heavy accounts identified by development EDA; keep IDs/mapping private.
Report each fold's original/eligible/scored coverage, accounts, positive-containing accounts,
positive/negative support and prevalence. Calculate AP/ROC-AUC only with both classes;
use the approved Recall-at-FPR diagnostic support/tie rule if feasible. Report unweighted
fold mean/sample SD only when all three values exist, otherwise NOT_REPORTED with reasons.
Do not resample, reweight, choose features/thresholds or change selection metrics using this
subset. It is a label-aware development diagnostic with different prevalence/composition,
not an untouched test or a causal/full-versus-subgroup performance comparison. The frozen
composition table below supplies current support: 13/20/30 positives from 9/17/22
positive-containing accounts. Exact protocol still needs review before execution.

**F06 proposal, CONDITIONAL, NOT AUTHORIZED:** F01 without `noise_a`, `process_count`,
`storage_free_ratio`, `ua_major`, `ua_minor`, `ua_patch`: 63 base slots before encoding.
Retain sensor consistency because its within-account association merits study, not because
importance is proven. Only after workload assessment and separate approval: one representative,
same frozen folds/estimator/imbalance/seed, retrain reduced representation, remove every
associated indicator/interaction/transformation, reuse F01 only if its configuration matches
exactly, and report paired per-fold AP/ROC-AUC differences with development-selection limits.
It supplements rather than replaces F00-F05, does not remove final-submission features and
must not compromise Parts 2/3. No F06 or subgroup predictive diagnostic runs in Phase 1.

""")
    md("""
## 12. Which split is feasible for unseen accounts?

Policies were fixed before predictive metrics: seed 42, 20% holdout, shuffled SGKF with
3/4/5/6 folds. The temporal cutoff is the 80th-percentile timestamp order statistic;
ties stay together. S08 reports both all-future-plus-purge and a group-first restricted
variant, exposing their different estimands/utilization. There is no seed search.
The S01-S08 JSON remains the historical candidate study (frozen=false). A8 separately approves S03; its exact assignments are now frozen privately and verified, with an aggregate public manifest. No model has been fitted.
""")
    code("""
display(pd.Series(splits['policy'],name='Predeclared study policy').to_frame())
print('Temporal cutoff UTC:', splits['cutoff_utc'])
table=split_table(splits)
display(table[['split','fold','train_sessions','train_accounts','train_positive','train_negative',
               'validation_sessions','validation_accounts','validation_positive','validation_negative']])
display(table[['split','fold','validation_prevalence','validation_positive_containing_accounts',
               'validation_positive_heavy_accounts_present','account_overlap',
               'strict_temporal_separation','utilization_fraction','unseen_account_class_feasible']])
frozen = json.loads((root/'reports/phase1/evaluation_freeze.json').read_text())
config = json.loads((root/'configs/evaluation.v1.json').read_text())
display(pd.Series({'approval': frozen['approval'], 'protocol': frozen['protocol'],
                   'frozen': frozen['frozen'], 'partition_fingerprint': frozen['partition_set_sha256'],
                   'source_SHA256': frozen['binding']['source_sha256'],
                   'index_convention': frozen['binding']['index_convention'],
                   **frozen['verification']}, name='Approved freeze evidence').to_frame())
display(pd.DataFrame([{'fold': f['fold'],
                      'validation_sessions': f['validation']['sessions'],
                      'positives': f['validation']['positive'],
                      'positive_accounts': f['validation']['positive_containing_accounts'],
                      'heavy_positive_accounts': f['validation']['positive_heavy_accounts_present'],
                      **{'outside_'+key: value for key,value in f['validation']['outside_heavy_support'].items()}}
                     for f in frozen['folds']]))

""")
    md("""
![Split composition](../reports/phase1/figures/split_composition.png)

**APPROVED A8 and frozen:** S03, three shuffled stratified group folds with seed 42 under
the pinned scikit-learn 1.8.0 runtime. Each validation fold has 213/218/215 positives, 47/46/47
accounts and two of the six heavy-positive accounts. Validation prevalence is approximately
4.146/4.296/4.170%; all accounts are disjoint from that fold's training partition. Every row
is used once for validation across the three folds. Four to six folds retain class support
but produce greater prevalence/heavy-account variation and more experiment fits.

S01 and S07 each overlap all 140 accounts. S02 supports unseen accounts but puts only one
heavy-positive account in a single holdout. S08 all-future purging leaves no training data;
group-first S08 is feasible but retains 68.09% of rows and has only 19 validation positives
from 28 held-out accounts, with a different joint future/unseen-account target.

Independent reproduction supported the preliminary preference; A8 now approves S03 after
independent review. The exact private saved assignments, original training SHA/order and
runtime/configuration fingerprints are verified for row/account separation, both-class
support and exactly-once validation coverage. Every subsequent model, imbalance and approved
ablation experiment must load these same frozen indices, never recreate/cherry-pick them
using model metrics. Positive-containing validation accounts differ **11/19/24** despite
balanced positive counts and two heavy groups per fold. This is not equal positive-account
diversity. Grouped CV remains label-aware development/selection evidence, not an untouched
independent test, future-time validation or hidden-stream performance estimate.

The approved evaluation configuration fixes AP/ROC-AUC, unweighted fold means and ddof=1
descriptive SD (not CI). Recall at FPR <=1% uses distinct observed-score thresholds plus
predict-none, whole score ties, no interpolation, and integer constraint 100*FP <= N_negative;
maximize recall, then lower FPR/higher threshold. Both classes and at least 100 negatives
are required for this diagnostic; otherwise report support/reason and NOT_REPORTED.
This specifies calculation, not a serving threshold or new selection metric.
""")
    md("""
## 13. Approved base-feature contract and deferred experiment details

| Topic | Approved A8 contract or explicitly deferred direction | Rationale / limitation |
|---|---|---|
| Input schema | Require exactly 24 stream/25 training named columns; `label` only in train; allow header reorder; reject missing/duplicate/unexpected names. Record-level field corruption can recover. | Optional column omission would need an explicit revised schema, not silent imputation of a wrong dataset. |
| Provenance | Structured group plus four raw groups; per-feature type/order/nullability/meaning and dependency groups. IDs/target/operational metadata excluded. | Interactions need multi-source provenance so ablation removes every dependent feature. |
| Sensor features | 33 slots: recognized-key count, eight presence flags and 24 separate mean/var/n values; partial recovery in valid JSON; unknown keys excluded from count/schema. | Presence/count only is smaller but discards nested information; cross-sensor mean/variance sums have no unit justification. |
| Temporal features | Four approved UTC sin/cos slots, periods 24/7, Monday=0; retain structured hour separately. | One-hot is an alternative; no overwrite, local-time assumption, mismatch/spoofing feature or absolute date trend is justified yet. |
| Permissions | Ten known-token flags plus distinct count of all valid known/unknown tokens; blank is missing; unknown-only inputs not independently eligible. | Count-only loses token identity; semantic groupings lack external evidence. Blank-vs-empty semantics remain unresolved. |
| UA | Three version slots; verified formats; unknown -> missing; OS/channel validation metadata only, no cross-source fill/overwrite. | Duplicating parsed OS/channel adds redundant predictors. Version may memorize account context; raw format has no established predictive role. |
| Missing/malformed | Finite zero remains zero. Ordinary blanks, absence, unknown and malformed are separate parser states; indicators require explicit predictive schema. | Broad zero fill conflates valid zero; extra flags unobserved in training have no learned recovery benefit. |
| Eligibility | Before imputation require nonempty usable identity and at least one valid substantive canonical predictor; indicators/metadata alone do not establish eligibility. All supplied anomalies retain other usable groups. | Rejecting every damaged record loses recoverable data; an arbitrary missing-percent threshold lacks evidence. Eligibility must inspect source states: unknown-only counts/zeros and connection unknown alone do not qualify. |
| Preprocessing | Model-specific training-fold-only preprocessing directions approved; exact imputation, indicators, encoding/scaling and estimator settings DEFERRED. LR/MLP appropriate scaling, RF no unnecessary scaling, HGB preferably native numeric missing handling; stable all-missing dimensions. | A universal encoded matrix is simpler but may hide model-specific strengths. No fitted transform or full-data supervised feature selection is performed here. |
| Synthetic sampling | I04 remains conditional: integer counts, binary presence/count links, per-sensor absence/stat constraints and categorical/version semantics make unconstrained interpolation unsafe. | ROS/RUS do not invent impossible numeric combinations; SMOTENC still interpolates continuous-coded counts. No arbitrary rounding/repair or formula/ratio selected. |
| Account-aware weighting | Consider only after ordinary weighting and train-only weight-extreme/objective analysis. | May reduce domination while amplifying sparse/noisy accounts; it cannot create more independent positive accounts. |
| Evaluation | S03 approved/frozen for primary unseen-account CV, original validation distribution, per-fold metrics and concentration caveats. | Grouped holdout/4-6 folds are feasible alternatives; no untouched external test or future-time claim. |

The authoritative design is [feature contract v1](../docs/feature_contract.md) and
[69-slot schema](../configs/feature_schema.v1.json). Additional predictive indicators, exact
imputation/encoders/scalers/estimator settings, sampling ratios/formulas and inner-validation
mechanics remain deferred until Phase 2 or before dependent Phase 3 runs. No production
extractor or fitted preprocessing was implemented in Phase 1.

## 14. Limits and next gate

Verified facts, descriptive associations and feature hypotheses are separate. Dataset semantics
remain incomplete: sensor physical units, structured-hour generation, business meaning of permission blanks (represented as missing by the approved contract),
version lifecycle and the cause of train-stream composition differences. No causal interpretation
or feature contribution is established by this EDA. Label-driven development may influence
design; learned selection/transforms must remain inside training folds and the later report
must disclose development/selection limitations.

Eight supplied error cases establish recovery test patterns, not successful production recovery.
T01 evidence is retained; A8 approves D01/D02/D03 directions, and T02/E08 frozen-partition
invariants have actual verification evidence. Production feature tests, masked robustness,
model evaluation, artifact creation and stream replay remain NOT RUN. The inverse-Simpson
positive-account concentration descriptor is not a statistical effective sample size.
Descriptive input differences do not establish concept drift, label shift or hidden-stream
classification performance. Publication checks are scoped reviews, not comprehensive privacy
certification. Final phase-closure status and remaining deferrals are recorded in the review
and handoff; **Phase 2 execution is not authorized**. H01-H04 remain unverified, subgroup
diagnostics and F06 remain proposals requiring review/approval before execution.
""")
    notebook=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3", "language":"python", "name":"python3"}})
    return notebook


def main():
    root=Path(__file__).resolve().parents[1]
    output=root/'notebooks/01_data_audit_and_eda.ipynb'
    output.parent.mkdir(exist_ok=True)
    notebook=build()
    # A newly generated notebook and a new Jupyter kernel: no execution history reused.
    NotebookClient(notebook,timeout=180,kernel_name='python3',resources={"metadata":{"path":str(root)}}).execute()
    notebook.metadata={"kernelspec":{"display_name":"Python 3", "language":"python", "name":"python3"},
                       "language_info":{"name":"python", "version":platform.python_version()}}
    for index,cell in enumerate(notebook.cells):
        cell.metadata={}
        cell.id=hashlib.sha256(f'{index}:{cell.cell_type}:{cell.source}'.encode()).hexdigest()[:12]
    nbf.write(notebook,output)
    print('Executed clean-kernel narrative notebook:', output.relative_to(root), 'cells:',len(notebook.cells))


if __name__=='__main__':
    main()
