"""English analytical narrative for the six notebooks, with evidence-bound summaries."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
read=lambda name:json.loads((ROOT/name).read_text(encoding='utf-8'))
A=read('reports/phase1/audit.json')
T=read('reports/phase5/a14/results.json')['summary']
W=read('reports/phase5/a15a/results.json')['summary']
S=read('reports/phase5/release/benchmark_summary.json')
AP=lambda key:T[key]['overall']['average_precision']['mean']
EN={
'01.0':'''# Understanding the data before trusting a risk score

A session-risk service has two problems to solve: extract useful information from imperfect
telemetry, and keep delivering results when a record is damaged. Before choosing a classifier,
we need to understand what a row means, which distinctions recovery must preserve and whether
the evaluation will test genuinely unseen accounts.

The supplied sessions reveal two important constraints: telemetry needs structured parsing,
and suspicious labels are concentrated in a few accounts. Those observations guide the
feature contract and account-disjoint evaluation below. This walkthrough reads public audit
summaries, not private CSV rows. **Observed** results refer to the supplied files; no classifier
is fitted here.''',
'01.1':'''## 1. Establish what the inputs contain

Before converting strings into numbers, the audit kept blanks, `N/A` and `-` distinct.
Otherwise an automatic conversion could make ordinary missingness and damaged text look
identical. It also counted logical CSV records and checked the columns and identities.
The hashes below identify the files behind these observations.''',
'01.2':'''The audit found 15,368 labeled training sessions and 4,430 unlabeled stream sessions.
There were no duplicate session IDs, duplicate records or accounts shared between the two
files. The stream therefore represents different accounts, although its dates overlap the
training period. That distinction will matter when we choose validation: account separation
is supported here; future-time performance is not established.

Eight stream records had recoverable field damage: two blank timestamps, two truncated sensor
payloads and four malformed numeric tokens. Training had no malformed records under these
validators. We will preserve valid siblings within a damaged session rather than discard a
whole row or invent missing telemetry; notebook 02 demonstrates that boundary.''',
'01.3':'''## 2. Compare distributions without letting the majority class hide the minority

Only a small fraction of training sessions are labeled suspicious. A histogram of raw counts
would mostly show normal sessions, so each class is normalized separately below. The figures
use common bins and print exact class medians and finite sample sizes. The three pages cover
all 15 numeric fields; no tail is clipped merely because it is uncommon.

The units are taken from field definitions where available. For ratios and the unspecified
`noise` fields, we keep the source scale rather than invent physical interpretations.''',
'01.4':f'''{{{{chart:structured_distributions}}}}

Handshake duration illustrates why shape and support both matter. Its median is
{A['train']['numeric']['handshake_ms']['by_class']['0']['quantiles']['0.5']:.2f} ms for normal
sessions and {A['train']['numeric']['handshake_ms']['by_class']['1']['quantiles']['0.5']:.2f} ms
for suspicious sessions, with a long upper tail in both populations. This is a useful label
association, not a rule that a long handshake is fraud. Sessions repeat within accounts,
and these labels were inspected during development; grouped validation must test whether
the association transfers beyond the accounts that generated it.

The distribution also explains a later engineering choice: a large numeric value is not
automatically malformed. Extraction checks type and declared constraints, while a model or
monitor handles unusual but valid observations.''',
'01.5':'''## 3. Missingness and redundancy need different explanations

Ordinary blanks occur in battery level and sensor consistency. Missing sensor statistics
often mean that a sensor did not report, while truncated JSON loses knowledge of coverage
itself. Treating all of these as zero would erase valid distinctions.

The correlation view asks a separate question: do measurements move together? Pairwise
Spearman correlation compares ranks among finite observations. It does not establish that
two fields are interchangeable or that either can be removed without affecting prediction.''',
'01.6':'''{{chart:relationships}}

The annotated cells identify stronger rank relationships without printing hundreds of tiny
numbers. The diagonal is one by construction; unprinted off-diagonal cells are still shown
on the same −1 to +1 color scale. This is a descriptive redundancy check, not a significance
test or fitted feature ranking.

For the feature contract, the practical consequence is conservative: preserve separate
measurements with different provenance and evaluate contribution through controlled ablation.
In particular, structured sensor consistency does not replace per-sensor statistics, whose
physical units are unspecified and should not be summed across sensors.''',
'01.7':'''## 4. Categories describe application context, not automatic fraud rules

Connection type, OS family and build channel have small, interpretable vocabularies. The
literal category `unknown` differs from a missing value; it should not disappear during
parsing. The tables show class proportions and category support so that an apparently strong
association can be checked against how often the category occurs.

These observations justify a stable categorical representation. They do not justify treating
a category name as suspicious, merging rare categories after looking at labels or learning
the serving vocabulary from the unlabeled stream.''',
'01.8':'''## 5. Recover structure from sensor JSON, not one opaque string

Eight recognized sensor types contain separate mean, variance and sample-count fields.
Presence, absence and damaged statistics carry different information: a valid empty payload
is known coverage, whereas invalid JSON leaves coverage unknown. The audit checked nested
types, duplicate keys, finite values and declared nonnegative/count constraints.

The next views first compare how often sensors and permissions are present, then ask how
often pairs co-occur. Neither view assigns a causal or predictive meaning to absence.''',
'01.9':'''{{chart:raw_coverage}}

Recognized sensor presence is lower in the suspicious class across these observed sensors,
while the direction for permissions is different. Each printed percentage uses its own
class denominator, so the 14,722-to-646 class imbalance does not dominate the display.
The differences motivate retaining presence indicators alongside nested statistics; they
are not rules for labeling a session or evidence that a permission caused suspicious activity.

{{chart:cooccurrence}}

Jaccard similarity divides joint presence by presence in either member of a pair. Values
below one show that the source identities are not exact duplicates, even when their reporting
rates look similar. Keeping separate sensor and permission identities can therefore preserve
information that a total count alone would lose. Whether that information improves ranking
is a model-evaluation question, addressed later without selecting features from this heatmap.''',
'01.10':'''## 6. Preserve two time sources whose relationship is uncertain

The timestamp is explicitly UTC, whereas the structured `hour_of_day` field has no supplied
timezone semantics. They match in only 616 of 15,368 training rows and 207 of 4,428 stream
rows with usable timestamps. Every account shows more than one modulo-24 offset, so a fixed
per-account timezone correction would be an unsupported reconstruction.

The line plots show the distributions and label their peaks. The purpose is to decide how
to represent the two sources, not infer that disagreement proves spoofing.''',
'01.11':'''{{chart:temporal}}

The peak locations differ between the UTC-derived and structured hour views, and the offset
is not concentrated at one universal correction. We therefore retain the structured hour
independently and derive cyclic UTC hour/weekday features from valid timestamps. One field
does not overwrite or repair the other. Missing UTC remains explicitly missing; the source
generator's underlying time semantics are still uncertain.''',
'01.12':'''## 7. Represent permissions as a set with identifiable members

Ten known permission tokens appear in the supplied files. Their observed ordering is tidy,
but ordering should not become a predictor: two clients can grant the same set in different
orders. The implementation normalizes and deduplicates valid tokens, retains known identities
as binary flags and counts distinct valid tokens, including unfamiliar ones.

A blank field is represented as missing, rather than a known empty set. Unknown-only input
does not by itself make a session eligible. These policies retain information without
inventing security meanings for token names or expanding the fitted schema during serving.''',
'01.13':'''## 8. A normalized client version can still act as an account proxy

Three client-string layouts encode the same version structure. Parsed OS and channel agree
with the structured fields throughout the supplied data, so duplicating those copies would
add redundant predictors. Major, minor and patch components are available as canonical values;
parsed environment fields instead support consistency checks.

All version components are constant within each training account. Excluding raw account IDs
therefore does not remove every account-specific proxy. This is a reason for account-disjoint
evaluation and simpler-representation comparisons, not proof that a fitted model memorizes
accounts. Notebook 03 compares full version, no UA and major-only alternatives.''',
'01.14':f'''## 9. Count independent account support, not just positive sessions

The dataset contains {A['integrity']['train']['labels']['1']:,} suspicious sessions, but
{A['accounts']['top6_positives']:,} of them ({A['accounts']['top6_share']:.2%}) belong to six
accounts. Only {A['accounts']['outside_top6_positives']} positives remain across the other
48 positive-containing accounts. The next figure separates this concentration from the
question of how much each feature varies between accounts.''',
'01.15':'''{{chart:account_dependence}}

UA major has 100% between-account variance because it is constant inside every training
account; `noise_a` is also highly account-dependent, at about 93.8%. In contrast, variation
in retry count is mostly within accounts. These distinctions help explain why a model can
look strong at session level yet transfer less well to a new account population.

Oversampling can change the optimization objective but cannot create new independent
positive accounts. We therefore keep grouped evaluation and explicitly inspect the sparse
outside-dominant-account results. The inverse-Simpson concentration descriptor in the table
is not a formal effective sample size or confidence interval.''',
'01.16':'''## 10. Describe training–stream differences without hidden labels

The stream comes from different accounts, so a distribution difference can reflect account
composition, collection behavior or another unobserved cause. The retained audit compares
numeric shapes, missingness and category support; the next four examples print their exact
medians and finite sample sizes. Their histograms use training-range bins, with out-of-range
tail counts retained in the source report.''',
'01.17':'''{{chart:train_stream}}

These input differences are operational reasons to monitor new traffic, not evidence about
the stream's fraud prevalence or classifier accuracy. The unlabeled stream did not fit
medians, vocabulary or model selection. A changed histogram also does not establish concept
drift, which would concern the relationship between inputs and labels. Notebook 06 returns
to this distinction when it evaluates reference-relative distribution warnings.''',
'01.18':'''## 11. Separate label association from account dependence

The same feature can have a marginal relationship with the suspicious label and still
vary mainly between accounts. The following illustrative subset puts those two descriptive
views next to each other. Direct labels make the magnitude and sign visible without turning
the figure into a ranking of fitted feature importance.

{{chart:highlights}}''',
'01.19':'''Sensor consistency has a marginal Spearman correlation of about −0.324 and handshake
duration about +0.304. Their between-account variance shares are 83.3% and 58.5%, so a
whole-dataset association may partly reflect which accounts contribute observations.
Retry count has a similar positive association (+0.262) with a lower between-account share
(19.2%); that is a different diagnostic pattern, not proof of better generalization.

UA major and `noise_a` warrant proxy caution, while low marginal correlations for sensor
and permission counts do not establish uselessness: conditional or nonlinear information
can remain. Within-account Pearson correlation and outside-six Spearman correlation in the
table are separate views, not interchangeable estimates. Only 63 positives remain outside
the dominant six accounts, so this retrospective sensitivity analysis is neither a new
test set nor a feature-removal rule.''',
'01.20':'''## 12. Choose validation to match the unseen-account question

If sessions from one account appear in both training and validation, the model can benefit
from patterns specific to that account. That is a poor test of the supplied stream, whose
accounts are different. With 583 of 646 positives coming from just six accounts, this risk
matters more than a balanced count of positive sessions on each side.

The table compares the split designs studied before classifier evaluation. The first diagram
uses invented account tiles to explain row splitting versus grouping; it is not a measured
random-split result. The selected three-fold StratifiedGroupKFold split (shuffle, seed 42)
keeps each account on one side within a fold. The second figure shows the actual positive-account
support in those folds. Grouping tests account transfer; it does not create an untouched test,
remove every proxy or establish future-time performance.''',
'01.21':'''{{chart:split_composition}}

Three grouped folds preserve all original validation rows, keep account overlap at zero and
retain two dominant positive accounts in each validation partition. Yet the number of
positive-containing validation accounts is 11, 19 and 24. Similar prevalence or similar total
account counts therefore does not mean equal difficulty or equal independent support.

Preprocessing is fitted inside each training partition, and validation retains its original
class distribution. The resulting metrics are grouped **development** evidence: labels and
the same folds informed subsequent choices, so they are not an untouched test or future-time
guarantee. Fold SD describes the three values; it is not a statistical confidence interval.''',
'01.22':'''## 13. Carry these findings into the implementation

The feature contract follows from three observations: raw sources contain meaningful internal
structure, missingness has more than one cause, and account dependence limits what session-level
patterns can establish. The implementation consequently uses typed canonical slots, separate
source-state metadata, eligibility before imputation and training-only fitted transforms.
It does not manufacture telemetry or let identity/operational metadata become predictors.

The canonical dictionary contains 69 slots. The selected major-only classifier later retains
67 predictive slots while continuing to validate all 69; notebook 02 explains the transformations
and notebook 03 explains the selection. Unknown physical sensor units, permission-blank semantics,
time-source provenance and future account transfer remain limits, rather than convenient assumptions.

Sources: [retained audit](../reports/phase1/audit.json), [split study](../reports/phase1/splits.json),
[feature contract](../docs/feature_contract.md) and [audit implementation](../analysis/audit.py).
Run `make walkthrough-notebooks` in the pinned experiment environment to execute this aggregate-only
edition. Original report figures and numerical evidence remain unchanged.''',

'02.title':'''# From a raw session to a trustworthy model input

The data audit showed why feeding raw strings directly to a classifier would lose useful
structure and why dropping every damaged row would lose recoverable sessions. This notebook
follows the production feature path: validate identity and source states, extract typed values,
decide eligibility, then reuse training-fitted preprocessing.

All individual rows below are invented teaching fixtures. Observed dataset counts come from
retained public aggregates. Small synthetic preprocessors are fitted to expose the mathematics;
no classifier or actual-data transform is fitted. The full-version layouts are explained as
reference representations, with the selected major-only layout distinguished where relevant.''',
'02.overview':'''## 1. Turn data observations into explicit boundaries

Eight sensor types, ten permission tokens and three equivalent client layouts require more
than generic numeric conversion. The two time fields need independent provenance, and each
session needs an eligibility decision before an imputer can manufacture a complete matrix.
The summary below connects retained findings to those design choices.

The diagram is conceptual; the cells execute the actual feature and preprocessing functions,
while the classifier interface itself is not run in this notebook.''',
'02.overview_after':'''Training and inference call the same feature extraction code, so a session is interpreted
the same way in both places. That code reads values and records whether each source was
valid, missing or damaged; it learns nothing from the dataset. A separate preprocessing step
learns medians, scales and category vocabulary from training rows, then reuses them at inference.
IDs and parser diagnostics remain metadata alongside the model inputs.''',
'02.raw':'''## 2. Inspect a synthetic session at the real input boundary

The fixture includes valid zeros, repeated permissions and expected missing measurements.
Its training label is metadata, never an extractor input. Read the raw fields beside their
parsed values: a CSV column is a source of information, not necessarily one model feature.''',
'02.raw_after':'''The raw session has 24 serving fields, yet its structured sources expand into 69 typed
canonical slots. Session/account IDs support output accounting and grouping; neither is a
predictor. Strict header validation permits reordering but rejects missing, duplicate or
unexpected columns. That prevents a wrong dataset from being silently interpreted as a
correct schema with many missing measurements.''',
'02.dictionary':'''## 3. Read values together with their source states

The worked view below follows the four examples through the record-level decision.
Missing values are filled only after a session has enough real information to be scored.
Imputation can complete a vector; it cannot make an empty or invalid session trustworthy.

The complete dictionary of 69 named values, including 33 from sensor JSON, remains at the
end of the notebook. Those counts describe the representation, not feature importance.''',
'02.focus':'''### Four examples to keep in mind

A measured zero stays zero. An expected blank and damaged text both become NaN, but their
source states explain why the value is unavailable. Other valid information keeps these
sessions eligible. In contrast, an unknown-only payload can yield a finite sensor count
without making an otherwise empty session usable. Read the value and the source state together.''',
'02.reference':'''## Reference: complete feature dictionary and canonical vector

These tables retain all 69 named slots, source paths, types, constraints and ablation
dependencies. The final view is the complete synthetic held-out vector used in section 8.
They are reference material; the focused examples above carry the main explanation.''',
'02.dict_numeric':'''### Structured numeric values

Fifteen supplied numeric measurements retain their own units and meanings. Finite zero is
an observed value, while invalid text becomes missing with an issue. Count fields have integral
constraints, and explicitly defined nonnegative measurements are checked accordingly. The names
`noise_a/b/c` do not justify removing them or assuming that they are independent random noise.''',
'02.dict_category':'''### Structured categories

Connection type, OS family and build channel become normalized nullable strings. A source
literal such as connection `unknown` remains a category rather than being confused with a
blank. The fitted encoder later distinguishes missing categories from unseen nonmissing ones.''',
'02.dict_sensor':'''### Sensor coverage and independent statistics

The sensor source contributes a recognized-key count, eight presence flags and 24 separate
mean/variance/sample-count values. Presence and nested values answer different questions:
a sensor can be recognized even when one statistic is invalid. Means and variances from
different sensors are not summed because their physical units are unspecified.''',
'02.dict_time':'''### UTC time cycles

UTC hour and weekday each become sine/cosine coordinates, using periods 24 and 7 with Monday
as weekday zero. The structured hour remains separate. Cycles preserve adjacency at midnight
without asserting a timezone relationship or an absolute-date trend.''',
'02.dict_permission':'''### Permission-set identity and size

Ten fixed known-token flags retain permission identity. A separate count records all distinct
valid tokens, including unknown ones, without adding new schema columns during inference.
Token order and duplication should not change the representation.''',
'02.dict_ua':'''### Client-version components

The parser retains major, minor and patch as three canonical values after recognizing a
complete supported layout. Parsed OS/channel are consistency metadata rather than duplicate
predictors. All three version slots remain validated even though the selected model later
uses only major version as a predictor.''',
'02.structured':'''## 4. Exercise each source parser before composing a model matrix

The first fixtures separate a valid zero from an ordinary blank, malformed numeric text and
an invalid count. This distinction matters because zero may be informative, while a damaged
token must not become a plausible measured zero. The table comes from the shared extractor.''',
'02.structured_after':'''Expected blanks and damaged text can both produce NaN, but their source states and issue
codes differ. Values are not clipped or repaired into an undocumented valid range. Valid
numeric siblings survive another field's error, allowing the later eligibility check to
consider the substantive information actually present.''',
'02.sensor':'''### 4.1 Recover only what valid sensor structure supports

A genuinely empty JSON object means known empty coverage; a missing or truncated payload
does not. Valid JSON with one bad nested statistic can preserve the other statistics and
sensors. Unknown keys do not expand the predictor dictionary or count as recognized coverage.''',
'02.sensor_after':'''These examples show why one missingness flag for the entire JSON string would be too coarse.
Valid zero statistics survive and partial damage affects only the relevant slots. An
unrepresentable exponent now leaves valid siblings intact; excessive nesting invalidates
the sensor payload without reconstructing it. This parser correction is recorded in the
[compatibility ledger](../artifacts/compatibility_rebinding.a20.json). Unknown-only and genuine-empty payloads can have identical
numeric count/flag values but different substantive source states, which eligibility must inspect.''',
'02.time':r'''### 4.2 Encode cyclic time without repairing the structured hour

For UTC hour h, the two coordinates are sin(2πh/24) and cos(2πh/24); weekday uses the same
construction with period 7. Equal UTC instants in different explicit offsets must yield
equal coordinates. The circles below label meaningful hours/days rather than every numeric
coordinate, making the wraparound relationship visible without clutter.''',
'02.time_after':'''The first two fixture timestamps normalize to the same UTC time. The offset-boundary example
lands on the preceding UTC day, while the independent structured hour stays 23. The circles
illustrate the implemented transform, not a relationship with fraud labels. A timestamp
without timezone information remains invalid rather than inheriting an assumed local zone.''',
'02.permissions':'''### 4.3 Normalize a set while preserving unfamiliar valid tokens

The parser validates token grammar, removes duplicates and ignores ordering. Valid siblings
survive malformed tokens. Blank input is represented as missing, while an unfamiliar valid
token can increase distinct count without creating a new fitted column.''',
'02.permissions_after':'''Reordering or duplicating known permissions leaves the vector unchanged. Unknown-only
tokens produce finite counts but do not establish recognized substantive information on
their own. This prevents a convenient count from making an otherwise unusable session
eligible, and avoids interpreting a permission name as inherently suspicious.''',
'02.ua':'''### 4.4 Recognize equivalent client layouts without overwriting other sources

Normalization handles supported case and spacing differences, then matches an entire layout.
The version is preserved when valid; a conflicting parsed OS/channel produces metadata rather
than a guessed correction to structured fields. Missing structured categories are not filled
from another source with an uncertain authority relationship.''',
'02.ua_after':'''The three supported layouts all yield version 4/6/6 in these fixtures. Conflicting environment
metadata does not destroy a valid version or overwrite structured values. Retaining that
parser fidelity allows representation choices to be evaluated separately: the final model
uses major only, but the raw interpretation and 69-slot validation contract stay unchanged.''',
'02.eligibility':'''## 5. Decide whether a record contains enough observed information before imputation

An eligible record needs a usable first-occurrence identity and at least one substantive
observed source. A non-NaN-cell count is insufficient: unknown-only sources can produce
counts or flags without recognized information. The next fixtures use the real identity
policy and source-state gate, including a failed first occurrence followed by its duplicate.''',
'02.eligibility_after':'''The unknown-only row is refused even though it has finite count/presence values. The failed
first occurrence also reserves its original ID, so a later duplicate cannot replace history.
No fake identity, deduplication or imputation can turn those failures into a scoreable record.
Clean/recovered/failed describe input quality and terminal handling, not normal/suspicious labels.''',
'02.actual':'''## 6. Check whether these semantics retained the supplied records

The following counts describe the retained extraction verification: 15,368 training rows
and 4,430 stream rows, each with 69 canonical slots. No private rows or original CSV are
opened here. We first separate issue records from missing cells, then compare coverage by
source group, because those denominators answer different questions.''',
'02.actual_counts_after':'''Training had no issue records under the validators; ordinary battery/consistency blanks
remained expected missingness. The stream had eight recovered feature-stage records, two
for each damaged-field type. All original rows retained eligibility. A large sensor-statistic
NaN total therefore must not be read as an equally large number of damaged sessions.''',
'02.actual_states_after':'''Recognized sensors are present in roughly 62% of training records. Their absent statistics
explain much of the sensor group's missing-cell percentage, whereas only two stream payloads
lose trustworthy sensor coverage through invalid JSON. The printed percentages make those
small training–stream differences visible while keeping the denominators explicit.

The engineering implication is to preserve absence, unknown coverage and partial damage
separately, not reject a row at an arbitrary missing-percentage threshold. Synthetic partial
recovery remains necessary to exercise cases not observed in these particular supplied files.''',
'02.recovery':'''### 6.1 Explain the eight damaged cases without exposing private sessions

The synthetic equivalents below blank a timestamp, truncate JSON or corrupt one numeric token.
They show which canonical values disappear and which substantive sources survive. The stacked
coverage view then summarizes the actual retained feature-stage counts; it is not a newly
executed classifier replay.''',
'02.recovery_after':'''The narrow recovered segment represents eight stream records, not zero. Direct text reports
4,422 clean, eight recovered and zero ineligible records so that the small segment does not
vanish from interpretation. All 4,430 remain feature-eligible, but this stage produced no
risk scores. Notebook 04 demonstrates genuine incremental scoring, and notebook 03 separately
shows that successful recovery can still be accompanied by a ranking loss under corruption.''',
'02.policy':'''## 7. Fit representation only on training information

The same source values can require different model-ready representations. Logistic Regression
and MLP use median imputation, fixed missing masks, scaled numeric values and one-hot categories.
Random Forest omits scaling; histogram gradient boosting retains native numeric NaN and does
not add those masks. Dummy needs only a compatible constant input after eligibility.

This is an end-to-end approach comparison: regularized/gradient-based optimization is sensitive
to scale, whereas tree thresholds do not need the same rescaling. Differences in later metrics
cannot be attributed to model family alone while ignoring its preprocessing.''',
'02.policy_after':'''The tiny synthetic training fixture includes all contract-known structured categories, giving
13 one-hot columns without consulting stream vocabulary. Battery level and barometer mean
are all missing in this fixture's training rows, which lets held-out observed values test
the fallback policy. Every fit in this section is preprocessing-only; none trains a classifier.''',
'02.impute':'''### 7.1 Fill a gap without pretending it was observed

An observed handshake of 6 ms and a missing handshake filled with the training median can
both become 6. A binary missing-value indicator keeps them distinguishable: zero for an
observation, one for a gap. These fixed masks also preserve columns that were entirely
missing in training. If no training median exists, missing positions use zero as a fallback,
not as a recovered measurement.

Logistic Regression and MLP then use StandardScaler: subtract the fitted training mean and
divide by the training population standard deviation (ddof=0); constant columns use scale one.
Masks remain unscaled. The figure reads the actual synthetic RF/LR transforms.''',
'02.impute_after':'''Observed handshake values 2, 6 and 10 ms give median 6. The missing training value becomes
6 with mask one; the imputed four-value mean is 6 and scale is √8 ≈ 2.8284. The two middle
standardized zeros have different source states, so the mask preserves information that the
scaled values alone would lose. The signed bar labels make that distinction visible.

All-missing battery/barometer training columns use fallback only where missing. Held-out
observed values 0.8 and 9 survive with mask zero. Median substitution is a simple representation
choice, not recovered ground truth; missing masks can also learn collection artifacts.''',
'02.encoding':'''### 7.2 Keep missing and unseen categories distinguishable

The encoder learns a sorted training vocabulary and reserves a missing column even when training
contains no missing values. A missing category activates that column. An unseen, nonmissing
category activates no column under `handle_unknown="ignore"`, preserving width without learning
from inference. The small heatmap prints every binary cell because the block is easy to read.''',
'02.encoding_after':'''Observed Wi-Fi, missing and unseen inputs produce different one-hot patterns. The all-zero
unseen block means that category identity was not represented in the training vocabulary,
not that the source was missing. This loses specific unseen identity but avoids inference-time
refitting and dimensional drift. Three categorical source slots expand to 13 columns in the
demonstrated fixture and retained development folds.''',
'02.matrices':'''## 8. Compare actual values, not only matrix dimensions

The focused blocks below show how one synthetic held-out input changes through imputation,
missing masks, scaling and categorical encoding. The complete 69-slot vector is kept in the
reference at the end. The dimension chart describes the original full-UA preprocessing study;
the selected major-only classifier has a separate 141-input layout.''',
'02.matrices_after':'''The full-UA LR/RF/MLP layout has 145 inputs: 66 values, 66 fixed masks and 13 category columns.
Histogram gradient boosting has 79: 66 native-NaN numeric values plus 13 categories. Dummy has
one constant input. A NaN in the cross-model display may therefore mean either retained missing
data or a column absent from that model's schema; inspect the named block before interpreting it.

The final major-only LR later uses 141 inputs: 63 non-UA values, 63 masks, 13 categories, scaled
major and its mask. All 69 canonical slots are still validated. This separates source semantics
from the chosen predictive projection; the older 145-input result remains correct for its context.''',
'02.counterfactual':'''### 8.1 A complete numeric matrix cannot establish eligibility

The counterfactual transformer call below shows that imputation can construct numbers from
an otherwise empty input. Production refuses that record earlier, before the classifier can
consume it. A syntactically compatible matrix is therefore not evidence of a usable session,
and preprocessing does not change its identity or source-state metadata.''',
'02.folds':'''## 9. Let validation remain unfamiliar to preprocessing

Suppose validation contains an unseen category or unusually large values. If its rows help
choose the vocabulary or median before the split, preprocessing has already seen part of
the population it is meant to face for the first time. No label is needed for that leakage.

Each fold therefore fits its imputer, scaler and encoder on training rows alone. Account
grouping addresses a different problem: which sessions may share a partition. Both rules
are needed, and every comparison uses the same validation rows and original class distribution.''',
'02.fold_check':'''The two-row diagram contrasts training-only fit with a leaky fit-before-split workflow.
The next negative control changes only held-out numeric/category values, then checks that
the fitted training state is unchanged. This is a small executable illustration of leakage
prevention, not a rerun or repair of the retained actual partitions.''',
'02.fold_after':'''Changing synthetic held-out values leaves the training medians, scales and vocabulary intact.
The retained actual checks cover three folds and five preprocessing approaches, with an
independent training-only repeat for each. Validation positive-containing-account counts are
11, 19 and 24 despite fairly similar positive-session totals, reinforcing why fold variability
needs a support-aware interpretation. These remain development partitions, not an untouched test.''',
'02.parity':'''## 10. Keep training and serving interpretations aligned

A correct notebook transform is not enough if serving constructs its inputs differently.
Here both routes call the same extractor, keep metadata outside the predictors and build
the same ordered, typed feature frame. The fitted transform is reused without learning
anything from the new session. The example compares a batch with separate single-session
calls, then reads the recorded checks on the supplied datasets.''',
'02.parity_after':'''Provenance tells a controlled ablation what to remove. Dropping sensor means while keeping
sensor presence or missing masks would leave sensor information behind; dependent encodings
must go as well. Structured consistency, structured hour and OS/channel remain independent
sources even when a redundant raw group is removed.

These checks establish feature/preprocessing parity, not classifier-score parity or delivery
guarantees. The later artifact and streaming checks cover those separate boundaries. Keeping
the distinction avoids treating a correct transformer as a fully verified service.''',
'02.tradeoffs':'''## 11. Carry a stable feature contract into modeling and serving

The implementation prioritizes a shared, explainable path over clever recovery. It keeps
valid siblings, preserves all-missing dimensions, refuses identity/substantive-information
failures before imputation and learns state only from training partitions. The cost is a
larger named representation and several distinctions that a single fill-and-cast operation
would hide. Those distinctions are intentional and exercised by the fixtures above.

Eligibility does not guarantee ranking quality, missing masks do not guarantee useful signal,
and account grouping does not remove every proxy. Notebook 03 follows with the retained model
comparisons; notebook 04 follows one session through genuine incremental output. The selected
major-only projection changes predictors while preserving this canonical interpretation.

Implementation: [features](../src/fraud_pipeline/features.py),
[validation](../src/fraud_pipeline/validation.py), [schema](../src/fraud_pipeline/schema.py) and
[preprocessing](../src/fraud_pipeline/preprocessing.py). Evidence:
[retained verification](../reports/phase2/verification.json). Run `make walkthrough-notebooks`
for this current edition; original historical generation targets remain developer tools.''',
}

F=read('reports/phase3/stage_a/results.json')['aggregate']
EN.update({
'03.title':'''# Choosing a model without losing sight of the streaming service

The aim is to rank suspicious sessions on accounts that training has not seen, then serve
those scores reliably. A larger AP is useful, but it does not settle recovery, account transfer,
operating-point behavior or runtime cost. This notebook connects those questions using retained
grouped-development evidence and the already fitted final artifact.

No experiment is rerun and no classifier is fitted here. Average Precision (AP) is the primary
rare-positive ranking metric; ROC-AUC and recall at a low false-positive rate provide other
views. The final choice is unweighted Logistic Regression with numeric UA major, whose rationale
will emerge from the comparisons rather than from an unexplained configuration ID.''',
'03.cv':'''## 1. Ask the evaluation to predict unseen accounts

Sessions from one account are dependent observations. A row-random split could put the same
account on both sides and reward account-specific shortcuts. The three frozen StratifiedGroupKFold
partitions instead keep account overlap at zero, preserving original rows and approximately
balancing positive sessions. The first chart prints exact account counts; the table also gives
session counts and positive support because those are not implied by the number of accounts.''',
'03.cv_read':'''The account totals are similar across folds, yet the positive-containing validation-account
counts are 11, 19 and 24. Zero overlap prevents direct account sharing; it does not make the
folds equally informative or remove every proxy association. Preprocessing was fitted only
inside each training partition and validation retained its natural distribution.

These are development folds used repeatedly during design, not an untouched independent or
temporal test. We therefore report descriptive variation and inspect difficult folds rather
than translate three fold values into a claim of statistical confidence.''',
'03.models':'''## 2. Compare fixed approaches before increasing complexity

Only about 4.2% of sessions are positive, so a model that always says normal would look
accurate while finding none of the suspicious sessions. The more useful question is whether
positives move toward the top of the score ranking. Average Precision (AP) summarizes precision
as recall increases, giving the main comparison a direct connection to rare-positive retrieval.

Dummy prior supplies a constant-score reference. Logistic Regression, Random Forest,
histogram gradient boosting and MLP use fixed settings. LR/MLP scale values and add missing
masks, RF omits scaling and HGB keeps numeric NaN, so this compares complete approaches.

AP uses `sklearn.metrics.average_precision_score`, weighting precision by increases in recall
rather than trapezoidal PR-curve integration. ROC-AUC gives another view of ranking. Empirical
recall at FPR≤1% uses validation labels, whole-tie rules and integer false-positive feasibility;
it is a diagnostic operating point, not a deployment threshold. Error bars show descriptive
fold SD, not confidence intervals.''',
'03.models_read':f'''The full-version Logistic Regression reference reached mean AP
{F['M02']['average_precision']['mean']:.4f}, while Dummy prior stayed near the positive
prevalence and had ROC-AUC 0.5. A linear model was therefore competitive enough to focus the
next questions on representation, imbalance and robustness rather than hyperparameter search.

This screen does not prove that LR is universally superior, and it uses the original full-UA
representation. A later change in input representation must not be credited to model family
alone. We keep the simple model as a strong, interpretable reference and examine where it fails.''',
'03.imbalance':'''## 3. Test imbalance treatments without changing validation

There are 646 positive sessions, but 583 come from six accounts. Class weighting or resampling
can change optimization emphasis; neither creates new independent positive accounts. Balanced
class weights used N/(2N_class); random oversampling/undersampling targeted a minority-to-majority
ratio of 0.25. Preprocessing learned from the original training rows before training-only
weighting or resampling, while validation stayed untouched.

The signed bars compare each treatment with its own family's original-distribution reference.
Zero labels identify the references, and a positive sign means an AP improvement rather than
a relative percentage increase.''',
'03.class_read':'''Most treatments reduced mean AP. LR random oversampling was the exception, with a small
increase of +0.0020 AP; balanced LR weights and undersampling changed AP by −0.0235 and
−0.0177. All three HGB treatments declined, by about −0.0484 to −0.0614 AP.

The small LR oversampling gain was not ignored, but it did not establish a decisive advantage
across account support, low-FPR behavior, corruption and serving cost. The project retained
the original unweighted objective while examining the representation itself. This is a
multi-criterion engineering choice, not a claim that every imbalance treatment failed or
that a tiny mean difference is statistically significant.''',
'03.ablation':'''## 4. Ask which raw-source information is helping, then simplify UA

Controlled ablation removes an entire source and its dependent masks/encodings while checking
that validation coverage is retained. The table uses full source information as the reference;
structured-only, no sensors, no UTC cycles, no permissions and no UA are named comparisons.
These measure conditional incremental contribution, not causality or universal feature importance.

Removing all UA was promising, so the next comparison asks whether a simpler representation
could preserve information from that source. “Full UA” uses major/minor/patch, “no UA” removes
UA predictors, “numeric major” retains only a scaled major value and mask, and “one-hot major”
uses a category expansion. Internal IDs remain only for report traceability.''',
'03.ua_read':f'''Simplifying UA improved mean AP from {AP('F01-I00'):.4f} with full version to
{AP('U01-I00'):.4f} with numeric major, an absolute change of
{AP('U01-I00')-AP('F01-I00'):+.5f} AP. Removing UA entirely reached
{AP('F05-I00'):.4f}: the selected numeric-major configuration leads it by only
{AP('U01-I00')-AP('F05-I00'):.5f} AP. The star highlights the selected configuration,
not a claim of statistical superiority; error bars are descriptive fold SD.

Major-only UA retains meaningful treatment of the client source with a simple 141-input
layout, while avoiding fine version detail. The results are consistent with the hypothesis
that excessive detail can encourage account-specific associations, but do not causally prove
that mechanism. The selected model is not best on every retrospective low-FPR subgroup view,
and UA major itself remains account-dependent. The paired table shows a slight AP decline
in fold 1 and most of the reference improvement in fold 2. Keeping major version was a small
representation choice, not a solution to account generalization.

The outside-six table gives the selected model's exact evaluated support. Constant-score AP
equals positive prevalence in each subset: about 0.265%, 0.412% and 0.606%, far below the full
population's prevalence. AP therefore changes with both ranking and population composition;
the overall-to-subgroup AP gap is not a pure estimate of generalization loss. AP ranges from
0.0481 to 0.3700 across these folds with only 13, 20 and 30 positives. Ranking above a constant
score does not resolve this sparse, retrospective evidence or establish reliable transfer.''',
'03.weights':'''## 5. Test whether reducing positive-account concentration improves transfer

One further weighting design directly redistributes positive objective mass. Negative sessions
keep weight 1; a positive session receives 0.5 + 0.5N_pos/(A_pos × n_pos,account), computed
from its training fold only. This preserves total positive/negative mass while reducing the
dominant accounts' share. The fixed mixture was not tuned after seeing results.

The chart and objective-mass table answer different questions: did the intended redistribution
occur, and did it improve validation ranking? These are retained results from three fold fits,
not new fits in the notebook.''',
'03.weights_read':f'''The weighting changed the objective as intended, but mean AP fell from
{W['U01-I00']['overall']['average_precision']['mean']:.4f} to
{W['U01-W15T']['overall']['average_precision']['mean']:.4f}; low-FPR recall and all four
tested corruption AP comparisons also regressed. A small improvement in outside-six AP was
insufficient to offset those losses, so unweighted major-only LR remained selected.

The outside-six threshold table needs careful scope: at overall-fold diagnostic thresholds,
selected versus reference TP/FP totals were 16/102 versus 15/122 across 63 positives.
Subgroup-specific thresholds give different counts, and one view slightly favors the reference
in true positives. Neither is a serving threshold, independent test or proof of resolved transfer.
Redistributing objective mass was a useful negative result, not an invitation to keep searching.''',
'03.corruption':'''## 6. Separate recovery coverage from ranking under damage

A service can emit a genuine recovered score and still rank damaged inputs less well. Four
controlled scenarios separately blanked UTC, truncated sensor JSON, corrupted handshake or
corrupted retry count. Each passed through the raw extractor and the same fitted fold model;
no transformed-coordinate masking or refit changed the comparison.

Both AP values and the selected-minus-reference difference are printed for every scenario.
This is a limited stress test, not an estimate of how often production corruption occurs.''',
'03.corruption_read':f'''The selected model had higher mean AP in all four tested scenarios. The largest gain was
for malformed handshake: {T['U01-I00']['corruption']['invalid_handshake']['average_precision']['mean']:.4f}
versus {T['F01-I00']['corruption']['invalid_handshake']['average_precision']['mean']:.4f},
an absolute difference of
{T['U01-I00']['corruption']['invalid_handshake']['average_precision']['mean']-T['F01-I00']['corruption']['invalid_handshake']['average_precision']['mean']:+.4f} AP.
Even the selected model falls below its clean-input AP when handshake is lost, so full score
coverage must not be mistaken for preserved predictive quality.

These results support the chosen representation under these four individual corruptions.
They do not establish robustness to combinations, arbitrary malformed inputs or a different
account population. A small positive blank-timestamp difference is descriptive, not evidence
that deleting timestamps is generally beneficial.''',
'03.final':'''## 7. Package the chosen configuration without reusing a validation-fold model

The final choice balances ranking, difficult-fold behavior, retained four-source treatment,
tested corruption, low complexity and serving feasibility. One fresh full-training preprocessor
and LR fit used all 15,368 eligible training sessions with fixed settings. No validation-fold
bundle was promoted and no training-score metric is presented as generalization evidence.

The manifest below exposes the actual release, parameters and named 141-input layout. Serving
loads this artifact without fitting, weighting, resampling, calibration or threshold selection.''',
'03.end':f'''## What this selection establishes—and what remains uncertain

The selected grouped-development means are AP {AP('U01-I00'):.4f}, ROC-AUC
{T['U01-I00']['overall']['roc_auc']['mean']:.4f} and recall at FPR≤1%
{T['U01-I00']['overall']['recall_at_fpr_le_0.01']['mean']:.4f}. They justify a simple,
reproducible candidate for this prototype, not an accuracy promise on the hidden stream.
Outside-six mean AP is {T['U01-I00']['subgroups']['outside_dominant_six']['average_precision']['mean']:.4f};
its much lower prevalence, large fold variation and sparse retrospective support need to be read together. Repeated development selection, account-dependent UA,
no untouched/temporal test and uncalibrated scores remain central limitations.

The next notebook asks whether that fitted function is delivered incrementally and honestly
under failure. Sources: [family screen](../reports/phase3/stage_a/review.md),
[class treatments and ablations](../reports/phase3/continuation/review.md),
[UA comparison](../reports/phase5/a14/review.md), [weighting result](../reports/phase5/a15a/review.md)
and [final artifact](../reports/phase5/release/review.md). Reproduce this reading with
`make walkthrough-notebooks`; no private inputs or classifier fits are required.''',
'04.title':'''# Delivering one session's score before the stream has finished

A correct fitted model is only useful if the application can ingest, score and expose results
incrementally. This notebook follows small fictional sessions through the real streaming
coordinator and committed artifact, including damaged and ineligible records.

The small fictional replay exercises delivery and accounting; its score magnitudes are
boundary-test outputs, not an example of the real score distribution. Notebook 05 examines
the full-stream correctness and performance evidence. No classifier is fitted here.''',
'04.architecture':'''## 1. Separate arrival from scoring, and make the waiting explicit

Reading a session and scoring it take different amounts of time. A bounded FIFO lets the
producer read ahead by a limited amount while one worker scores in order. When that buffer
fills, the producer waits rather than dropping a record. It absorbs bursts; it neither makes
the worker faster nor stores work durably.

The worker validates and extracts each record, then writes and flushes its result. The main
coordinator loads the trusted artifact once, starts and joins the threads, preserves the first
root error and writes the summary. Training and serving use the same feature code. The
[README architecture](../README.md#architecture-and-inference-lifecycle) shows these components;
section 5 tests the behavior that the diagram alone cannot prove.''',
'04.logical':'''## 2. Preserve logical record boundaries and source order

A quoted JSON field can contain newlines, so one physical line is not necessarily one session.
The strict CSV reader validates headers and yields one-based logical record indices in original
order. A wrong-width record with a known boundary can fail individually; lost CSV boundaries
are an input-system error. Event timestamps are features, not the replay pacing clock.

The following fixture makes this concrete: a multiline sensor field still produces one logical
session. No source sorting or reconstruction is needed.''',
'04.outcomes':'''## 3. Keep “damaged but scoreable” separate from “must not be scored”

Expected missingness alone can stay clean. Unexpected damage can yield a recovered score
when genuine substantive information survives; identity failures or unknown-only input cannot
gain eligibility through imputation. The synthetic replay below deliberately includes four
field corruptions and four ineligible cases, including a duplicate of an earlier failed ID.

Read quality separately from risk: clean/recovered/failed describe handling, not whether the
session is fraud. A failed row has an empty risk field and never enters the classifier.''',
'04.accounting':'''## 4. A computed score is not yet a delivered score

The worker can finish prediction and then fail while writing the CSV. Counting only model
calls would hide that lost result. `scores_computed` therefore counts predictions, while
`scored` advances only after a score row is written and flushed. `finalized` includes both
scored and failed rows; `unfinalized` exposes accepted records that have no completed output.

The replay above delivered one clean and four recovered scores, plus four failed rows:
five genuine scores across nine finalized records. Exit 3 means it finished with failed records,
not a fatal application error. Completion also requires EOF and no root error; matching totals
alone do not prove that all input was read.''',
'04.incremental':'''## 5. Can a score be read before the producer is allowed to finish?

A CSV full of scores at the end could still have come from batch prediction. To test
incremental delivery, the next example closes a gate after the first record: the producer
cannot reach EOF until the controller releases it. The controller reads a flushed score
while that gate is still closed, then lets the producer finish.

The diagram follows this dependency, using illustrative event positions rather than measured
timings. The table contains the executed witness: one visible row and producer EOF false
at the observation. Temporary fixture files stay outside the repository.''',
'04.backpressure':'''## 6. Use bounded waiting instead of dropping a full-queue record

A queue-only exercise next fills capacity one, observes the second nonblocking put raise
`Full`, dequeues the first item and then accepts the same second record. It isolates the
buffer behavior without inventing terminal scores. In the real producer, timed cooperative
puts wait for space, while pacing restarts after successful enqueue so queue blocking does
not accumulate a later catch-up burst.''',
'04.lifecycle':'''## 7. An empty queue can still have one more record coming

Imagine the worker checks the queue just before the producer puts its final record. The
queue looks empty; a moment later the producer signals completion. If the worker combines
those two observations and exits, it leaves accepted work behind.

After learning that the producer is done, the worker therefore tries the queue again. Only
this fresh `Empty` means there is no pending record and no future enqueue. The code below
shows that second check. Separate completion, stop and abort signals also avoid trying to
push a shutdown sentinel into a full queue.

Graceful interruption stops ingestion and drains healthy accepted work. A fatal model or sink
error instead aborts and preserves the first root cause and partial counts. Cancellation is
cooperative: it cannot force an indefinitely blocked native call or external I/O to return.''',
'04.end':'''## 8. Make restart and failure observable

New run directories prevent silent overwrite or append. Restart is a new replay from the
beginning, not checkpoint/resume. Logs omit raw telemetry and unnecessary identities, while
summary counters, EOF and root-error information expose incomplete work. Per-record flush
helps inspection but is not fsync, durable delivery or exactly-once processing.

Startup rejects missing, corrupt or incompatible artifacts instead of fitting, repairing or
silently falling back. The full-version reference is an explicit `MODEL_DIR=artifacts` choice.
Joblib remains a trusted-input format: matching hashes do not authenticate a malicious publisher.
The bounded queue also does not bound the exact unique-session identity set on an infinite stream.

Sources: [streaming contract](../docs/streaming.md), [loader lifecycle](../docs/release_artifact.md)
and [retained verification](../reports/phase5/release/review.md). Run `make walkthrough-notebooks`
for these synthetic demonstrations. Notebook 05 next separates correctness evidence from
operational measurements.''',
'05.title':'''# Making performance claims that survive a boundary check

Coverage, numerical parity, predictive ranking and operational speed answer different questions.
This notebook first checks what the retained replays delivered, then traces performance work
from component diagnosis to matched application measurements. It reads public aggregates;
it does not rerun private replays, fault matrices, experiments or benchmarks.

A useful speedup needs a clear measurement boundary and unchanged predictions. The
comparison therefore includes both model-call latency and the waiting experienced by a
session in a full queue.''',
'05.reconcile':'''## 1. Check the output without relying on the application's own totals

A summary saying “4,430 scored” would not expose a duplicated session or the wrong score
attached to an ID. The offline checker rereads the source and computes batch scores, then
compares every output row: order, identity, multiplicity, quality, issue codes and score.
It uses rtol=atol=1e−12 and checks that the input, artifact and fitted state remain unchanged.
This separate checker was built within the project, not by an external reviewer.

The table summarizes six recorded matched-benchmark replays. Hidden stream labels are
unavailable: these checks establish correct delivery of the fitted model, not fraud accuracy.''',
'05.reconcile_read':'''Each run delivered all 4,430 rows: 4,422 clean scores, eight recovered scores and no failed
records, with EOF true and no pending work. Their largest score differences from offline
batch inference are around 10⁻¹⁵, far below the 10⁻¹² comparison tolerance.

Six runs repeat the same finite source, not 26,580 new independent predictive observations.
The eight recoveries establish coverage for those specific cases; they do not erase the
corruption-ranking losses seen in notebook 03. With correctness separated from speed, we
can now interpret the failure and timing evidence without making an accuracy claim.''',
'05.faults':'''## 2. A negative-case application exit can be a successful verification

The retained fault cases exercise queue saturation, concurrent root errors, sink failures,
the final-enqueue race, real SIGINT/SIGTERM and cleanup. Expected nonzero application exits
are part of the contract: a deliberately interrupted run should not claim complete success.
The verification passes when that behavior and accounting match the expectation.

The displayed core-only regression snapshot contains 421 tests; later integration added
monitoring/profile checks for a complete 520-test release. Those are different scopes, not
competing counts. Destructive power-loss testing and forced cancellation of uncooperative
native I/O are not established by either snapshot.''',
'05.profile':'''## 3. Identify where a single-session call actually spends time

The retained diagnostic measured validation/extraction, typed-frame allocation, fitted
preprocessing and classifier adaptation separately on a small warm workload. The chart
prints milliseconds directly so that the smallest operation does not disappear next to the
largest. Profiled extraction is shown as its own operation because instrumentation adds cost.''',
'05.profile_read':'''Typed-frame construction took about 37.08 ms per call and fitted preprocessing about
26.65 ms, compared with roughly 0.13 ms for the classifier adapter. That made Python/pandas
preparation and repeated validation more promising targets than changing the LR mathematics.
The profiled extractor was slower than its unprofiled version, illustrating measurement overhead.

These operations have separate, potentially overlapping boundaries. Adding their means would
not reconstruct an exact application latency, and the diagnostic is not a production capacity
benchmark. Its role is to justify where a localized optimization was attempted.''',
'05.optimize':'''## 4. Remove repeated preparation, keep the same checks

At roughly 0.13 ms per call, the classifier adapter was a small part of the measured work.
Frame construction and preprocessing took tens of milliseconds, making repeated preparation
the more useful place to look. The candidate transform had been checking values that its
base transform checked again. It now lets that base validate the 66 non-UA slots and checks
the three UA slots once, retaining names, types and joint sensor/permission constraints.

A later allocation change built numeric columns together and handled nullable strings more
efficiently. Neither change introduced a second parser. Checks compared values and dtypes,
transforms, rejection behavior, scores and fitted state. The paired plot shows the recorded
warm before/after calls on the same fitted fold models; the complete application is measured next.''',
'05.optimization_read':'''The before/after endpoints show a reduction in every retained fold. That supports the
diagnosis that repeated preparation work mattered while the exact transforms stayed equal.
The later allocation study reported a larger raw-to-score reduction, but it used a different
boundary and workload. Their percentages cannot be added or used as a full-service speedup.
The next comparison therefore measures the complete applications under one matched protocol.''',
'05.method':'''## 5. Compare complete applications under the same finite workload

Both releases replayed the original 4,430 rows with CPU quota one, one numeric-library thread,
queue capacity 64 and unthrottled arrival. Each had a 128-row host-cache warm-up followed by
three measured fresh processes in a predeclared order. Independent reconciliation occurred
outside the timing boundary.

The full-UA reference and selected major-only fast path differ in representation and
implementation, so the comparison measures their combined application difference rather than
isolating one code change. The chart labels throughput means and uses descriptive run SD bars.''',
'05.benchmark_read':f'''The selected application averaged {S['models']['U01']['throughput_scored_per_second']['mean']:.3f}
genuine scores/s versus {S['models']['A12']['throughput_scored_per_second']['mean']:.3f} for the
reference, a matched ratio of {S['matched_throughput_ratio_U01_over_A12']:.3f}×. Mean processing
time fell from {S['models']['A12']['processing_seconds']['mean']:.2f} to
{S['models']['U01']['processing_seconds']['mean']:.2f} seconds. That is a finite, instrumented
single-host operational result, not a production SLA or a new classifier-accuracy result.

Processing throughput excludes imports, artifact startup and summary writing; child CPU totals
include them. The table keeps startup and memory separate so those boundaries cannot be
silently exchanged. Next we ask whether a faster score also means a low-waiting end-to-end result.''',
'05.latency':'''## 6. Follow a session through waiting, scoring and delivery

A session may wait for space in the FIFO, wait behind earlier sessions, and only then be
scored and written. End-to-end latency starts after logical CSV parsing and includes that
enqueue blocking and queue wait. Worker time starts at dequeue and ends at primary CSV flush;
core inference measures extraction plus fitted preprocessing and classifier work inside it.

The panels separate millisecond inference from multi-second waiting. Each P50/P95 uses all
observations in one finite run; the displayed values average those per-run quantiles rather
than pooling records. These are different measurement boundaries, and independent P95 values
cannot be added to reconstruct an exact end-to-end P95.''',
'05.latency_read':'''The selected release's mean per-run inference P95 is about 41.96 ms, whereas end-to-end P95
is about 2,483.82 ms. Unthrottled ingestion fills the FIFO, so a session can wait behind many
others even when its own scoring call is faster. Reading only inference latency would hide
that operational experience.

Resource RSS and cgroup charged memory also have different accounting, including how shared
pages are charged. Neither finite memory observation proves constant memory for an infinite
stream: identity reservations still grow with unique IDs, even though queue and metric buffers
are bounded.''',
'05.sensitivity':'''## 7. A buffer changes waiting, not classifier service capacity

The retained 128-row sensitivity runs change queue capacity or add 20/s pacing. They illustrate
the effect of arrival/backpressure policy without choosing a new default or pretending to be
another full-stream benchmark. Direct labels make the queue-one and paced values visible
beside the much larger queue-256 latency.''',
'05.sensitivity_read':'''The large-buffer case reached end-to-end P95 around 4,758.5 ms, compared with 135.1 ms for
capacity one and 42.5 ms for paced arrival. Its queue peaked at 126 records rather than
increasing classifier service capacity. A larger buffer can absorb more pending work but
make accepted sessions wait longer; pacing below service capacity can keep the queue nearly empty.

These short demonstrations explain backpressure behavior, not a universal queue-sizing optimum.
Real sizing needs workload, burst, latency and durability requirements that this finite replay
does not provide.''',
'05.end':'''## What the engineering work changed

The chosen release improved matched application efficiency while retaining validation,
genuine-score semantics and independently reconciled output. That conclusion is narrower
than “the system is production-ready”: there is no durability/exactly-once guarantee,
checkpoint/resume, forced native-call cancellation or infinite-stream memory bound.

Keep coverage, numerical parity, grouped-development ranking and operational speed separate.
Notebook 06 next asks how optional investigation signals can add value without being mistaken
for verified fraud decisions. Sources: [verification](../reports/phase5/release/review.md),
[matched benchmark](../reports/phase5/release/benchmark.md),
[component diagnosis](../reports/phase5/a14/review.md) and
[allocation study](../reports/phase5/a15a/review.md). `make walkthrough-notebooks` reads these
retained aggregates; it does not repeat the underlying replay or benchmark matrix.''',
'06.title':'''# Monitoring unfamiliar behavior without calling it confirmed fraud

The classifier ranks sessions using learned labels. An operational reviewer also wants to
know when inputs look unfamiliar, when a window changes distribution and which fitted terms
drive a score. Those questions are related but not interchangeable: a benign client rollout
can be novel, while familiar fraud can have low novelty.

This notebook connects retained positive and negative extension results to their integration
boundaries. It fits neither a classifier nor a novelty reference and reads no private rows.
The only individual explanation is an explicitly synthetic fixture. Core scoring is verified;
monitoring and direct/context inference remain opt-in experiments.''',
'06.concepts':'''## 1. Keep risk and unfamiliarity as separate investigation axes

Logistic Regression learns labeled associations; reference novelty asks how unusual an input
is compared with a proper unlabeled reference. The conceptual quadrants below contain no
measured points, counts or thresholds. Their dividing lines organize interpretation, not
business actions. Neither the classifier output nor the novelty rank is a calibrated fraud
probability in this project.''',
'06.methods':'''## 2. Compare unfamiliarity with a reference, not with a fraud label

A long handshake may be ordinary in a heavy-tailed population, while an unseen category
can look unusual without being harmful. The two methods below compare each session with
an unlabeled reference. They operate on six source groups so the many sensor coordinates
do not outweigh a smaller source simply by being more numerous.

Robust group distance uses medians/IQR scales, falling back to standard deviation then unit
scale for zero spread. Numeric deviation is log(1+|x−median|/scale); missingness and categories
use smoothed surprise. Values are averaged within a group, then equally across groups.
Isolation Forest uses 100 trees on those six coordinates, max_samples 256 and seed 42;
negated `score_samples` ranks unfamiliarity without its built-in classification threshold.

Each outer training partition separates reference and calibration accounts 80/20, capping
calibration at 2,048 rows. The upper-tail rank is (1+count(calibration score≥current score))/(n+1);
values ≤0.01 flag high novelty. Dependent sessions prevent a conformal coverage guarantee.
The plot tests recognition of controlled input changes, not fraud detection. Labels are used
only for retrospective diagnostics.''',
'06.negative':'''## 3. Treat numeric-shift failure as a useful result, not a threshold-tuning prompt

Both methods poorly separated handshake×3/retry+5 shifts: mean shift-membership AUC stayed
near 0.6 rather than approaching the strong separation seen for some missing/category changes.
Both missed the predefined numeric-sensitivity objective. Robust distance's mean legitimate
alert rate was about 0.90%; Isolation Forest's was about 1.46%. Low alert burden did not mean
useful sensitivity to every changed measurement.

Heavy-tailed baselines, log compression and averaging a few changed coordinates into larger
groups are plausible dilution explanations, not a causal ablation finding. Isolation Forest
operates after that compression and cannot recover discarded detail. Strong response to a
hypothetical UA rollout can also mean benign false alerts. No new threshold was fitted to
rescue the failed objective; the methods remain advisory investigation tools.''',
'06.monitor':'''## 4. Monitor per-feature distribution changes that a single novelty score may dilute

The bounded monitor compares frozen reference histograms, missingness, categories, risk and
novelty with a 512-observation window. Feature comparisons need 128 eligible observations;
checks occur every 128 terminal records, while failed rows still enter the quality denominator.
PSI sums (q−p)log(q/p); JSD is squared Jensen–Shannon distance. Both use pseudocount 0.5.
Binned CDF distance is a KS-like effect measure, not an exact KS test or p-value.

Fixed warnings need JSD≥0.03 and either PSI≥0.20 or binned distance≥0.20, with separate
missingness/unknown/quality criteria. Two consecutive checks and four-check cooldown reduce
repetition; they do not provide calibrated multiple-testing or false-alarm control.''',
'06.monitor_read':'''Controlled numeric, missingness and category changes first warned at record 256. Reference
resampling produced zero warnings in 16 checks, but legitimate unseen-account observations
still warned in 3/38, 4/37 and 2/38 checks. The figure prints both numerator and denominator
so four warnings in 16 checks is not confused with four in 37.

These are dependent, overlapping-window observations, not independent trials or confidence
intervals for a false-positive rate. A warning supports investigation of input/reference change;
without stream labels it cannot establish changed P(label|x), predictive degradation or
concept drift. This complements per-record novelty rather than validating it as fraud detection.''',
'06.clusters':'''## 5. Repeated source signatures are not validated emerging fraud clusters

DBSCAN and HDBSCAN recovered four deliberately separated synthetic patterns with ARI 1.0,
which is an algorithm sanity check. Actual bounded alert-density diagnostics instead formed
a broad cluster and did not establish emerging fraud. Runtime therefore uses a simpler
signature: the top-deviation source over the last 256 high-novelty observations, requiring
at least three sessions and two distinct account lookup keys.

The tiny synthetic recurrence table shows exactly when that support rule becomes true.
Per-run HMAC keys are not emitted, and a broad source signature can merge unrelated changes
or recur during a benign rollout. No signature automatically blocks, notifies or retrains.''',
'06.explain':'''## 6. Show which fitted terms move one score

An explanation can answer a narrower question than “why is this fraud?”: which model terms
moved the score up or down? Logistic Regression makes that arithmetic exact. Each transformed
value contributes x_jβ_j to the logit z=intercept+Σx_jβ_j, and sigmoid(z) gives the score.
Missing masks and one-hot categories count as terms too. Grouping all 141 contributions by
source preserves their sum; `explain_outcome` checks it against the default scoring path.

The fictional example combines public numeric/sensor medians with invented source identities,
categories, permissions and time. It was not selected for its score, copied from a private
session or assumed to be jointly typical. The original extreme fixture remains in tests.
The additive reference is zero transformed coordinates, not a typical raw session; the
intercept is shown separately. Contributions describe the fitted function, not causes of fraud.''',
'06.explain_read':'''The example uses the public median step ratio, 0.00027, rather than the boundary fixture's
0.2. Its signed terms illustrate ordinary contribution arithmetic without that extreme
extrapolation dominating the view. Neither the score nor any contribution supplies a fraud
label or a causal explanation.

The intercept and all 141 terms reconstruct the logit; the sigmoid matches the default
model score within the existing tolerance. The grouped chart shows the same sum by source.
These are additive contributions in logit units, not percentage-point changes in probability
and not the input-deviation diagnostics used by the novelty methods.''',
'06.performance':'''## 7. Preserve a failed performance gate even when numerical parity succeeds

Direct NumPy reproduced fitted median/mask/scaler/one-hot operations while keeping authoritative
schema checks. Transforms and predictions matched, but standalone raw-call median reduction
was only about 13.10% and batch reduction about 8.4%, both below the fixed 15% objective.
Repeated schema validation still cost far more than the classifier itself. The new labeled
comparison below reads that retained microbenchmark; it does not rerun it.

The bounded follow-up instead reused the successfully validated frame and transformed matrix
for the **same immutable outcome** in downstream sidecars. Its one-record identity witness is
invalidated every call; there is no cross-session prediction cache or alternative validator.''',
'06.performance_read':'''Validated-context reuse reduced the retained 512-row diagnostic worker-span median by
65.03%, but final full optional throughput was 27.162/s versus direct-only 32.141/s. Sidecars
still cost work, even after eliminating repeated preparation. These boundaries differ from
the default release's matched application benchmark, so percentages cannot be added into a
combined speedup. Neither standalone NumPy nor context reuse replaces verified default scoring;
both remain experimental and disabled by default.''',
'06.behavior':'''## 8. Behavioral features need a temporal contract before they need a classifier

The feasibility prototype keeps prior session counts, time since the prior usable event,
retry summaries and known-source changes. Account IDs are lookup keys, never predictor values.
Cold starts, missing/late timestamps, bounded history and eviction have explicit consequences:
missing times cannot produce invented intervals, and eviction renews a cold start.

Training arrival order contains 7,678 global timestamp backsteps and 14,641 events older than
the prior account maximum; the stream has zero backsteps among 4,428 usable times. Feeding
training file order into history as if chronological would therefore be misleading. A future
protocol must compute prior-only features separately inside training/validation partitions,
sort valid UTC/index pairs, initialize unseen accounts empty and restore evaluation indices.
No future event may alter a prefix feature. Incomplete observed histories remain a limitation,
and no stateful classifier was trained or promoted.''',
'06.integration':'''## 9. Integrate investigation support without weakening primary delivery

Default streaming loads the trusted artifact and uses the verified fast path for primary CSV
output. On-demand exact explanations use that same fitted function. Experimental replay wraps
the unchanged coordinator with advisory work before primary flush: worker/end-to-end timings
include it, while core inference timing does not. An advisory observation is not proof of
terminal delivery if the primary sink later fails.

Optional module faults disable that component; primary schema/model/score/sink errors remain
fatal. Trusted monitoring profiles require a caller-pinned manifest hash/reference identity,
model/schema/layout/config/runtime/implementation bindings before deserialization and fitted
class/state/support/fingerprint checks afterward. Existing actual-reference payload bytes are
reused without fitting. Integrity does not authenticate a publisher or make unknown joblib safe.''',
'06.end':'''## Keep the meaning of every output visible

Verified core scores, exact model attributions, reference novelty, window warnings and repeated
signatures are different products. The retained study supports exact explanations and useful
advisory experiments, while preserving numeric-shift misses, benign-rollout sensitivity and
the standalone NumPy performance failure. It does not validate emerging fraud clusters,
calibrated risk, concept drift or automatic intervention.

Repeated grouped development, sparse account support, no hidden labels, trusted-profile
assumptions, O(unique IDs) identity memory, cooperative cancellation and flush-not-durability
remain. Behavioral history is feasibility work. Those limits determine how the optional outputs
should be read rather than being hidden behind a successful synthetic demo.

Sources: [retained extension study](../reports/phase7/review.md),
[implementation guide](../docs/phase7_extensions.md),
[integration verification](../reports/final_integration/review.md) and
[advisory source](../src/fraud_pipeline/extension_replay.py). `make walkthrough-notebooks`
reuses aggregates; `make monitoring-demo` separately runs an explicitly fictional demonstration.''',
})
