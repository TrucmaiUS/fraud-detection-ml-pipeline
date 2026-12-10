"""Register an aggregate-only monitoring walkthrough; no novelty or classifier fits."""


def register(md, code, setup):
    b = '06_intelligent_monitoring_and_extensions'
    md(b, '06.title', r'''
# Intelligent monitoring: evidence, failed hypotheses and integration boundaries

The deployed classifier answers **how suspicious is this session under learned labels?**
Monitoring asks **how different is this observation or window from a trusted reference?**
A benign client rollout can be unfamiliar; familiar fraud can have low novelty.
This notebook loads retained public aggregates and executes a synthetic exact explanation.
It fits neither a classifier nor a novelty reference, and needs no private dataset.
Read notebooks 01–05 first for the data, representation, evaluation and streaming contract.
''')
    code(b, setup + r'''
from sklearn.ensemble import IsolationForest
from fraud_pipeline.extension_novelty import ReferenceNovelty
from fraud_pipeline.extension_monitor import WindowMonitor
for cls in (IsolationForest, ReferenceNovelty, WindowMonitor):
    fit_guards.enter_context(patch.object(cls, 'fit', forbidden))
study=read('reports/phase7/study.json')
diagnostics=read('reports/phase7/diagnostics.json')
assert study['new_supervised_fits']==0
''')
    md(b, '06.concepts', r'''
## 1. Risk and novelty are independent investigation axes

Logistic Regression learns labeled associations; novelty compares values with an unlabeled
proper reference. Neither is a calibrated fraud probability here. A tail rank at most 0.01
is a **novelty observation**, not a business blocking threshold. The risk-reference median
only defines a descriptive low-risk intersection; it is not a production decision point.
The conceptual quadrants below contain no actual observations and imply no counts.
''')
    code(b, r'''
fig,ax=plt.subplots(figsize=(8,4.2))
ax.set(xlim=(0,1),ylim=(0,1),xticks=[],yticks=[],xlabel='Classifier risk (conceptual direction)',
       ylabel='Reference unfamiliarity (conceptual direction)',title='Synthetic conceptual illustration — no measured boundaries')
ax.axvline(.5,color=COLORS[4],ls='--');ax.axhline(.5,color=COLORS[4],ls='--')
for x,y,label in [(.25,.25,'Familiar / lower risk'),(.75,.25,'Familiar / higher risk'),
                  (.25,.75,'Unfamiliar / lower risk\nPossible benign rollout'),(.75,.75,'Unfamiliar / higher risk\nInvestigation candidate')]:
    ax.text(x,y,label,ha='center',va='center')
plt.tight_layout();plt.show()
''')
    md(b, '06.methods', r'''
## 2. Robust distance and Isolation Forest: what was actually tested

`ReferenceNovelty.fit` learned numeric medians and IQR scales from proper-reference
accounts (standard deviation, then 1 as zero-scale fallbacks). Observed numeric deviation
is log(1 + |x − median| / scale); missingness and categorical surprise use smoothed counts.
Deviations are averaged within six source groups, then equally across groups. This avoids
letting the many sensor coordinates dominate by count; it can dilute one changed field.
Isolation Forest used 100 fixed trees on those same six group coordinates, max_samples 256,
seed 42, one thread. Negated score_samples ranks unfamiliarity; its built-in threshold is unused.

Each outer training partition was split by account into proper (80%) and calibration (20%)
accounts. Calibration was capped at 2,048 rows. Outer validation never fit a reference.
For score s, upper-tail rank = (1 + count(calibration ≥ s)) / (n + 1); ties are conservative.
Dependent sessions prevent a conformal coverage guarantee. Only retained results are read:
''')
    code(b, r'''
folds=study['fold_results']
burden=pd.DataFrame([{'method':r['method'],'fold':r['fold'],
    'legitimate_alert_rate':r['legitimate_alert_rate'], 'positive_alert_rate':r['positive_alert_rate'],
    'legitimate_support':r['legitimate_support'],'positive_support':r['positive_support']} for r in folds])
display(burden)
shifts=pd.DataFrame([{'method':r['method'],'fold':r['fold'],'shift':name,
    'shift_membership_AUC':v['shift_membership_auc'],'alert_rate':v['alert_rate']}
    for r in folds for name,v in r['shifts'].items()])
table=shifts.groupby(['shift','method']).shift_membership_AUC.mean().unstack()
display(table)
fig,ax=plt.subplots(figsize=(9,4))
table.plot.bar(ax=ax,color=COLORS[:2],width=.65)
ax.axhline(.5,color=COLORS[4],ls='--',lw=1,label='Chance ranking')
ax.set(ylim=(0,1.08),ylabel='Mean fold shift-membership AUC',xlabel='Controlled raw-input perturbation',
       title='Retained grouped development evidence — not fraud-detection AUC')
ax.tick_params(axis='x',rotation=0);ax.legend(loc='upper left',bbox_to_anchor=(1,1));plt.tight_layout();plt.show()
display(pd.DataFrame(study['recommendations']).T)
''')
    md(b, '06.negative', r'''
## 3. Why numeric shifts were difficult to detect

The numeric perturbation multiplied handshake by 3 and added 5 retries, through the
shared raw extractor. Both fixed methods missed the predefined strong numeric-shift
objective. Heavy-tailed numeric baselines, log compression and averaging a small number
of changed coordinates into large source groups are plausible explanations, not a causal
ablation result. Isolation Forest operates after that compression, so it cannot recover
information already diluted. Strong missingness/category/UA response does not repair this
failure: a legitimate UA rollout can create many alerts. No new threshold or method was
fit to rescue the result. Mean legitimate alert rates were about 0.90% and 1.46%.
''')
    md(b, '06.monitor', r'''
## 4. Window distribution monitoring complements per-record novelty

`WindowMonitor` compares frozen reference histograms, missingness, categories, risk and
novelty with a bounded 512-observation window. It requires 128 eligible observations for
feature comparisons and checks every 128 terminal records. Failed rows still enter the
data-quality denominator. JSD is squared Jensen–Shannon distance; PSI sums
(q−p) log(q/p); both use pseudocount 0.5. Binned CDF distance is a KS-like effect measure,
not an exact KS test or p-value. Distribution warnings need JSD≥0.03 plus PSI≥0.20 or
binned distance≥0.20; missingness/unknown/quality rates have separate fixed criteria.
Two consecutive checks and four-check cooldown reduce repeated warnings.
These engineering criteria do not guarantee false-alarm control across correlated features.
''')
    code(b, r'''
monitor=pd.DataFrame([{'scenario':k,'checks':v['checks'],'warning_checks':v['checks_with_warnings'],
    'first_warning_record':v['first_warning_record']} for k,v in study['monitoring'].items() if 'checks' in v])
display(monitor)
heldout=pd.DataFrame([{'fold':r['fold'],'checks':r['checks'],'warning_checks':r['checks_with_warnings']}
    for r in diagnostics['heldout_monitoring']]);display(heldout)
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
axes[0].barh(monitor.scenario,monitor.warning_checks,color=COLORS[0])
axes[0].set(xlim=(0,16),xlabel='Checks with warnings / 16 checks',title='Retained controlled reference shifts')
axes[1].bar(heldout.fold.astype(str),heldout.warning_checks,color=COLORS[1])
for i,r in heldout.iterrows():axes[1].text(i,r.warning_checks+.15,f'{r.warning_checks}/{r.checks}',ha='center')
axes[1].set(ylim=(0,6),xlabel='Account-disjoint fold',ylabel='Checks with warnings',title='Legitimate unseen-account observations')
plt.tight_layout();plt.show()
''')
    md(b, '06.monitor_read', r'''
Controlled numeric/missing/category shifts first warned at record 256; reference resampling
had zero warnings in 16 checks. Legitimate unseen-fold observations still warned in 3/38,
4/37 and 2/38 checks. These are observed counts, not independent trials or a false-positive
confidence interval. Changes in input distributions do not establish changed P(label | x),
degraded fraud accuracy, or concept drift. Stream labels are unavailable.
''')
    md(b, '06.clusters', r'''
## 5. Recurring signatures are weaker than emerging fraud clusters

DBSCAN/HDBSCAN recovered four deliberately separated synthetic patterns (ARI 1.0);
that is a controlled algorithm sanity check. A bounded actual alert-density diagnostic
was descriptive and did not validate emerging fraud. Runtime `RecurringPatterns` instead
tracks the top-deviation source in the last 256 high-novelty observations, requiring at
least 3 sessions and 2 distinct account lookup keys. Per-run HMAC digests are never emitted.
The same broad source signature can merge unrelated changes, and benign rollouts recur.
There is no automatic fraud notification, retraining or blocking action.
''')
    code(b, r'''
display(pd.DataFrame(study['clustering']['controlled_four_patterns_64_sessions']).T)
from fraud_pipeline.extension_novelty import RecurringPatterns
patterns=RecurringPatterns()
display(pd.DataFrame([patterns.observe('sensor',key) for key in ('fictional-a','fictional-a','fictional-b')]))
''')
    md(b, '06.explain', r'''
## 6. Exact Logistic Regression explanations in transformed coordinates

The logit z = intercept + Σ x_j β_j; risk = 1/(1+exp(−z)). All 141 fitted coordinates,
including masks and one-hot values, contribute in their authoritative order. Contributions
can be summed by the six source provenance groups. Zero in transformed space is the
additive reference; it is not a typical raw session. Contributions explain this fitted
function, not causality, why fraud occurred, or the Isolation Forest novelty score.
`explain_outcome` uses the loaded default score path and asserts exact numerical parity.
The following row is a public synthetic fixture; no actual individual result is exposed.
''')
    code(b, r'''
from fraud_pipeline.explanations import explain_outcome
from fraud_pipeline.validation import IdentityPolicy, RawRecord, process_record
from analysis.presentation import explanation_fixture
loaded=load_release(root/'artifacts/releases/ua-major-i00-v1')
presentation_raw=explanation_fixture(read('reports/phase1/audit.json'))
outcome=process_record(RawRecord(1,presentation_raw),IdentityPolicy())
explanation=explain_outcome(loaded,outcome)
terms=pd.DataFrame(explanation['contributions'])
np.testing.assert_allclose(explanation['intercept']+terms.logit_contribution.sum(),explanation['logit'],rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(1/(1+np.exp(-explanation['logit'])),explanation['risk_score'],rtol=1e-12,atol=1e-12)
display(pd.DataFrame([{'fixture':'Invented combination of public marginal medians',
    'step_ratio':presentation_raw['step_ratio'], 'label':'not supplied',
    'score_based_fixture_selection':False}]))
display(pd.DataFrame([{'synthetic_risk':explanation['risk_score'],'logit':explanation['logit'],
    'intercept':explanation['intercept'],'contribution_coordinates':len(terms)}]))
groups=pd.Series(explanation['groups']).sort_values()
fig,ax=plt.subplots(figsize=(9,3.8));groups.plot.barh(ax=ax,color=[COLORS[1] if v<0 else COLORS[0] for v in groups])
for y,value in enumerate(groups):ax.text(value-.7 if value<0 else value+.7,y,f'{value:+.3g}',va='center',ha='right' if value<0 else 'left',fontsize=9)
ax.axvline(0,color=COLORS[4],lw=1);ax.set(xlim=(float(groups.min())-12,7),xlabel='Additive logit contribution (signed)',
    title='Synthetic fixture — exact source contributions, intercept shown separately')
plt.tight_layout();plt.show()
display(terms.reindex(terms.logit_contribution.abs().sort_values(ascending=False).index).head(10))
''')
    md(b, '06.performance', r'''
## 7. NumPy parity succeeded; standalone performance objective did not

`DirectInference` preserves all canonical checks and computes median/mask/scaler/one-hot
operations directly with NumPy using existing fitted state. Exact transforms and score
parity held, but the retained raw-call median reduction was only about 13.1% (batch 8.4%):
both missed the 15% objective. Repeated schema validation remained expensive.
The bounded follow-up reused the successfully validated **same immutable outcome** frame
and transformed matrix for downstream sidecars. A one-record identity witness is invalidated
on every call; no cross-session prediction cache, alternative validator or fit is introduced.
Retained 512-row diagnostic worker-span median reduction was 65.03%; the final full optional
path measured 27.162/s versus direct-only 32.141/s. These are different boundaries from the
selected default's matched benchmark and cannot be combined into an additive speedup.
Both DirectInference and context reuse remain experimental and disabled by default.
''')
    code(b, r'''
micro=read('reports/phase7/microbenchmark.json')
display(pd.DataFrame(micro['components']).T)
display(pd.DataFrame([{'raw_call_median_reduction':micro['matched_median_reduction_fraction'],
    'predeclared_15pct_gate':micro['predeclared_15pct_gate'],'boundary':micro['boundary']}]))
application=read('reports/phase7/application.json')
final=[r for r in application if r['revision']=='context_reuse_final' and '/full-' in r['case']]
display(pd.DataFrame([{'case':r['case'],'scored_per_second':r['timing']['throughput_scored_per_second'],
    'reconciled':r['reconciliation_status'],'unchanged_fitted_reference':r['novelty_fitted_state_unchanged']}
    for r in final]))
''')
    md(b, '06.behavior', r'''
## 8. Behavioral history requires a temporal contract

`BehaviorHistory` prototypes prior session counts, time since prior usable event, retry
summaries and known-source changes. Missing/late times, cold starts, bounded histories and
eviction have explicit semantics. Account IDs are lookup keys, never predictive values.
The training arrival order contains 7,678 global backsteps and 14,641 events older than
their prior account maximum; using that order as real chronological history is misleading.
A future protocol must compute prior-only features separately inside each training and
validation partition, sort usable UTC/index pairs, initialize unseen accounts empty and
restore original evaluation indices. No future event may alter a prefix feature.
Incomplete observed histories and renewed cold starts remain. No stateful model was trained.
''')
    code(b, r'''
display(pd.DataFrame([{'source':k,'records':v['records'],'valid_timestamps':v['valid_timestamps'],
    'global_backsteps':v['global_backsteps'],'out_of_order_vs_account_max':v['arrival_order_behavior']['out_of_order']}
    for k,v in study['behavioral_feasibility'].items()]))
''')
    md(b, '06.integration', r'''
## 9. Final integration: core verified, optional monitoring experimental

Default `fraud_pipeline.streaming` → strict loader → FastCandidateInference → primary CSV
is unchanged. Optional `explanations` uses that fitted path on demand. Experimental
`extension_replay` wraps the same coordinator with advisory work **before primary flush**;
worker/end-to-end timings include it, core inference timing does not. An advisory row is
not proof of primary terminal delivery. Optional faults disable the component; primary
model/sink/invariant failures remain fatal.

`monitoring_profiles.load_profile` checks caller-pinned manifest checksum/reference ID,
model/schema/layout/config/runtime/implementation bindings **before** deserialization,
then fitted classes/state/support/fingerprints afterwards. Existing trusted actual-reference
payload bytes are reused without fitting. Integrity does not authenticate a publisher or
make an untrusted joblib safe. Synthetic demo profiles are explicitly tagged fictional.
''')
    code(b, r'''
integration=read('reports/final_integration/synthetic_demo.json')
display(pd.DataFrame([{'evidence':'Retained all-synthetic intelligent demo','records':integration['records'],
    'genuine_scores':integration['counters']['scored'],'failed':integration['counters']['failed'],
    'novelty_observations':integration['high_novelty_observations'],
    'recurring_observations':integration['recurring_signature_observations'],
    'warning_checks':integration['distribution_warning_checks'],'validator_exit':integration['demo_exit']}]))
assert integration['risk_classifier_fits']==0
fit_guards.close()
''')
    md(b, '06.end', r'''
## Interpretation, decision and limitations

Keep verified core scoring and optional exact explanations easy to run. Treat novelty,
distribution warnings and recurring signatures as investigation support with false positives
and misses. Numeric-shift failure, benign rollout sensitivity, repeated grouped development,
sparse account support, no hidden labels, trusted-profile assumptions and O(unique IDs) core
identity memory remain unresolved. Behavioral features remain feasibility work only.

Read the [retained study](../reports/phase7/review.md),
[extension implementation guide](../docs/phase7_extensions.md),
[integration verification](../reports/final_integration/review.md), and
[source](../src/fraud_pipeline/extension_replay.py). Reproduce this notebook with
`make walkthrough-notebooks`; `make monitoring-demo` separately executes a fictional demo.
Historical study/benchmark entrypoints are not prerequisites and are not run here.
''')
