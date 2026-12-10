"""Fresh-kernel public aggregate/synthetic walkthroughs; no classifier fitting.

External translated Markdown shares every executable cell. No private CSV/fold input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import nbformat as nbf
from nbclient import NotebookClient

BOOKS={}


def md(book,key,text):BOOKS.setdefault(book,[]).append(('markdown',key,text.strip()))
def code(book,text):BOOKS[book].append(('code',None,text.strip()))


SETUP=r'''
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import hashlib, json, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from fraud_pipeline.release_artifacts import load_release

root=Path.cwd()
def read(name):return json.loads((root/name).read_text(encoding='utf-8'))
def forbidden(*a,**k):raise AssertionError('Classifier fitting is outside this walkthrough')
fit_guards=ExitStack()
for cls in (LogisticRegression,RandomForestClassifier,HistGradientBoostingClassifier,MLPClassifier,DummyClassifier):
    for method in ('fit','partial_fit'):
        if hasattr(cls,method):fit_guards.enter_context(patch.object(cls,method,forbidden))
pd.set_option('display.max_columns',12)
pd.set_option('display.max_colwidth',90)
pd.set_option('display.float_format',lambda v:f'{v:.6g}')
from analysis.presentation import style, COLORS
style()
display(pd.DataFrame([{'Python':platform.python_version(),'evidence':'Committed aggregates + synthetic demonstrations',
    'new_classifier_fits':0,'private_data_required':False}]))
'''

B='03_model_training_and_evaluation'
md(B,'03.title',r'''
# Model training and evaluation: evidence, choices and uncertainty

This is an executed explanation of **retained** experiments, not a new training run.
All tables/charts come from public aggregate reports. No raw training rows, private
accounts, frozen assignments or held-out predictions are loaded. Fitting APIs are blocked.
The final release is unweighted Logistic Regression with major-only UA representation.

Read with [feature engineering](02_feature_engineering_and_preprocessing.ipynb).
Historical reports keep their original stage/status wording: that is chronology,
not the current release decision. Sources are linked at the end.
''')
code(B,SETUP)
md(B,'03.cv',r'''
## 1. Why account-disjoint evaluation?

Sessions from one account are dependent observations. A row-random split could place
the same account in training and validation. Frozen three-fold StratifiedGroupKFold
(shuffle, seed42) tests on unseen accounts, with approximate class balance rather than
guaranteed equal positive-account allocation. It is **development CV**, not a temporal
test or untouched final holdout. Source-order indices and natural validation prevalence
were preserved; stream rows never learned preprocessing statistics or vocabulary.
''')
code(B,r'''
stage=read('reports/phase3/stage_a/results.json')
folds=[r['composition'] for r in stage['rows'] if r['model_id']=='M02']
composition=pd.DataFrame([{'fold':r['fold'],'train_sessions':r['train']['sessions'],
    'validation_sessions':r['validation']['sessions'],'train_accounts':r['train']['accounts'],
    'validation_accounts':r['validation']['accounts'],'validation_positive':r['validation']['positive'],
    'validation_prevalence':r['validation']['prevalence'],'account_overlap':r['account_overlap']} for r in folds])
assert composition.account_overlap.eq(0).all()
display(composition)
fig,ax=plt.subplots(figsize=(7,3));composition.set_index('fold')[['train_accounts','validation_accounts']].plot.bar(ax=ax,color=COLORS[:2])
ax.set(title='Retained account-disjoint fold composition',xlabel='Frozen fold',ylabel='Accounts');ax.legend(['Training accounts','Validation accounts'],loc='upper left',bbox_to_anchor=(1,1));plt.xticks(rotation=0);plt.tight_layout();plt.show()
''')
md(B,'03.cv_read',r'''
Zero overlap prevents direct account sharing, not all proxy shortcuts or future drift.
Preprocessing was fitted **inside each training fold**, then reused without validation
refitting. Fitting medians/scalers/vocabulary once on all rows before CV would leak.
The final full-training preprocessor was fitted only after model/configuration approval.
''')
md(B,'03.models',r'''
## 2. Fixed model families and metrics

Dummy provides a constant-score sanity reference; Logistic Regression, Random Forest,
HistGradientBoosting and MLP cover linear/nonlinear alternatives. No HPO was used.
LR/MLP use median imputation, fixed unscaled masks, scaled numeric values and one-hot
categories; RF omits scaling; HGB retains numeric NaN and omits masks/scaling.

AP is primary for rare positives. ROC-AUC assesses ranking over all operating points.
Empirical Recall@FPR≤1% is a diagnostic selected with validation labels and tie/integer
FP feasibility rules. It is not a production threshold. Fold SD describes three values;
it is not a confidence interval and failed folds must not be silently omitted.
''')
code(B,r'''
names={'M01':'Dummy','M02':'Logistic Regression','M03':'Random Forest','M04':'HistGradientBoosting','M08':'MLP'}
family=pd.DataFrame([{'model':names[k],'AP':v['average_precision']['mean'],
    'AP_SD':v['average_precision']['sample_sd_ddof1'],'ROC_AUC':v['roc_auc']['mean'],
    'Recall_at_FPR_1pct':v['recall_at_fpr_le_0.01']['mean']} for k,v in stage['aggregate'].items()])
display(family)
fig,ax=plt.subplots(figsize=(8,3));ax.barh(family.model,family.AP,xerr=family.AP_SD,color=[COLORS[0] if n=='Logistic Regression' else COLORS[4] for n in family.model],capsize=3)
ax.set(xlabel='Average Precision (fold mean ± descriptive SD)',title='Retained fixed-configuration family screening');plt.tight_layout();plt.show()
''')
md(B,'03.models_read',r'''
The constant Dummy's ROC-AUC is0.5; AP follows prevalence, showing why accuracy alone
would be misleading. Strong overall ranking still needs account-support, low-FPR,
robustness and serving checks. These family results use the original full-version
representation; the selected major-only representation was evaluated later.
''')
md(B,'03.imbalance',r'''
## 3. Class imbalance is not account diversity

There are646 positives among15,368 labeled sessions, but583 positives belong to six
accounts. Duplicating minority sessions does not create new independent positive accounts.
Balanced class weights used N/(2Nc); ROS/RUS targeted minority/majority ratio0.25, seed42.
Preprocessing was fitted on the **original training fold**, then training-only weights
or resampling were applied. Validation remained unchanged. Reuse the retained comparisons:
''')
code(B,r'''
bc=read('reports/phase3/continuation/bc_results.json')
imbalance=pd.DataFrame([{'configuration':k,'AP':v['aggregate']['average_precision']['mean'],
    'ROC_AUC':v['aggregate']['roc_auc']['mean'],'Recall_at_FPR_1pct':v['aggregate']['recall_at_fpr_le_0.01']['mean'],
    'paired_AP_change':v['paired_vs_I00']['aggregate']['average_precision']['mean']} for k,v in bc['summary']['B'].items()])
treatment_names={'I00':'Unweighted','I01':'Balanced class weights','I02':'Random oversampling','I03':'Random undersampling'}
display(imbalance.assign(configuration=imbalance.configuration.map(
    lambda key:names[key.split('-')[0]]+' / '+treatment_names[key.split('-')[1]])))
fig,ax=plt.subplots(figsize=(7,3));ax.barh(imbalance.configuration,imbalance.paired_AP_change,color=COLORS[0]);ax.axvline(0,color='black',lw=.8)
ax.set(title='Class treatments: paired AP change vs original distribution',xlabel='Mean paired fold ΔAP');plt.tight_layout();plt.show()
''')
md(B,'03.ablation',r'''
## 4. Controlled source contribution and UA representation

F00 is structured-only; F01 is full; F02/F03/F04/F05 remove sensor/time/permissions/UA
respectively. Removed sources also remove dependent values, masks, encodings and provenance.
Retained-source eligibility was checked first; rows were not silently discarded.
These are conditional incremental contributions, not causality or universal importance.
Dropping UA entirely was promising, but meaningful use of all four raw sources matters.
''')
code(B,r'''
ablation=pd.DataFrame([{'configuration':k,'AP':v['aggregate']['average_precision']['mean'],
    'paired_AP_change':v['paired_vs_F01']['aggregate']['average_precision']['mean']} for k,v in bc['summary']['C'].items()])
source_names={'F00':'Structured only','F01':'Full source information','F02':'No sensors',
    'F03':'No UTC cycles','F04':'No permissions','F05':'No UA predictors'}
display(ablation.assign(configuration=ablation.configuration.map(
    lambda key:names[key.split('-')[0]]+' / '+source_names[key.split('-')[1]])))
target=read('reports/phase5/a14/results.json')
variants=pd.DataFrame([{'candidate':k,'AP':v['overall']['average_precision']['mean'],
    'AP_SD':v['overall']['average_precision']['sample_sd_ddof1'],'ROC_AUC':v['overall']['roc_auc']['mean'],
    'Recall_at_FPR_1pct':v['overall']['recall_at_fpr_le_0.01']['mean'],
    'outside_six_AP':v['subgroups']['outside_dominant_six']['average_precision']['mean']} for k,v in target['summary'].items()])
candidate_names={'F01-I00':'Full UA / unweighted','F01-W05I':'Full UA / inverse account-frequency weights',
    'F01-W05S':'Full UA / inverse-square-root weights','F05-I00':'No UA predictors',
    'U01-I00':'Numeric UA major / selected','U02-I00':'One-hot UA major'}
display(variants.assign(candidate=variants.candidate.map(candidate_names)))
outside = pd.DataFrame([{'fold':r['fold'], 'rows':r['composition']['rows'],
    'positives':r['composition']['positive'], 'prevalence':r['composition']['prevalence'],
    'model_AP':r['metrics']['average_precision'],
    'constant_score_AP':r['composition']['prevalence']} for r in target['subgroups']
    if r['candidate']=='U01-I00' and r['group']=='outside_dominant_six']).set_index('fold')
display(Markdown('**Selected model outside the six dominant positive accounts**'))
display(outside.assign(prevalence=outside.prevalence.map(lambda value: f'{value:.4%}')))
paired = pd.DataFrame({name:target['summary'][candidate]['overall']['average_precision']['fold_values']
    for name,candidate in [('Full UA reference','F01-I00'),('No UA predictors','F05-I00'),
                           ('Numeric UA major','U01-I00') ]}, index=[1,2,3])
paired.index.name='fold'
paired['Major minus reference']=paired['Numeric UA major']-paired['Full UA reference']
display(Markdown('**Paired development AP on the same frozen validation rows**'))
display(paired)
fig,ax=plt.subplots(figsize=(8,3));selected=variants[variants.candidate.isin(['F01-I00','F05-I00','U01-I00','U02-I00'])]
ax.errorbar(selected.candidate,selected.AP,yerr=selected.AP_SD,fmt='o',capsize=4,color=COLORS[4]);chosen=selected[selected.candidate=='U01-I00'];ax.scatter(chosen.candidate,chosen.AP,color=COLORS[0],marker='*',s=130,label='Selected: major-only, unweighted',zorder=3);ax.set(title='UA alternatives: retained grouped CV',ylabel='AP mean ± descriptive fold SD');ax.legend(loc='lower right');plt.tight_layout();plt.show()
''')
md(B,'03.ua_read',r'''
U01 retains numeric major version, removes minor/patch from predictors and preserves
all69 canonical validation slots. U02 tested major one-hot. Major-only numeric improved
difficult-fold behavior and kept a simple representation of the client source. Removing
fine version detail may reduce shortcut opportunities; this evidence does not prove a
causal shortcut explanation or solve account generalization. The two ordinary account-
frequency weighting variants also failed to address positive objective concentration directly.
''')
md(B,'03.weights',r'''
## 5. A useful negative result: tempered positive-account weighting

One final training-fold-only configuration used negative weight1 and positive weight
0.5 + 0.5 Npos/(Apos × npos,account). It preserves total positive/negative objective mass
while shifting positive mass toward sparse positive accounts. The fixed0.5 mixture was
a bounded design choice, not a tuned optimum. Exactly three fold fits were performed
historically. The notebook only reads their retained evidence.
''')
code(B,r'''
delta=read('reports/phase5/a15a/results.json')
weighted=pd.DataFrame([{'candidate':k,'AP':v['overall']['average_precision']['mean'],
    'ROC_AUC':v['overall']['roc_auc']['mean'],'Recall_at_FPR_1pct':v['overall']['recall_at_fpr_le_0.01']['mean'],
    'outside_six_AP':v['subgroups']['outside_dominant_six']['average_precision']['mean']} for k,v in delta['summary'].items()])
weight_names={'F01-I00':'Full UA / unweighted','U01-I00':'Numeric UA major / selected',
    'U01-W15T':'Numeric UA major / tempered positive-account weights'}
display(weighted.assign(candidate=weighted.candidate.map(weight_names)))
fig,ax=plt.subplots(figsize=(8,3.5));ax.bar(weighted.candidate,weighted.AP,color=[COLORS[0] if n=='U01-I00' else COLORS[1] if n=='U01-W15T' else COLORS[4] for n in weighted.candidate])
for i,v in enumerate(weighted.AP):ax.text(i,v+.015,f'{v:.4f}',ha='center')
ax.set(ylim=(0,1.04),ylabel='Mean fold Average Precision',xlabel='Retained grouped-development candidate',title='Tempered weights reduced concentration but worsened ranking');plt.tight_layout();plt.show()
display(pd.DataFrame([{'fold':r['fold'],'dominant_positive_share_before':r['objective_before']['dominant_six_positive_weight_share'],
    'dominant_positive_share_after':r['objective_after']['dominant_six_positive_weight_share'],
    'positive_mass_before':r['objective_masses']['positive_unweighted'],'positive_mass_after':r['objective_masses']['positive_weighted'],
    'max_positive_weight':r['positive_weight_distribution']['max'],'positive_weight_ESS':r['positive_effective_sample_size']}
    for r in delta['rows'] if r['candidate']=='U01-W15T']))
outside=[r for r in delta['subgroups'] if r['group']=='outside_dominant_six']
diagnostic=pd.DataFrame([{'candidate':r['candidate'],'fold':r['fold'],
    'positive_support':r['composition'].get('positive'),
    'TP':r['at_overall_fold_threshold']['true_positives'],'FP':r['at_overall_fold_threshold']['false_positives'],
    'subgroup_recall':r['at_overall_fold_threshold']['recall'],'subgroup_FPR':r['at_overall_fold_threshold']['false_positive_rate']} for r in outside])
display(diagnostic)
display(diagnostic.groupby('candidate')[['TP','FP']].sum())
''')
md(B,'03.weights_read',r'''
The weighted candidate lowered concentration but substantially worsened overall ranking,
low-FPR recall and robustness; a small outside-AP change did not justify promotion.
At **overall-fold** diagnostic thresholds outside-six TP/FP favored U01 over the reference
(16/102 versus15/122, across63 positives). Subgroup-specific thresholds give different
counts; never conflate the scopes. Both are retrospective/label-aware, with sparse support,
and are neither a deployment operating point nor an independent test. Weighting research
was closed; IDs never became predictors.
''')
md(B,'03.corruption',r'''
## 6. Recovery coverage versus ranking under corruption

Four separate raw-input scenarios blanked UTC, truncated sensor JSON, set handshake to
N/A or retry count to '-'. Each reused the same fitted fold model and actual extractor;
there was no classifier refit and no direct masking of transformed columns. Full score
coverage can coexist with a material AP loss. These controlled scenarios do not estimate
a production corruption distribution.
''')
code(B,r'''
stress=pd.DataFrame([{'candidate':c,'scenario':s,'AP':m['average_precision']['mean']} for c in ['F01-I00','U01-I00']
    for s,m in target['summary'][c]['corruption'].items()])
display(stress.pivot(index='scenario',columns='candidate',values='AP'))
fig,ax=plt.subplots(figsize=(8,3));stress.pivot(index='scenario',columns='candidate',values='AP').plot.bar(ax=ax,color=COLORS[:2])
ax.set(title='Retained same-fitted raw-corruption ranking',ylabel='Mean fold AP',xlabel='One corruption at a time');ax.legend(['Full-version reference','Selected major-only'],loc='upper left',bbox_to_anchor=(1,1));plt.xticks(rotation=15);plt.tight_layout();plt.show()
''')
md(B,'03.final',r'''
## 7. From selection to the final artifact

Unweighted U01 was selected for ranking/stability, retained four-source treatment,
robustness, low complexity and serving feasibility. One fresh full-training preprocessor
and LR classifier used all15,368 eligible sessions with fixed settings. It is not a promoted
CV-fold model. No in-sample metrics are presented as generalization evidence.
The sklearn1.8 L2-equivalent configuration uses l1_ratio0; the deprecated default
penalty marker is recorded in effective parameters, not explicitly passed.
''')
code(B,r'''
loaded=load_release(root/'artifacts/releases/ua-major-i00-v1');manifest=loaded.manifest
refit=read('reports/phase5/release/refit.json')
display(pd.DataFrame([{'release':manifest['release_id'],'rows':manifest['training']['rows'],
    'canonical':69,'predictive_slots':67,'transformed':loaded.inference.estimator.n_features_in_,
    'classifier_fits':refit['classifier_fits'],'iterations':refit['n_iter'][0],
    'warnings':len(refit['warnings']),'full_training_serialization_max_delta':refit['pre_post_load_max_absolute_score_difference']}]))
parameters=manifest['model']['effective_parameters']
display(pd.DataFrame([{'setting':name,'value':parameters[name]} for name in
    ['solver','C','l1_ratio','fit_intercept','class_weight','max_iter','random_state']]))
display(Markdown('With `l1_ratio=0` and `C=1`, this is L2-regularized Logistic Regression. '
    'The full sklearn 1.8 parameter listing below contains `penalty="deprecated"`, an API default marker; '
    'it is not a convergence failure or a request to disable regularization. The training code does not pass that deprecated argument.'))
layout=manifest['preprocessing']['layout']['output_feature_names']
display(pd.DataFrame([{'block':'non-UA values','columns':63,'first':layout[0],'last':layout[62]},
    {'block':'fixed non-UA masks','columns':63,'first':layout[63],'last':layout[125]},
    {'block':'structured one-hot','columns':13,'first':layout[126],'last':layout[138]},
    {'block':'UA major value + mask','columns':2,'first':layout[139],'last':layout[140]}]))
display(Markdown('**Full effective defaults, retained for reproducibility**'))
display(pd.DataFrame(list(parameters.items()),columns=['LR effective parameter','value']))
''')
md(B,'03.end',r'''
## Takeaways and reproducibility

Account grouping, train-only preprocessing and unchanged validation rows matter more
than a large comparison table. U01 is an evidence-based final choice, not proof of solved
generalization. Repeated S03 selection, sparse outside-six support, UA dependence and
the absence of an untouched/temporal/hidden-label test remain. Scores are not calibrated.

Sources: [family screening](../reports/phase3/stage_a/review.md),
[imbalance/ablation/robustness](../reports/phase3/continuation/review.md),
[UA/account candidates](../reports/phase5/a14/review.md),
[negative weighting result](../reports/phase5/a15a/review.md),
[final release](../reports/phase5/release/review.md).
Reproduce from the repository root: `make dev-build`, then `make walkthrough-notebooks`.
No private data or classifier fitting is required.
''')

B='04_streaming_pipeline'
md(B,'04.title',r'''
# Streaming inference: one session, one terminal outcome

This notebook runs **small synthetic sessions** through the production application and
pretrained release. It explains incremental delivery, bounded backpressure, recovery,
identity policy, lifecycle and accounting. It does not replay private inputs, train a model
or benchmark production throughput. All displayed row-level scores are synthetic examples.
''')
code(B,SETUP)
md(B,'04.architecture',r'''
## 1. Responsibilities and startup

The main coordinator validates startup, loads the trusted artifact once, starts one
producer and one worker, preserves the first root error and writes a final summary.
The producer incrementally reads logical CSV records; a bounded FIFO separates ingestion
from inference. The worker calls the shared IdentityPolicy/process_record/score_outcome
path. The sink writes and flushes each terminal CSV row. No streaming-layer parser,
imputation, score mapping or fitting implementation is maintained in parallel.
''')
code(B,r'''
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(10,2.5));ax.set(xlim=(0,10),ylim=(0,2));ax.axis('off')
labels=['Producer\nlogical CSV','Bounded FIFO\nblocking put','Worker\nshared inference','Sink\nwrite + flush']
for i,label in enumerate(labels):
    x=.15+i*2.5;ax.add_patch(FancyBboxPatch((x,.55),2.1,.85,boxstyle='round,pad=.05',fc='#e8f3f3',ec=COLORS[0]));ax.text(x+1.05,.975,label,ha='center',va='center')
    if i<3:ax.annotate('',(x+2.48,.975),(x+2.15,.975),arrowprops={'arrowstyle':'->'})
ax.set_title('Production responsibilities — coordinator owns lifecycle and first error');plt.tight_layout();plt.show()
release=load_release(root/'artifacts/releases/ua-major-i00-v1')
reference=load_release(root/'artifacts')
display(pd.DataFrame([{'selection':'default','release':release.manifest['release_id'],'format':release.manifest['artifact_format_version']},
    {'selection':'explicit --model-dir artifacts','release':reference.manifest['release_id'],'format':reference.manifest['artifact_format_version']}]))
''')
md(B,'04.logical',r'''
## 2. Logical records are not physical lines

Quoted JSON can contain newlines. The shared CSV reader uses logical record boundaries,
strict headers and1-based indices, preserving original order. Recoverable known-width
record errors differ from lost CSV boundaries, which are fatal. Timestamp contents are
features, not the replay clock. The example below has one logical session despite a
multi-line quoted sensor field.
''')
code(B,r'''
import csv, io, tempfile, threading
from dataclasses import replace
from fraud_pipeline.schema import STREAM_COLUMNS
from fraud_pipeline.validation import read_csv
from fraud_pipeline.streaming import Config,run_pipeline
from fraud_pipeline.stream_output import CsvSink
from verification.baseline_artifact import synthetic_cases

def write_input(path,rows):
    with path.open('x',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=STREAM_COLUMNS);w.writeheader();w.writerows(rows)
temporary=tempfile.TemporaryDirectory();work=Path(temporary.name)
example=synthetic_cases()[0].copy();example['sensor_payload']=json.dumps({'accel':{'mean':0,'var':2,'n':3}},indent=2)
logical=work/'logical.csv';write_input(logical,[example]);parsed=list(read_csv(logical))
display(pd.DataFrame([{'physical_lines_including_header':len(logical.read_text().splitlines()),
    'logical_session_records':len(parsed),'first_record_index':parsed[0].record_index}]))
assert len(parsed)==1
''')
md(B,'04.outcomes',r'''
## 3. Execute the shared recovery and scoring path

Expected missingness alone does not make a record recovered. Unexpected missing or
malformed fields can be recovered when other substantive information remains. Unknown-only
inputs or identity failures cannot gain eligibility through imputation. Synthetic cases
include four single-field corruptions, an empty source, missing identity, unknown-only
input and a duplicate of an earlier failed identity. First occurrence is reserved even
when that earlier record failed. Failed rows never enter the classifier.
''')
code(B,r'''
source=work/'sessions.csv';write_input(source,synthetic_cases())
model=root/'artifacts/releases/ua-major-i00-v1'
config=Config(source,model,work/'outputs',run_dir=work/'run',queue_capacity=1,expected_record_count=9)
result=run_pipeline(config,stderr=io.StringIO())
scores=pd.read_csv(result.run_dir/'scores.csv',keep_default_na=False)
display(scores)
assert result.exit_code==3 and result.summary['counters']['scored']==5 and result.summary['counters']['failed']==4
assert scores.loc[scores.status=='failed','risk_score'].eq('').all()
fig,ax=plt.subplots(figsize=(5,2.5));scores.status.value_counts().reindex(['clean','recovered','failed'],fill_value=0).plot.bar(ax=ax,color=COLORS[:3]);ax.set(title='Executed synthetic terminal outcomes',ylabel='Records');plt.xticks(rotation=0);plt.tight_layout();plt.show()
''')
md(B,'04.accounting',r'''
## 4. Accounting is about delivered terminal rows

`scores_computed` counts valid classifier results before the sink; `scored` counts
successfully flushed score rows. A sink failure can separate them. `finalized` includes
scored and failed terminal records; `unfinalized` is accepted work without a terminal
result. Received-but-not-accepted work is distinct from queue waiting. Complete EOF must
be verified separately from equal counters. Clean/recovered/failed are quality outcomes,
not fraud classes.
''')
code(B,r'''
c=result.summary['counters'];display(pd.DataFrame([c]))
display(pd.DataFrame([result.summary['invariants']]))
assert c['scored']==c['clean']+c['recovered']
assert c['finalized']==c['scored']+c['failed']
assert c['received_not_accepted']==c['received']-c['accepted']
assert c['unfinalized']==c['accepted']-c['finalized']
display(pd.DataFrame([{'exit':result.exit_code,'EOF':result.summary['completion']['eof'],
    'load_calls':result.summary['artifact']['load_calls'],'fitted_state_unchanged':result.summary['artifact']['fitted_state_unchanged']}]))
''')
md(B,'04.incremental',r'''
## 5. Prove a genuine score is flushed before producer EOF

The next demonstration gates the producer after its first record. The controller observes
a flushed row while EOF is still impossible, then releases the producer. Scoring uses the
actual pretrained release. This event-based proof cannot be passed by batch-predicting the
entire input and emitting rows afterward. Temporary files stay outside the repository.
''')
code(B,r'''
gate=threading.Event();written=threading.Event();producer_eof=threading.Event();observed=[]
two=work/'two.csv';rows=synthetic_cases()[:2];write_input(two,rows)
def gated_source(path):
    iterator=iter(read_csv(path));yield next(iterator)
    if not gate.wait(10):raise RuntimeError('Synthetic producer gate timeout')
    yield next(iterator);producer_eof.set()
class ObservedSink(CsvSink):
    def emit(self,outcome,score):super().emit(outcome,score);written.set()
cfg=Config(two,model,work/'outputs',run_dir=work/'gated',queue_capacity=1,expected_record_count=2)
runner=threading.Thread(target=lambda:observed.append(run_pipeline(cfg,source_factory=gated_source,sink_factory=ObservedSink,stderr=io.StringIO())))
runner.start()
try:
    assert written.wait(10) and not producer_eof.is_set()
    early=pd.read_csv(work/'gated/scores.csv');assert len(early)==1
    early_eof=producer_eof.is_set()
finally:gate.set();runner.join(10)
assert not runner.is_alive() and observed[0].exit_code==0
display(pd.DataFrame([{'flushed_rows_before_release':len(early),'producer_EOF_at_observation':early_eof,
    'genuine_first_score':float(early.risk_score.iloc[0]),'final_scored':observed[0].summary['counters']['scored']}]))
''')
md(B,'04.backpressure',r'''
## 6. Bounded capacity means waiting, not dropping

This small queue-only exercise uses the production queue/metrics primitives. A second
nonblocking insertion raises Full; after dequeue the same record can be accepted.
It is not a full replay and does not fabricate terminal scores. Normal producer puts
use cooperative timed waits, while pacing restarts its interval after successful enqueue
so backpressure does not cause catch-up bursts.
''')
code(B,r'''
import queue,time
from fraud_pipeline.stream_metrics import Metrics,ObservedQueue,Envelope
from fraud_pipeline.validation import RawRecord
metrics=Metrics(16);pending=ObservedQueue(1,metrics)
first=Envelope(RawRecord(1,rows[0]),time.perf_counter());second=Envelope(RawRecord(2,rows[1]),time.perf_counter())
metrics.count('received');metrics.count('received');pending.put(first)
try:pending.put(second,block=False)
except queue.Full:full_rejected=True
else:full_rejected=False
assert full_rejected and pending.get() is first
pending.put(second);assert pending.get() is second
display(pd.DataFrame([{'capacity':1,'full_observed':full_rejected,'accepted_after_retry':metrics.snapshot()['counters']['accepted'],
    'peak':metrics.snapshot()['queue']['peak'],'pending':metrics.snapshot()['queue']['pending']}]))
''')
md(B,'04.lifecycle',r'''
## 7. EOF, graceful drain and fatal abort

A consumer Empty timeout can precede the producer's last enqueue. Only a **new** empty
observation after producer completion proves there are no remaining or future puts.
The implementation below is read from the actual production source. The earlier bug
was deterministically reproduced and corrected; separate EOF/graceful/fatal regression
cases are retained. No sentinel insertion or unconditional queue.join is needed.

Graceful interruption stops ingestion and drains healthy accepted work. Fatal inference
or sink failures abort safely, preserve the first root error and may leave partial output.
Cooperative cancellation cannot force-stop indefinitely blocked native calls/external I/O.
''')
code(B,r'''
source_text=(root/'src/fraud_pipeline/streaming.py').read_text()
start=source_text.index('                except queue.Empty:')
display(Markdown('```python\n'+source_text[start:source_text.index('                if control.abort.is_set():break',start)]+'\n```'))
display(pd.DataFrame([{'exit_code':0,'meaning':'complete, all scored'},{'exit_code':1,'meaning':'fatal system failure'},
    {'exit_code':2,'meaning':'invalid configuration/CLI'},{'exit_code':3,'meaning':'complete with failed records'},
    {'exit_code':130,'meaning':'interrupted before completion'}]))
logs=read('reports/phase5/release/reliability_serving.json')
display(pd.DataFrame([{'case':r['case'],'verification':r['status'],'application_exit':r['exit_code']} for r in logs['cases']]))
''')
md(B,'04.end',r'''
## 8. Run ownership, logs and release replacement

New run directories prevent append/overwrite. Input/model paths are protected; structured
JSONL stderr logs omit raw telemetry and unnecessary identities. Summary counters expose
incomplete/fatal execution rather than claiming success from equal counts. Flush is not
fsync or exactly-once durability. Identity tracking grows with unique session IDs.

Version1 delegates to the preserved reference loader; version2 strictly validates the
selected fitted release. Missing/corrupt/incompatible artifacts fail before acceptance,
with no refit, repair or automatic fallback. Explicit `MODEL_DIR=artifacts` selects the
reference. Trusted joblib is required; checksums do not authenticate an untrusted publisher.
The artifact can change only through a separately approved, verified versioned release.

Sources: [streaming contract](../docs/streaming.md), [artifact lifecycle](../docs/release_artifact.md),
[verification](../reports/phase5/release/review.md). Reproduce with
`make dev-build && make walkthrough-notebooks`. All displayed row-level data was synthetic;
no throughput inference should be drawn from these teaching examples.
''')
code(B,"temporary.cleanup()\nfit_guards.close()")

B='05_reliability_and_performance'
md(B,'05.title',r'''
# Reliability and performance: what was measured, and what it means

Read retained safe aggregates, not private predictions or operational logs. This notebook
does not rerun full replay, fault suites, classifier training or benchmarks. Small analytic
examples explain invariants and metrics. Separate **coverage**, **numerical parity**,
**predictive ranking** and **operational cost** throughout.
''')
code(B,SETUP)
md(B,'05.reconcile',r'''
## 1. Independent reconciliation is stronger than trusting a summary

The reference checker is independent of producer/worker/coordinator. It reads original
logical rows, runs offline batch extraction/inference, and checks output index, order,
identity, multiplicity, status, JSON issues, finite range and scores at rtol=atol=1e-12.
Input/artifact bytes and fitted state must remain unchanged. The stream has no labels,
so4,430 valid scores cannot establish detection accuracy.
''')
code(B,r'''
runs={m:[read(f'reports/phase5/release/benchmark-{m}-{i}.json') for i in (1,2,3)] for m in ['A12','U01']}
reconciliation=pd.DataFrame([{'release':m,'run':i+1,'rows':r['records'],'clean':r['counters']['clean'],
    'recovered':r['counters']['recovered'],'failed':r['counters']['failed'],'pending':r['queue']['pending'],
    'EOF':r['completion']['eof'],'load_calls':r['artifact']['load_calls'],
    'max_batch_stream_difference':r['reconciliation']['max_absolute_score_difference'],
    'independent_status':r['reconciliation']['status']} for m,items in runs.items() for i,r in enumerate(items)])
display(reconciliation)
assert reconciliation.rows.eq(4430).all() and reconciliation.clean.eq(4422).all() and reconciliation.recovered.eq(8).all()
''')
md(B,'05.reconcile_read',r'''
All six measured replays reconcile, but they repeat the same source:26,580 scored rows
are not26,580 independent new predictive observations. All eight known damaged sessions
retain enough substantive information to score; recovery coverage does not mean corruption
has no predictive cost. Independent here means a separate checker implemented by the same
agent; external review/retraining claims are not implied.
''')
md(B,'05.faults',r'''
## 2. Regression and fault evidence

The complete applicable suite had421 passes; the earlier270-test number was scoped.
Actual-serving negative cases must often return nonzero application exits while the
**verification itself passes**. Unexpected model/score/system failures are fatal rather
than ordinary record rejections. Deterministic gates cover saturation, the stale-Empty
race and both concurrent first-root orderings. Real signals and Docker stop verify drain
and cleanup. Destructive power-loss/disk-full and forced cancellation of uncooperative
native I/O were not claimed.
''')
code(B,r'''
verification=read('reports/phase5/release/verification_summary.json')
display(pd.DataFrame([verification['regression']]))
faults=read('reports/phase5/release/reliability_serving.json')
display(pd.DataFrame([{'case':r['case'],'verification':r['status'],'expected_application_exit':r['exit_code']} for r in faults['cases']]))
display(pd.DataFrame([{'invariant':'scored = clean + recovered','purpose':'genuine flushed scores'},
    {'invariant':'finalized = scored + failed','purpose':'terminal delivery accounting'},
    {'invariant':'received_not_accepted = received - accepted','purpose':'separate ingestion from enqueue'},
    {'invariant':'unfinalized = accepted - finalized','purpose':'expose incomplete accepted work'}]))
''')
md(B,'05.profile',r'''
## 3. Diagnose before optimizing

Component measurements found typed DataFrame construction and fitted preprocessing far
more expensive than classifier prediction. Python profiling adds overhead and intrusive
cProfile diagnostics are separate from normal-runtime timing. Isolated component timings
can overlap and come from different measurement boundaries; do not add them to fabricate
an exact application latency. The plot is a retained diagnostic, not a new benchmark.
''')
code(B,r'''
profile=read('reports/phase5/a14/component_profile.json')
components=pd.DataFrame(profile['rows']).groupby('operation',sort=False).mean(numeric_only=True)
chosen=['validation_extraction_no_profile','validation_extraction_with_profile','typed_frame','fitted_preprocessing','classifier_score_adapter']
display(components.loc[chosen,['mean_seconds']].assign(mean_ms=lambda x:x.mean_seconds*1000))
fig,ax=plt.subplots(figsize=(8,3));ax.barh(chosen,components.loc[chosen,'mean_seconds']*1000,color=COLORS[1]);ax.set(title='Retained component diagnosis: separate measured operations',xlabel='Mean milliseconds / call');plt.tight_layout();plt.show()
''')
md(B,'05.optimize',r'''
## 4. Local changes with unchanged semantics

First, candidate preprocessing reused the unchanged base validation for all66 non-UA
slots and validated the three remaining UA slots once, rather than repeating full checks.
Next, typed single-record allocation built the numeric block once and three nullable
Python-string columns. It did not introduce a second parser/validator or bypass joint
sensor/permission rules. Exact canonical/dtype/transform, schema-rejection, missing/unseen,
prediction and fitted-state tests protected correctness.

The earlier duplicate-validation study and later allocation study used different
workloads/boundaries. Their reduction percentages must not be added. Nor should an
isolated inference microbenchmark be called full application throughput.
''')
code(B,r'''
before_after=read('reports/phase5/a14/candidate_performance.json')
display(pd.DataFrame([{'fold':r['fold'],'before_ms':r['before_mean_seconds']*1000,
    'after_ms':r['after_mean_seconds']*1000,'fraction_reduced':r['fraction_reduced'],
    'exact_transform':r['exact_transformed_values_equal']} for r in before_after['rows']]))
display(Markdown('Later matched allocation study: **72.866368 → 27.566298ms (62.1687% lower)**. '
    'Source: [bounded-delta review](../reports/phase5/a15a/review.md); actual raw-to-score boundary, not queue/sink/load.'))
''')
md(B,'05.method',r'''
## 5. Controlled application benchmark

Use the original4,430 rows, one CPU quota, one BLAS/OpenMP thread, default queue64 and
unthrottled replay. Each release had a128-row warm-up and three measured fresh processes,
in predeclared order. Every measured output was reconciled outside the timing boundary.
These are host-cache warm-ups, not a reused warm model process. Both releases used the
same pinned native-build image; copied permissions/build provenance can produce a different
WSL Make image ID despite identical source/config bytes and runtime versions.
''')
code(B,r'''
summary=read('reports/phase5/release/benchmark_summary.json')
table=pd.DataFrame([{'release':m,'scored_per_second':v['throughput_scored_per_second']['mean'],
    'throughput_SD':v['throughput_scored_per_second']['sample_sd'],'processing_s':v['processing_seconds']['mean'],
    'startup_s':v['startup_seconds']['mean'],'child_CPU_s':v['child_cpu_seconds']['mean'],
    'max_child_RSS_MiB':v['child_peak_rss_mib']['max'],'max_container_MiB':v['container_peak_memory_mib']['max']} for m,v in summary['models'].items()])
display(table)
fig,ax=plt.subplots(figsize=(6,3));ax.bar(table.release,table.scored_per_second,yerr=table.throughput_SD,capsize=5,color=COLORS[:2]);ax.set(title='Matched full-stream throughput: three runs / release',ylabel='Genuinely scored sessions / processing second');plt.tight_layout();plt.show()
display(pd.DataFrame([{'matched_throughput_ratio':summary['matched_throughput_ratio_U01_over_A12'],
    'quota':runs['U01'][0]['environment']['cpu_quota'],'CPU':runs['U01'][0]['environment']['cpu_model']}]))
''')
md(B,'05.latency',r'''
## 6. Inference is not end-to-end latency

Inference includes observed shared extraction plus fitted preprocessing/classifier.
Worker time runs from dequeue to successful row flush. Queue time starts at successful
enqueue. End-to-end starts after logical parsing and includes queue-full blocking.
Producer blocking is separate from queue waiting. Processing throughput excludes model
startup/imports and summary; child CPU totals include them. Each full run retained all
observations (capacity8192), so quantiles are exact per-run linear quantiles. The table
averages per-run quantiles, not a pooled distribution. SD is descriptive, not a CI.
''')
code(B,r'''
latency=pd.DataFrame([{'release':m,'boundary':boundary,'P50_ms':v['p50']['mean'],'P95_ms':v['p95']['mean']}
    for m,item in summary['models'].items() for boundary,v in item['latency'].items()])
display(latency)
fig,axes=plt.subplots(1,2,figsize=(10,3))
for ax,boundary in zip(axes,['inference','end_to_end_scored']):
    d=latency[latency.boundary==boundary].set_index('release');d[['P50_ms','P95_ms']].plot.bar(ax=ax,color=COLORS[:2]);ax.set(title=boundary,ylabel='Milliseconds');ax.tick_params(axis='x',rotation=0)
plt.tight_layout();plt.show()
''')
md(B,'05.latency_read',r'''
Unthrottled ingestion deliberately fills the FIFO: U01 inference P95 is about42ms,
but end-to-end P95 is about2.48s. Confusing them would hide backlog. CPU/RSS are finite
host measurements; cgroup memory charges shared pages differently from process RSS,
so the two memory figures need not match. A bounded queue and bounded latency reservoirs
do not bound the growing unique-session identity set on an infinite stream.
''')
md(B,'05.sensitivity',r'''
## 7. Queue and arrival-rate sensitivity

Small128-row demonstrations vary capacity and paced arrival rate without selecting a
new default. Larger buffers absorb more records and can increase waiting without making
the classifier faster. A rate below service capacity can keep the queue nearly empty.
These are behavior demonstrations, not additional full-stream capacity estimates.
''')
code(B,r'''
sensitivity=pd.DataFrame([{'case':r['case'],'rows':r['records'],'queue_peak':r['queue']['peak'],
    'scored_per_s':r['timing']['throughput_scored_per_second'],'E2E_P95_ms':r['latency']['end_to_end_scored']['p95']*1000,
    'producer_blocked_s':r['queue']['producer_blocked_seconds'],'reference':r['reconciliation']['status']} for r in summary['sensitivity']])
display(sensitivity)
fig,ax=plt.subplots(figsize=(7,3));ax.bar(sensitivity.case,sensitivity.E2E_P95_ms,color=COLORS[:3]);ax.set(title='Retained short sensitivity: waiting changes with buffering',ylabel='End-to-end P95 (ms)');plt.xticks(rotation=12);plt.tight_layout();plt.show()
''')
md(B,'05.end',r'''
## Takeaways and remaining limits

The selected release improved measured application efficiency while preserving numerical
and rejection semantics. This is distinct from the retained U01 predictive improvement
and from candidate-only implementation timings. Recovery, score coverage, parity and
ranking answer different questions. There is no production SLA, calibrated probability,
untouched-test claim, infinite constant-memory proof or exactly-once durability guarantee.
Restart is a new replay, and native calls/external I/O remain cooperatively cancellable.

Sources: [full verification](../reports/phase5/release/review.md),
[controlled benchmark](../reports/phase5/release/benchmark.md),
[component diagnosis](../reports/phase5/a14/review.md),
[allocation evidence](../reports/phase5/a15a/review.md).
Reproduce: `make dev-build && make walkthrough-notebooks`. Retained experiments, full
replays and benchmarks are not rerun to execute this walkthrough.
''')


from analysis.monitoring_notebook import register
register(md, code, SETUP)


def build(name,narrative=None):
    definitions=BOOKS[name]
    keys={key for kind,key,_ in definitions if kind=='markdown'}
    if narrative is not None and set(narrative)!=keys:raise ValueError('Translation must cover every narrative key exactly')
    cells=[]
    for i,(kind,key,source) in enumerate(definitions):
        if narrative is not None and kind=='markdown':source=narrative[key]
        cell=nbf.v4.new_markdown_cell(source) if kind=='markdown' else nbf.v4.new_code_cell(source)
        cell.id=hashlib.sha256(f'{name}:{i}:{kind}'.encode()).hexdigest()[:12];cells.append(cell)
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--book',choices=BOOKS);p.add_argument('--narrative')
    p.add_argument('--export-narrative');p.add_argument('--suffix',default='');args=p.parse_args()
    selected=[args.book] if args.book else list(BOOKS)
    if args.export_narrative:
        Path(args.export_narrative).write_text(json.dumps({name:{key:text for kind,key,text in BOOKS[name] if kind=='markdown'} for name in selected},ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return
    translated=json.loads(Path(args.narrative).read_text(encoding='utf-8')) if args.narrative else None
    root=Path(__file__).resolve().parents[1]
    for name in selected:
        notebook=build(name,translated[name] if translated else None)
        NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
        notebook.metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':platform.python_version()}}
        for cell in notebook.cells:
            cell.metadata={}
            for output in cell.get('outputs',[]):
                if output.output_type=='error':raise RuntimeError('Notebook error output')
                if 'metadata' in output:output.metadata={}
        output=root/'notebooks'/(name+args.suffix+'.ipynb');nbf.validate(notebook);nbf.write(notebook,output)
        print(json.dumps({'notebook':output.name,'cells':len(notebook.cells),'executed_code_cells':sum(c.cell_type=='code' for c in notebook.cells),'fresh_kernel':True,'new_classifier_fits':0,'error_outputs':0}),flush=True)


if __name__=='__main__':main()
