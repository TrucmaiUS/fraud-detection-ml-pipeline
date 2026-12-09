"""Render A14 aggregate-only decision-gate tables and figures; never fits models."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    def read(name):return json.loads((directory/name).read_text())
    result=read('results.json');replay=read('baseline_replay.json');profile=read('component_profile.json')
    perf=read('candidate_performance.json');independent=read('independent_candidate_verification.json')
    serving=read('candidate_serving.json');optimized=read('candidate_serving_optimized.json');checks=read('verification.json')
    corruption_groups=read('corruption_subgroups.json')
    candidates=['F01-I00','F05-I00','U01-I00','U02-I00','F01-W05S','F01-W05I']
    colors={'F01-I00':'#55687b','F05-I00':'#ad7631','U01-I00':'#087f8c'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.6))
    for candidate in colors:
        summary=result['summary'][candidate]
        for ax,values in zip(axes,[summary['overall']['average_precision']['fold_values'],summary['subgroups']['outside_dominant_six']['average_precision']['fold_values']]):
            ax.plot([1,2,3],values,marker='o',color=colors[candidate],label=candidate)
    for ax in axes:ax.set_xticks([1,2,3]);ax.set_xlabel('Frozen S03 validation fold');ax.set_ylabel('Average Precision');ax.grid(alpha=.2)
    axes[0].set_title('All validation sessions');axes[1].set_title('Outside dominant six (13 / 20 / 30 positives)');axes[0].legend()
    fig.tight_layout();fig.savefig(directory/'fold_comparison.png');plt.close(fig)
    scenarios=['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry'];x=np.arange(4)
    fig,ax=plt.subplots(figsize=(9,3.8))
    for i,candidate in enumerate(colors):
        values=[result['summary'][candidate]['corruption'][s]['average_precision']['mean'] for s in scenarios]
        ax.plot(x+(i-1)*.12,values,linestyle='none',marker='o',markersize=8,label=candidate,color=colors[candidate])
    ax.set_xticks(x,['Blank\ntimestamp','Truncated\nsensor JSON','Invalid\nhandshake','Invalid\nretry count']);ax.set_ylabel('Mean fold Average Precision')
    ax.set_ylim(.7,.95);ax.set_title('Same fitted models, one raw corruption at a time');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(directory/'corruption_comparison.png');plt.close(fig)
    operations=['validation_extraction_no_profile','validation_extraction_with_profile','typed_frame','fitted_preprocessing','classifier_score_adapter']
    means=[np.mean([r['mean_seconds'] for r in profile['rows'] if r['operation']==n])*1000 for n in operations]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].barh(np.arange(5),means,color='#55687b');axes[0].set_yticks(np.arange(5),['Validate/extract','With Python profile','Typed frame','Fitted preprocessing','Classifier adapter'])
    axes[0].invert_yaxis();axes[0].set_xlabel('Warm component mean (ms)');axes[0].set_title('A12 diagnosis: 32 records × 3 repeats')
    for i,v in enumerate(means):axes[0].text(v+.4,i,f'{v:.2f}',va='center',fontsize=9)
    axes[0].set_xlim(0,max(means)*1.25)
    selected=[r for r in perf['rows'] if r['candidate']=='U01-I00'];positions=np.arange(3)
    axes[1].bar(positions-.17,[r['before_mean_seconds']*1000 for r in selected],.34,label='Before',color='#ad7631')
    axes[1].bar(positions+.17,[r['after_mean_seconds']*1000 for r in selected],.34,label='After',color='#087f8c')
    axes[1].set_xticks(positions,['Fold 1','Fold 2','Fold 3']);axes[1].set_ylabel('Raw → score mean (ms)');axes[1].set_title('U01 localized validation fix: matched ABBA');axes[1].legend()
    fig.tight_layout();fig.savefig(directory/'performance_diagnosis.png');plt.close(fig)

    def f(value):return f'{value:.6f}'
    def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'
    overall=[]
    for candidate in candidates:
        s=result['summary'][candidate];a=s['overall']['average_precision']
        overall.append([candidate,f(a['mean']),f(a['sample_sd_ddof1']),f(s['overall']['roc_auc']['mean']),f(s['overall']['recall_at_fpr_le_0.01']['mean']),f(s['subgroups']['outside_dominant_six']['average_precision']['mean'])])
    per_fold=[];outside=[]
    for candidate in candidates:
        for fold in [1,2,3]:
            row=next(r for r in result['rows'] if r['candidate']==candidate and r['fold']==fold);m=row['metrics']
            per_fold.append([candidate,fold,row['status'],f(m['average_precision']),f(m['roc_auc']),f(m['recall_at_fpr_le_0.01']['recall']),row['encoded_dimension']])
            r=next(r for r in result['subgroups'] if r['candidate']==candidate and r['fold']==fold and r['group']=='outside_dominant_six');m=r['metrics'];q=m['recall_at_fpr_le_0.01']
            outside.append([candidate,fold,r['composition']['positive'],r['composition']['negative'],f(m['average_precision']),f(m['roc_auc']),f(q['recall']),q['true_positives'],q['false_positives']])
    account=[]
    for candidate in ['F01-I00','F05-I00','U01-I00']:
        for r in result['account_distributions']:
            if r['candidate']==candidate and r['group']=='outside_dominant_six':
                account.append([candidate,r['fold'],r['accounts'],r['positive_containing_accounts'],r['mixed_class_accounts'],f(r['mixed_account_AP']['mean']),f(r['mixed_account_ROC_AUC']['mean'])])
    serving_rows=[]
    for candidate in candidates:
        rows=[r for r in (optimized['rows'] if candidate.startswith('U0') else serving['rows']) if r['candidate']==candidate]
        serving_rows.append([candidate,round(np.mean([r['bundle_bytes'] for r in rows])),f(np.mean([r['load_seconds'] for r in rows])*1000),f(np.mean([r['mean_end_to_end_seconds'] for r in rows])*1000)])
    outside_stress=[]
    for candidate in ['F01-I00','F05-I00','U01-I00']:
        for scenario in scenarios:
            metrics=corruption_groups['summary'][candidate][scenario]['outside_dominant_six']
            outside_stress.append([candidate,scenario,f(metrics['average_precision']['mean']),f(metrics['recall_at_fpr_le_0.01']['mean'])])
    timing=replay['observed_runtime']['timing'];old=np.mean([r['before_mean_seconds'] for r in selected])*1000;new=np.mean([r['after_mean_seconds'] for r in selected])*1000
    report=f'''# A14 targeted Phase 5 decision package

**P5-00–03 targeted scope complete. Phase 5 remains IN PROGRESS.** Recommend **U01-I00 (LR with UA major-only numeric representation)** as the challenger for explicit model/contract approval. It improves overall ranking, fold stability and known-corruption robustness while retaining meaningful use of all four raw sources. Unseen-account limitations remain material; this is not a highest-AP-only promotion or a claim that every objective improved. **The default remains immutable baseline-a12-v1, LR I00/F01. No candidate final refit, default replacement or comprehensive post-selection verification occurred.**

## Lifecycle finding and full baseline reference

The previous consumer used a stale Empty observation followed by producer_done. Deterministic event gates reproduced Empty → final enqueue → EOF/done → consumer exit: received=1/accepted=1/finalized=0/pending=1/unfinalized=1, EOF=true, exit=1/root completion. The minimal correction obtains a NEW nonblocking queue observation after completion. Since the only producer performs no puts after setting completion, a new Empty is then terminal. No qsize correctness, sentinel, queue.join or architecture change was introduced. Regression covers EOF, last enqueue, healthy graceful drain, fatal abort/root preservation, bounded saturation and thread cleanup. [Code](../../../src/fraud_pipeline/streaming.py), [gated regression](../../../tests/test_phase5.py).

Official production CLI full replay with unchanged A12 artifact: **4,430 received/accepted/genuinely scored/finalized; 4,422 clean / 8 recovered / 0 failed; 0 pending/unfinalized; load count=1; EOF=true; exit=0; fitted state unchanged**. Independent offline evaluator checks every original index, identity/multiplicity/order, status/issue list, genuine batch reference and all counters, without importing streaming orchestration. Max absolute score difference **{replay['max_absolute_score_difference']:.3g}**, rtol=atol=1e-12. The eight recoveries are exactly two missing timestamps, two truncated JSON, two invalid handshake values and two invalid retry counts. Input/artifact hashes unchanged.

The finite instrumented reference took **{timing['total_processing_seconds']:.3f}s**, **{timing['throughput_scored_per_second']:.3f} genuinely flushed scores/s**, queue capacity=64 / peak=64; not a controlled benchmark matrix. Source stream is unlabelled, so no stream accuracy/generalization claims are made. [Independent reconciliation](baseline_replay.json).

## Fixed experiments and observed comparisons

Versioned [experiment configuration](../../../configs/experiments.targeted.a14.v1.json) and [candidate UA contract](../../../configs/candidate_ua.a14.v1.json) were recorded before new fits. Exact A10 LR settings/A9 base preprocessing, original S03 indices/natural validation distribution/train-only fitting remain unchanged. **12 new fits PASS, 0 warnings; 6 exact F01/F05 fold results reused**. Actual summed classifier-fit wall time {sum(r.get('classifier_fit_seconds',0) for r in result['rows']):.3f}s; fit/diagnostic execution {result['wall_seconds']:.3f}s excluding initial context verification. No HPO, resampling, calibration or serving threshold selection.

{table(['Configuration','Mean AP','AP descriptive SD','ROC-AUC','Recall@FPR≤1%','Outside-six AP'],overall)}

Unweighted three-fold means/sample SD(ddof1) are descriptive, not confidence intervals. Full paired per-fold changes are in [results.json](results.json).

![Fold comparison](fold_comparison.png)

Source: actual retained/new frozen-fold predictions. Fold2 remains difficult, especially outside dominant accounts. U01 improves AP in folds 2–3, with a small fold 1 decline; its overall low-FPR recall also declines slightly in fold1. Full per-fold results:

{table(['Configuration','Fold','Fit status','AP','ROC-AUC','Recall@FPR≤1%','Encoded dimensions'],per_fold)}

### Candidate semantics and assignment compliance

F05 removes UA entirely. The original assignment explicitly values meaningful normalization/use of four raw fields and describes simply dropping them as a weak answer; it does not state a numeric UA performance acceptance rule. Retained approved scope deliberately represents all four sources. Therefore **F05 is valuable diagnostic evidence but is not recommended as final under that scope**.

Actual UA contains one gcapp application family, four major releases and 120 full versions; browser/device information is not supplied. No external enrichment or invented browser/device signal is used. U01 reuses the production three-format parser and canonical ua_major, removes minor/patch values AND masks, then applies train-only median/fallback0, StandardScaler(values only) and a fixed unscaled missing mask. U02 uses a training-only major-release one-hot vocabulary with fixed missing category/unseen all-zero. OS/channel remain structured predictors and UA consistency metadata, with no cross-fill. Both retain four-source coverage. U02 loses appreciable fold 1 AP and is not preferred.

The shared canonical source representation stays 69 slots. F05 projects 66→139 encoded; U01 projects 67→141 (64 numeric values + 64 masks + 13 categorical columns); U02 projects 67→144 (63 values + 63 masks + 13 structured-category + 5 major-category columns). A12 stays 69→145. Separate candidate contract/code, no overwrite of canonical v1.0.0. Synthetic missing/unseen/all-missing tests and actual retained-source eligibility checks PASS.

### Outside-dominant-six and account distributions

These are fixed Phase1 **label-aware retrospective diagnostics**, not independent tests or causal evidence. Outside support is only 13/20/30 positives, across 9/17/22 positive-containing accounts. Do not interpret fold SD as uncertainty coverage.

Outside prevalence is substantially lower than overall prevalence. AP is prevalence-sensitive, so the outside-versus-overall AP gap alone is not proof of a shortcut. Paired comparisons within the same subgroup, ROC-AUC, low-FPR diagnostics and account support provide additional context.

{table(['Configuration','Fold','Pos','Neg','AP','ROC-AUC','Low-FPR recall','TP','FP'],outside)}

The U01 outside-six fold-mean recall 0.287179 is slightly above baseline 0.283761, **but summed fold-diagnostic TP is17/63 versus18/63**: fold 1 gains one, fold 3 loses two. F05 has 18/63, W05S 19/63, W05I 18/63. Each fold/subgroup threshold is chosen solely by the approved descriptive diagnostic, with complete ties/integer FP feasibility; no deployment threshold is selected and no common calibrated operating point is implied. Mean AP improvement does not establish consistently better low-FPR detection. Sparse fold 2 account-macro AP also declines for U01.

{table(['Configuration','Fold','All accounts','Positive accounts','Mixed-class accounts','Mixed-account mean AP','Mixed-account mean AUC'],account)}

Account means condition on mixed-class support; one-class accounts have NOT_REPORTED AP/AUC and are counted separately. These means differ from session-weighted AP and can look optimistic when negative-only accounts are excluded. Full support/quantiles/recall distributions are in results.json; no account IDs are public.

### Account weighting: bounded negative evidence

W05S uses n_train(account)^(-1/2); W05I uses n_train(account)^(-1); each normalized to training mean1. All counts come only from original training folds, no validation labels/accounts, no native class_weight or class renormalization. These reduce unequal TOTAL account mass but **do not reduce dominant-six POSITIVE objective mass**, which slightly increases: overall account session frequency is not positive-label frequency. W05S outside AP gains mostly in fold 2, declines in folds 1/3; one extra outside diagnostic TP is insufficient evidence to combine or promote. Inverse weighting slightly reduces overall AP. Stop after the declared two configurations; no Cartesian combinations.

Weighting changes the fitted objective and score scale; outputs remain continuous ranking scores, not calibrated probabilities.

## Recovery robustness and serving feasibility

Same fitted fold models, original held-out rows and actual production raw extraction; separate blank timestamp/truncated sensor/invalid handshake/invalid retry scenarios. All scenarios retain full eligibility/genuine-score coverage; no direct transformed-column masking, refit or hidden stream labels. Matched comparisons, score-change summaries and all per-fold metrics are retained.

![Corruption comparison](corruption_comparison.png)

Source: actual same-fitted raw-input stress. U01 AP under invalid handshake≈0.82524 versus baseline≈0.78254, but its clean≈0.91327 still drops materially. Recovery success is score coverage, not reliable ranking. Timestamp stress slightly increases AP in this development study; this is not evidence to delete timestamps or intentionally corrupt production inputs.

Using only retained corruption predictions, the fixed outside-six diagnostic gives:

{table(['Configuration','Scenario','Outside mean AP','Outside low-FPR recall'],outside_stress)}

Source: [216 fixed subgroup checks](corruption_subgroups.json), zero new fits/scoring calls. U01 improves outside mean AP across these four scenarios, but invalid-retry low-FPR recall remains lower than A12. Full per-fold/support/paired changes are retained; overall corruption gains are not assumed to transfer uniformly outside dominant accounts. Existing F01 stress scores were also recomputed read-only as a shared numerical control/parity check; no baseline classifier retraining occurred.

Private experimental fold bundles: actual joblib round-trip, positive-class invariants, batch/single parity≤1e-12, no fitting and fitted-state invariance PASS. Nine-pin isolated serving environment imports no training/experiment/analysis code and has no imblearn/pytest/matplotlib dependency. No intermediate bundles are published.

{table(['Configuration','Mean fold-bundle bytes','Mean warm load ms','Mean raw→score ms'],serving_rows)}

Serving workloads: first 8 original held-out rows/fold plus 4 corrupted equivalents, one warmup, three repeats, CPU quota=1 / threads=1. Timings exclude queue/log/sink/imports, on a shared host. Existing final baseline loader intentionally does not accept experimental candidate contracts; dependency/numerical feasibility PASS does not close final candidate artifact T08. Promotion needs explicit model/contract approval, versioned metadata/loader compatibility and reproducible final refit. A12 remains executable/default/fallback.

Load timings are joblib deserialization only, excluding imports/final manifest compatibility checks; do not compare them to complete production load_artifact startup. Each benchmark fixture is an independent inference call with fresh identity scope; copied corruptions are not a replay that bypasses per-run duplicate policy.

## Performance diagnosis and localized improvement

![Performance diagnosis](performance_diagnosis.png)

Source: executed warm 32-row × 3 component diagnosis; intrusive cProfile separately labelled. Validation/extraction≈0.198ms versus profiled≈0.521ms, typed-frame≈37.085ms, preprocessing≈26.652ms, classifier≈0.130ms. The Python extraction profiler contributes≈0.323ms, so it is not the main root cause. [Component evidence](component_profile.json) includes CSV reading; [operational microdiagnosis](operational_profile.json) additionally measures queue operations, metric updates/snapshots, JSONL and terminal write/flush. These isolated costs exclude thread contention/real sink effects and are not additive replay latency.

The new UA candidate initially validated 69 fields, then its unchanged A9 base validated 66 again. Local correction checks exact 69-column header, validates 3 UA fields and delegates ALL 66 non-UA constraints (including joint sensor/permission checks) to A9base once. Protected core/artifact/default runtime unchanged. Matched ABBA 12 raw records/fold, same process/bundle/CPU quota=1 / threads=1: U01 mean **{old:.3f}→{new:.3f}ms**, **{100*(1-new/old):.1f}% lower**, per-fold reductions24.4–27.4%; U02 also improves. Full held-out and72stress comparisons after optimization have **max scoreΔ0**, transformed fixture values identical, fitted state unchanged. Independent rejection tests retain schema/order/dtype, UA/non-UA and joint constraints. [Before/after evidence](candidate_performance.json).

Canonical frame allocation and repeated pandas-heavy validation remain a larger opportunity. Optimizing protected core/source bindings would need a separate design/compatibility review; it was not changed just to obtain a speedup. No full application speedup, production SLA or constant-memory claim is made.

## Verification, failures and decision boundary

**{checks['regression_tests']['passed']} regression tests PASS in{checks['regression_tests']['seconds']:.2f}s**, including deterministic lifecycle tests, independent output-tamper rejection, candidate train-only/missing/unknown/constraints and accepted feature/artifact/metric regressions. Independent actual-data verifier checks **{independent['original_prediction_rows_checked']:,} retained held-out predictions**,18fold identities/metrics,54subgroups/train-onlyweights and72stress cases; all match. [Verification](verification.json), [independent checks](independent_candidate_verification.json).

Observed debugging failures are retained: initial candidate transformer lacked sklearn BaseEstimator tags (fixed before predictive fits); initial reuse metadata key mismatch aborted setup before any new fit (corrected fitted-layout read); independent checker initially mishandled valid NOT_REPORTED low-FPR support; added stop fixtures initially set stop only when advancing generator to EOF, corrected to deterministic enqueue boundary. None required altered predictive settings or rerunning any completed classifier fit. Host WSL/Ubuntu failed to launch the new Make test target; equivalent exact Docker test command succeeded. Build/source checks and direct production CLI remain usable; no WSL/system reset was performed.

**Recommendation:** approve U01-I00 as the balanced challenger for the next release, with explicit acknowledgment that outside-account low-FPR detection is NOT consistently improved. A12 is the alternative if avoiding that unresolved trade-off is prioritized. F05 is strongest diagnostic competitor but removes UA; U02/weights are not preferred. No arbitrary composite score, automatic promotion or highest-AP-only rule.

Further class-conditional positive-account balancing could directly target the unresolved objective mass: proposed future w_positive=N_positive/(A_positive*n_positive_for_account), w_negative=1, all train-fold-only. This would preserve total natural class mass while equalizing positive-account mass; risks sparse-label leverage and clean ranking loss. **NOT_AUTHORIZED as a third weighting configuration**, no fit performed. Narrow corruption-aware training remains a proposal only, no augmentation study. IMP04/F06 and IMP06/HPO/synthetic oversampling remain deferred.

Repeated S03 development/selection bias, sparse retrospective subgroup evidence and no untouched independent/temporal/hidden-stream test remain limitations. **Stop at Final Candidate Decision Gate.** Final model/contract approval and candidate refit/promotion, selected-release full replay/reconciliation, comprehensive faults/saturation/signals/CPU-memory/benchmark and clean-checkout packaging are NOT RUN/not authorized by this targeted package. All 12 intended new fits PASS; no candidate final refit, extra combination, model expansion or recruiter submission.
'''
    (directory/'review.md').write_text(report,encoding='utf-8')
    print('Rendered A14 aggregate report and three figures; no fits')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report-dir',type=Path,default=Path('reports/phase5/a14'))
    render(p.parse_args().report_dir)
