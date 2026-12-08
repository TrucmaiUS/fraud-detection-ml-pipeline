"""A11 aggregate-only review tables and figures; no estimator fitting or scoring."""
import json
from pathlib import Path
import statistics
import matplotlib.pyplot as plt

METRICS=('average_precision','roc_auc','recall_at_fpr_le_0.01')
LABELS={'M02':'LR','M04':'HGB','M08':'MLP','M01':'Dummy','M03':'RF'}


def generate(directory='reports/phase3/continuation'):
    directory=Path(directory)
    load=lambda name:json.loads((directory/name).read_text())
    bc,groups,stress,serving,isolated=(load(n) for n in ['bc_results.json','subgroups.json','robustness.json','serving.json','isolated_serving.json'])
    if bc['status_counts']!={'PASS':48,'FAIL':0,'NOT_RUN':0} or isolated['status']!='PASS':raise ValueError('Review requires complete evidence')
    selected=load('diagnostic_selection.json')['additional']
    def formatted(v):return f"{v['mean']:.6f} ± {v['sample_sd_ddof1']:.6f}" if v['status']=='REPORTED' else 'NOT_REPORTED'
    def value(metrics,key):return metrics[key]['recall'] if key==METRICS[2] else metrics[key]
    lines=['# Phase 3 B–E: bounded continuation review','',
        '**48 new classifier fits PASS (18 imbalance + 30 ablation); 0 FAIL, 0 NOT RUN, 0 INCOMPATIBLE.** '
        'Both approved ablation representatives completed within the budget guard. Stage A I00/F01 results and bundles were reused after checksum, '
        'configuration, original-index/identity/label and frozen-binding verification. No Stage A retraining occurred. '
        'Subgroups, stress and serving added zero classifier fits. Phase 3 remains **IN PROGRESS**; final model/imbalance approval, refit and final-artifact verification are pending.','',
        'The fixed [A11 protocol](../../../configs/experiments.continuation.v1.json) retains the A10 estimator settings, A9 preprocessing, '
        '69-slot canonical schema and three frozen S03 folds. [Effective B/C settings](bc_effective_config.json) were captured before fits. '
        'Only original training partitions fit medians/scalers/category vocabulary; transformations preserve original validation order. '
        'No stream data, calibration, serving threshold, HPO or hidden inner validation was used. All 48 fits had zero warnings and no convergence warning.','',
        '## Stage B: imbalance','',
        'I01 assigns original-fold sample weights N/(2×N_class), mean 1, with no native class_weight. I02 RandomOverSampler duplicates '
        'minority rows with replacement (no shrinkage); I03 RandomUnderSampler selects majority rows without replacement. '
        'Both use minority/majority ratio 0.25 and seed 42. Preprocessing is fitted on original rows, then training representations alone are weighted/resampled. '
        'Validation distribution and source indices are unchanged.','',
        '| Configuration | AP mean ± sample SD | ROC-AUC mean ± sample SD | R@1% mean ± sample SD | Paired ΔAP mean ± SD | Fit wall, 3 folds (s) |',
        '|---|---:|---:|---:|---:|---:|']
    for key,item in bc['summary']['B'].items():
        model,strategy=key.split('-');rows=[r for r in bc['rows'] if r['stage']=='B' and (r['model_id'],r['strategy'])==(model,strategy)]
        cost=f"{sum(r['timings']['estimator_fit']['wall_seconds'] for r in rows):.3f}" if rows else 'reused'
        lines.append(f"| {LABELS[model]} {strategy} | "+' | '.join(formatted(item['aggregate'][m]) for m in METRICS)+f" | {formatted(item['paired_vs_I00']['aggregate'][METRICS[0]])} | {cost} |")
    lines+=['','Unweighted means and sample SD (ddof=1) describe three finite paired fold values; SD is not a confidence interval. '
        'R@1% is the approved empirical diagnostic using integer FPR feasibility and whole score ties. Diagnostic thresholds are never serving thresholds.','',
        '| Configuration / fold | Status | AP | ROC-AUC | R@1% | ΔAP / ΔROC / ΔR versus I00 |',
        '|---|---|---:|---:|---:|---:|']
    for key,item in bc['summary']['B'].items():
        model,strategy=key.split('-');rows=bc['stage_a_reused_rows'] if strategy=='I00' else bc['rows']
        for row in [r for r in rows if r['model_id']==model and r['strategy']==strategy and r['variant']=='F01']:
            delta=next(r['metrics'] for r in item['paired_vs_I00']['per_fold'] if r['fold']==row['fold'])
            lines.append(f"| {key} / {row['fold']} | {row['status']} | "+' | '.join(f'{value(row["metrics"],m):.6f}' for m in METRICS)+' | '+' / '.join(f'{value(delta,m):+.6f}' for m in METRICS)+' |')
    lines+=['','![Paired imbalance effects](imbalance.png)','',
        'LR ROS has a small mean AP increase (+0.001971) concentrated in fold 2; AP falls in folds 1 and 3. Its low-FPR recall improves '
        'in folds 2 and 3, with a small decline in fold 1. LR balanced weighting and undersampling lower AP on all folds. '
        'Every HGB treatment lowers mean AP; its largest degradation remains fold 2. There is no consistent ranking improvement across all folds. '
        'These changes are more than a claim about score location: AP/ROC measure ranking, whereas the held-out low-FPR optimum is a separate diagnostic. '
        'No score is claimed calibrated; weighting/resampling changes the training objective/class prior and may change score interpretation.','',
        '| Fold / treatment (same sampling for both families) | Original neg / pos | Result neg / pos | Achieved ratio | Unique original sessions | Unique accounts | Duplicate rows | Dominant-six positive share, before → after | Max-account positive share, before → after | Dominant-six objective weight share |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in [r for r in bc['rows'] if r['stage']=='B' and r['model_id']=='M02']:
        a,b=row['treatment']['before'],row['treatment']['after']
        lines.append(f"| {row['fold']} / {row['strategy']} | {a['negative']} / {a['positive']} | {b['negative']} / {b['positive']} | {b['minority_majority_ratio']:.6f} | {b['unique_original_sessions']} | {b['unique_accounts']} | {b['duplicated_session_rows']} | {a['dominant_six_positive_share']:.3%} → {b['dominant_six_positive_share']:.3%} | {a['max_account_positive_share']:.3%} → {b['max_account_positive_share']:.3%} | {b['dominant_six_objective_weight_share']:.3%} |")
    lines+=['','Requested ROS/RUS ratio is 0.25; integer class counts can make ROS slightly lower than 0.25. '
        'Oversampling adds no independent sessions/accounts and retains the dominant-positive-account concentration; duplicated positives do not constitute additional independent evidence. '
        'Its maximum account share of training rows rises from about 1.36% to 5.19–6.10%, while the largest account share among positives changes only modestly '
        '(fold 2 increases from 29.44% to 29.93%; folds 1/3 decrease). Dominant-six objective mass rises from about 4.2–4.4% to 17.7–18.9% under ROS, '
        'and to 44.5–46.4% under balanced weights. Thus unchanged unique-account support does not resolve account concentration. '
        'Balanced class weights are not account-aware weights. Exact counts, sampler parameters, weight ranges, account support and timing are in [B/C results](bc_results.json).','',
        '## Stage C: feature contribution','',
        'I00 is retained for both families. F00 keeps structured numeric/categorical fields; F01 is the full baseline; '
        'F02/F03/F04/F05 remove sensor/timestamp/permission/UA-derived groups respectively. Dependent values, fixed masks, encodings and '
        'provenance are removed together. Structured sensor_consistency remains a structured feature. '
        'Every variant retained substantive-source eligibility for all original training and validation rows, before imputation. No evaluation row was dropped.','',
        '| Configuration | AP mean ± SD | ROC-AUC mean ± SD | R@1% mean ± SD | Paired ΔAP versus full | Paired ΔROC | Paired ΔR |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,item in bc['summary']['C'].items():
        lines.append(f"| {key} | "+' | '.join(formatted(item['aggregate'][m]) for m in METRICS)+' | '+' | '.join(formatted(item['paired_vs_F01']['aggregate'][m]) for m in METRICS)+' |')
    lines+=['','| Configuration / fold | Status | AP | ROC-AUC | R@1% | Paired ΔAP / ΔROC / ΔR | Encoded dimension |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in [r for r in bc['rows'] if r['stage']=='C']:
        item=bc['summary']['C'][f"{row['model_id']}-{row['variant']}"]
        delta=next(r['metrics'] for r in item['paired_vs_F01']['per_fold'] if r['fold']==row['fold'])
        lines.append(f"| {row['model_id']}-{row['variant']} / {row['fold']} | PASS | "+' | '.join(f'{value(row["metrics"],m):.6f}' for m in METRICS)+' | '+' / '.join(f'{value(delta,m):+.6f}' for m in METRICS)+f" | {row['encoded_dimension']} |")
    lines+=['','![Controlled ablation effects](ablation.png)','',
        'Sensor removal reduces AP for both models on every fold. Full versus structured-only is model-dependent: full LR improves mean AP, '
        'while HGB structured-only exceeds full HGB on average because of fold 2. Removing UA version increases HGB AP on all folds '
        'and LR AP on folds 2/3; LR fold 1 changes by −0.000009. The HGB fold-2 increase is particularly large. '
        'Timestamp and permission effects are smaller and mixed. '
        'This is incremental contribution under fixed estimators/preprocessing and these development folds, not causality or universal feature importance. '
        'Ablation changes representation dimensions and optimization behavior. No feature schema or final submission scope was changed: all four raw feature groups remain deliberately represented. '
        'F06 was not executed.','',
        '## Retrospective account-concentration diagnostic','',
        '**Exploratory and label-aware:** the six accounts were fixed from Phase 1 positive counts before subgroup metrics. '
        'This is neither independent test performance nor causal evidence. Existing F01 predictions only: five Stage A I00 models and six Stage B treatments, '
        '99 fold/group evaluations, zero retraining. AP depends strongly on prevalence; subgroup AP values should be read with their base rates and small positive support.','',
        '| Fold / subgroup | Rows | Positive / negative | Prevalence | Accounts | Positive-containing accounts | FPR step |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in [r for r in groups['rows'] if r['model_id']=='M02' and r['strategy']=='I00']:
        c=row['composition'];lines.append(f"| {row['fold']} / {row['group']} | {c['rows']} | {c['positive']} / {c['negative']} | {c['prevalence']:.4%} | {c['accounts']} | {c['positive_containing_accounts']} | {1/c['negative']:.6f} |")
    lines+=['','| Configuration / subgroup | AP mean ± SD | ROC-AUC mean ± SD | R@1% mean ± SD |','|---|---:|---:|---:|']
    for key,item in groups['summary'].items():lines.append(f"| {key} | "+' | '.join(formatted(item[m]) for m in METRICS)+' |')
    lines+=['','![Subgroup AP and prevalence context](subgroups.png)','',
        'Outside the dominant six, LR I00 AP is 0.350762 / 0.050693 / 0.105095 across folds (mean 0.168850), '
        'HGB I00 mean AP is 0.072875 and MLP I00 is 0.142796. Only 13/20/30 outside positives support these fold estimates. '
        'LR outside ROC-AUC also falls to 0.869897 and low-FPR recall to 0.283761, versus 0.983979 and 0.838307 overall; '
        'the concern therefore extends beyond the subgroup prevalence effect on AP. LR ROS outside AP is 0.179288, '
        'with the same mean low-FPR recall as I00 and no clear resolution of sparse support. '
        'This exposes a material generalization limitation obscured by aggregate AP, and does not establish performance on a new independent account population. '
        'The dominant-six subgroup has fewer than 100 negatives per fold, so its low-FPR diagnostic is explicitly NOT_REPORTED rather than optimized at inadequate resolution. '
        'Per-fold support and metrics for every configuration are retained in [subgroups.json](subgroups.json).','',
        '## Stage D: recovery robustness without refit','',
        'LR I00 and HGB I00 are required. LR ROS is the sole added treatment under the predeclared material-competitiveness rule '
        '(mean AP loss ≤0.01 plus improved low-FPR recall on at least two folds, or AP improvement on every fold). No HGB treatment qualified. '
        '[Selection evidence](diagnostic_selection.json) was written before stress. Each single corruption affects every original validation session separately: '
        'event_ts becomes blank; sensor_payload loses its final character; handshake_ms becomes N/A; retry_count becomes "-". '
        'These raw fields are re-extracted by production code; no transformed-column masking or classifier/preprocessor fitting occurs.','',
        'All four scenarios retained eligibility and genuine finite [0,1] scores for all 15,368 out-of-fold sessions per configuration. '
        'All three fold models retained unchanged fitted state. The 36 scenario/fold evaluations used 184,416 genuine corrupted-input scores. '
        'Matched-sample and full-original comparisons coincide because coverage is complete. Original raw values were valid for these four fields; '
        'expected missingness elsewhere remains as originally observed. Truncated JSON is not reconstructed: the sensor group becomes unavailable, with other sources supporting eligibility.','',
        '| Configuration / scenario | Corrupted AP mean ± SD | Paired ΔAP mean ± SD | Paired ΔROC mean ± SD | Paired ΔR mean ± SD |',
        '|---|---:|---:|---:|---:|']
    for key,item in stress['summary'].items():
        lines.append(f"| {key} | {formatted(item['aggregate']['average_precision'])} | "+' | '.join(formatted(item['paired_vs_matched_original']['aggregate'][m]) for m in METRICS)+' |')
    lines+=['','| Configuration / fold / scenario | Eligible / original | ΔAP | ΔROC | ΔR | Mean signed score Δ | Mean absolute score Δ | P95 absolute score Δ | Maximum absolute score Δ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in stress['rows']:
        c=row['comparison'];s=c['score_changes'];lines.append(f"| {row['model_id']}-{row['strategy']} / {row['fold']} / {row['scenario']} | {c['eligible_rows']} / {c['original_rows']} | "+' | '.join(f'{c["metric_changes"][m]:+.6f}' for m in METRICS)+f" | {s['mean_signed']:+.6f} | {s['mean_absolute']:.6f} | {s['p95_absolute']:.6f} | {s['max_absolute']:.6f} |")
    lines+=['','![Raw-input recovery stress](robustness.png)','',
        'Finite-score recovery preserves availability, not predictive reliability. Missing handshake has the largest AP loss '
        '(LR I00 −0.111813; HGB I00 −0.173941); truncated sensors also hurt both families, retry loss is material, and timestamp loss is small/mixed. '
        'LR ROS does not eliminate this sensitivity. These controlled single-corruption scenarios are not a production corruption frequency/distribution '
        'or hidden-stream performance estimate. Scenario source states, missingness, coverage and full per-fold metrics are in [robustness.json](robustness.json).','',
        '## Stage E: intermediate serving evidence','',
        'The same actual LR/HGB/MLP I00 bundles plus LR ROS were evaluated on 64 deterministically evenly spaced original validation records per fold. '
        'Eight warmup calls precede three repetitions: 192 timed calls per bundle, 12 bundles, 2,304 measured calls. '
        'The same 192 unique original validation sessions are reused across four configurations: 768 configuration/fold sample uses '
        '(the serving JSON field distinct_fold_sample_records counts these uses, not globally distinct sessions). '
        'The raw-record → extraction/eligibility → typed canonical frame → fitted preprocessing → classifier score boundary includes all component timers '
        'and excludes CSV parsing, dataset-level identity reservation, queue/sink/logging, imports and model load. This is a bounded sequential benchmark, '
        'not streaming throughput or a production SLA. Three repeated loads measure warm OS-cache joblib.load, excluding startup/imports.','',
        '| Configuration / fold | E2E median / P95 (ms) | Classifier-only median (ms) | Artifact bytes | Load median (ms) | Serialization (ms) | Max batch-single score difference |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in serving['rows']:
        t=row['timing_ms'];lines.append(f"| {row['model_id']}-{row['strategy']} / {row['fold']} | {t['end_to_end_ms']['median']:.3f} / {t['end_to_end_ms']['p95']:.3f} | {t['classifier_score_ms']['median']:.3f} | {row['artifact_bytes']} | {row['load_ms']['median']:.3f} | {row['serialization_ms']:.3f} | {row['batch_single_max_absolute_score_difference']:.3g} |")
    lines+=['','![Inference components](serving.png)','',
        'Component bars are means from the same measured calls; their sum equals end-to-end mean. Typed frame construction and validation/preprocessing '
        'costs are visible separately from classifier computation. Finite bounded measurements include scheduler variation; no latency guarantee is inferred. '
        'Actual compressed serialization round-trips preserve scores; batch and single-record predictions match retained original scores at rtol=atol=1e-12 '
        'and do not mutate fitted state. Measurements used a shared development host while a dependency image was downloading/building; '
        'the inference container had a fixed one-CPU quota, but host-wide CPU/I/O exclusivity was not enforced. Treat timings as observed exploratory costs.','',
        f"The isolated serving image verified **{isolated['total_records']} actual sample scores across 12 bundles**, with batch/single parity and no training orchestration import. "
        'The dependency closure adds approved exact pandas 3.1.2, python-dateutil 4.0.0 and tzdata 2026.6 because A9 typed frames require pandas, '
        'and explicitly pins the already-approved cloudpickle 3.1.3 dependency of joblib. sklearn/numpy/scipy/joblib/threadpoolctl pins and the base digest remain unchanged. '
        'imbalanced-learn, pytest and matplotlib are absent. [Isolated proof](isolated_serving.json), [serving measurements](serving.json) and '
        '[timing configuration](serving_effective_config.json) describe the exact boundaries. This closes intermediate-bundle compatibility only; '
        'full final-artifact T08, final dependency manifest and streaming/runtime tests remain pending.','',
        '## Final model review recommendation','',
        '**Recommend LR I00 with the approved full F01 representation, subject to explicit user approval before final refit.** '
        'It combines strong three-fold AP/ROC/low-FPR recall, lower AP instability than HGB, inexpensive fitting, a small transparent linear estimator '
        'and reproducible preprocessing. Its coefficients remain conditional associations after scaling/encoding, not causal explanations. '
        'The full evidence does not justify extra resampling complexity for a small, inconsistent AP gain: LR ROS is the nearest alternative '
        '(slightly better mean AP and low-FPR recall, largely fold-2 driven) but duplicates concentrated accounts and remains recovery-sensitive. '
        'HGB I00 offers nonlinear/native-NaN behavior but weaker full-feature AP/stability, especially fold 2, and larger handshake/sensor stress losses. '
        'MLP I00 remains a viable ranking alternative with stronger AP than HGB and verified intermediate serving feasibility, at the cost of less direct '
        'interpretability and a more complex optimizer; no new MLP training or unauthorized imbalance study was run.','',
        'Selection uses no arbitrary composite or highest-AP-only rule. The most consequential limitation is sparse, weaker performance outside the '
        'dominant-positive accounts, followed by meaningful predictive degradation despite successful parser recovery. '
        'F05 mean AP (LR 0.912506; HGB 0.901072) exceeds the corresponding full-feature baselines; those ablations were not shortlisted '
        'for stress/serving and remove the UA-derived group required by the retained full-feature direction. The UA ablation result is a '
        'feature hypothesis/review consideration, not permission to alter final F01. Grouped development CV is selection-biased after repeated comparisons; '
        'there is no untouched test, future-time/hidden-stream evidence, calibrated probability claim or approved operational threshold.','',
        '## Execution, verification and next gate','',
        f"B/C runner wall: {bc['wall_seconds']:.3f}s; classifier-fit wall sum: {sum(r['timings']['estimator_fit']['wall_seconds'] for r in bc['rows']):.3f}s. "
        f"Raw stress wall: {stress['wall_seconds']:.3f}s; serving benchmark wall: {serving['wall_seconds']:.3f}s. "
        'Binding/extraction/import/Docker/build/test/report/publication costs are separate from fit timing. AMD Ryzen 7 8845H, Linux x86-64, '
        'Python 3.12.16, sklearn 1.8.0; one Docker CPU quota, one BLAS/OpenMP thread and sequential execution prevent nested parallelism. '
        'Per-fit wall/process CPU, iterations, effective parameters and account composition are retained in the JSON evidence.','',
        '**86 synthetic tests PASS** (41 accepted experiment regression tests + 45 A11 tests), including independently specified '
        'weight/sampling counts, provenance removal, subgroup support, raw corruption, matched coverage, train-only fitting and single-score/serialization parity. '
        'Initial test-development failures were assertion errors (sensor-name substring and manifest key), corrected without production semantic changes. '
        'Accepted EDA/notebook/Phase2 verification/Stage A fits were not rerun. Independent arithmetic checks of retained new predictions and publication '
        'checks are recorded in the internal handoff. No fit retries with altered settings occurred.','',
        'Reproduction uses supplied private training data, existing exact frozen S03/account table, retained accepted Stage A private bundles/predictions '
        'and the approved experiment image; public synthetic tests need none of these private inputs. See [reproduction instructions](../../../docs/phase3_continuation.md). '
        'Private inputs/assignments/predictions/intermediate bundles and both Vietnamese notebooks are excluded from publication.','',
        '**Next gate:** independent review of this package, then explicit approval of the final model/imbalance strategy and final refit/artifact task. '
        'No final refit, final serving artifact, Phase 4 runtime, I04/I05/F06, recruiter submission or additional experiment scope was executed.']
    (directory/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':10,'figure.dpi':130})
    for stage,variants,reference,file,title in [('B',['I01','I02','I03'],'I00','imbalance.png','Imbalance: paired AP changes from original-distribution baseline'),
        ('C',['F00','F02','F03','F04','F05'],'F01','ablation.png','Ablation: paired AP changes from full representation')]:
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
        for axis,model in zip(axes,['M02','M04']):
            for i,variant in enumerate(variants):
                item=bc['summary'][stage][f'{model}-{variant}'];values=[r['metrics']['average_precision'] for r in item[f'paired_vs_{reference}']['per_fold']]
                axis.scatter([i-.12,i,i+.12],values,c=['#0072B2','#D55E00','#009E73'],s=32)
                axis.plot([i-.18,i+.18],[statistics.mean(values)]*2,color='black')
            axis.axhline(0,color='grey',linewidth=.8);axis.set_xticks(range(len(variants)),variants);axis.set_title(LABELS[model]);axis.set_xlabel('Controlled variant')
        axes[0].set_ylabel('AP difference (variant − baseline)');fig.suptitle(title+'\nBlue/orange/green: folds 1/2/3; black: unweighted mean',fontsize=11)
        fig.tight_layout();fig.savefig(directory/file);plt.close(fig)
    fig,axis=plt.subplots(figsize=(11,4))
    names=['M02-I00','M02-I02','M04-I00','M08-I00']
    for i,group in enumerate(['all','dominant_six','outside_dominant_six']):
        axis.bar([j+(i-1)*.25 for j in range(len(names))],[groups['summary'][f'{n}-{group}']['average_precision']['mean'] for n in names],width=.25,label=group)
    axis.set_xticks(range(len(names)),names);axis.set_ylabel('Mean fold AP');axis.set_ylim(0,1.04);axis.legend(loc='upper left',bbox_to_anchor=(1.01,1));axis.set_title('Fixed retrospective groups: AP differs with account mix and prevalence')
    fig.tight_layout();fig.savefig(directory/'subgroups.png');plt.close(fig)
    configs=['M02-I00','M04-I00','M02-I02'];scenarios=['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']
    grid=[[stress['summary'][f'{c}-{s}']['paired_vs_matched_original']['aggregate']['average_precision']['mean'] for s in scenarios] for c in configs]
    fig,axis=plt.subplots(figsize=(9,3.4));im=axis.imshow(grid,cmap='RdBu',vmin=-.18,vmax=.18,aspect='auto')
    axis.set_xticks(range(4),['Blank timestamp','Truncated sensor','Invalid handshake','Invalid retry']);axis.set_yticks(range(3),configs)
    for i,row in enumerate(grid):
        for j,v in enumerate(row):axis.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if v<-.1 else 'black')
    axis.set_title('Same fitted models: mean paired AP change after raw corruption');fig.colorbar(im,ax=axis,label='AP change');fig.tight_layout();fig.savefig(directory/'robustness.png');plt.close(fig)
    components=['extraction_ms','canonical_frame_ms','preprocessing_ms','classifier_score_ms'];fig,axis=plt.subplots(figsize=(12,6));left=[0.]*len(serving['rows'])
    for component in components:
        values=[r['timing_ms'][component]['mean'] for r in serving['rows']];axis.barh(range(len(left)),values,left=left,label=component.replace('_ms',''));left=[a+b for a,b in zip(left,values)]
    axis.set_yticks(range(len(left)),[f"{r['model_id']}-{r['strategy']} / fold {r['fold']}" for r in serving['rows']]);axis.set_xlabel('Mean milliseconds per single raw record');axis.set_title('Measured inference components; one CPU, same-call boundaries');axis.legend(loc='lower left',bbox_to_anchor=(1.01,0));fig.tight_layout();fig.savefig(directory/'serving.png');plt.close(fig)
    print('Aggregate review and five figures generated; no models executed')


if __name__=='__main__':generate()
