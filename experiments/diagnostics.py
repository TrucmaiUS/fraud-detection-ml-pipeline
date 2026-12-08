"""A11: existing-prediction subgroup diagnostics and same-fitted raw-input stress."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.common import sha256, write_json
from analysis.freeze import fingerprint
from experiments.continuation import Context
from experiments.stage_a import require
from experiments.protocols import (METRICS, aggregates, supported_metrics, paired_differences,
    metric_value, paired_coverage, corrupt_record)
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import STREAM_COLUMNS, canonical_frame
from fraud_pipeline.inference import validate_scores


def continuation_results(ctx):
    result=json.loads((ctx.report/'bc_results.json').read_text())
    prepared=json.loads((ctx.report/'bc_effective_config.json').read_text())
    require(prepared['protocol_sha256']==sha256(ctx.root/'configs/experiments.continuation.v1.json'),'Continuation protocol changed')
    require(prepared['frozen_document_sha256']==ctx.proof['private_document_sha256'],'Continuation frozen binding differs')
    require(prepared['effective_estimators']==ctx.prepared_a['effective_estimators'],'Continuation estimator configuration differs')
    for name,expected in prepared['code_sha256'].items():require(sha256(ctx.root/name)==expected,'Continuation implementation changed')
    directory=ctx.private/result['private_run_name']
    for row in result['rows']:
        require(row['status']=='PASS','Diagnostic reuse requires completed fits')
        folder=directory/row['experiment_id'];identity=json.loads((folder/'reuse_identity.json').read_text())
        require(identity['row']==row,'Retained experiment identity differs')
        require(identity['protocol_sha256']==prepared['protocol_sha256'],'Retained protocol differs')
        for file,key in [('fold_inference.joblib','fold_inference_sha256'),('heldout_predictions.csv','heldout_predictions_sha256')]:
            require(sha256(folder/file)==identity[key],'Retained evidence checksum mismatch')
        if row['stage']=='B':
            with (folder/'heldout_predictions.csv').open(newline='') as h:predictions=list(csv.DictReader(h))
            idx=ctx.fold(row['fold'])['validation']
            require([int(p['source_index_zero_based']) for p in predictions]==idx,'Continuation validation indices changed')
            require(all(p['session_id']==ctx.outcomes[i].session_id and p['account_id']==ctx.outcomes[i].account_id and int(p['label'])==ctx.y[i] for p,i in zip(predictions,idx,strict=True)),'Continuation identity/label mismatch')
            ctx.scores[(row['model_id'],row['strategy'],row['fold'])]=validate_scores(np.array([float(p['positive_score']) for p in predictions]),len(idx))
    return result,directory


def bundle_for(ctx,result,directory,model,strategy,fold):
    if strategy=='I00':return ctx.accepted_bundle(model,fold)
    key=(model,strategy,fold)
    if key not in ctx.bundles:
        row=next(r for r in result['rows'] if r['stage']=='B' and (r['model_id'],r['strategy'],r['fold'])==key)
        bundle=joblib.load(directory/row['experiment_id']/'fold_inference.joblib')
        require(fingerprint(bundle.preprocessor.manifest())==row['preprocessing_manifest_sha256'],'Loaded continuation preprocessing differs')
        ctx.bundles[key]=bundle
    return ctx.bundles[key]


def choose_treatments(result):
    selected=[];evidence={}
    for model in ['M02','M04']:
        candidates=[];evidence[model]={}
        for strategy in ['I01','I02','I03']:
            entry=result['summary']['B'][f'{model}-{strategy}']
            ap=entry['paired_vs_I00']['aggregate']['average_precision']['mean']
            per=entry['paired_vs_I00']['per_fold']
            ap_better=all(metric_value(r['metrics'],'average_precision')>0 for r in per)
            recall_better=sum(metric_value(r['metrics'],'recall_at_fpr_le_0.01')>0 for r in per)
            qualifies=(ap>=-.01 and recall_better>=2) or ap_better
            evidence[model][strategy]={'mean_paired_AP_change':ap,'AP_better_all_folds':ap_better,'low_FPR_recall_better_folds':recall_better,'qualifies':qualifies}
            if qualifies:candidates.append((entry['aggregate']['average_precision']['mean'],strategy))
        if candidates:selected.append((model,max(candidates)[1]))
    return selected,evidence


def serving_raw(raw):return {name:raw[name] for name in STREAM_COLUMNS}


def subgroups(ctx,result):
    configurations=[(m,'I00') for m in ['M01','M02','M03','M04','M08']]+[(m,s) for m in ['M02','M04'] for s in ['I01','I02','I03']]
    rows=[]
    for model,strategy in configurations:
        for fold in [1,2,3]:
            idx=ctx.fold(fold)['validation'];y=ctx.y[idx];accounts=ctx.accounts[idx];scores=ctx.scores[(model,strategy,fold)]
            heavy=np.isin(accounts,list(ctx.heavy))
            for group,mask in [('all',np.ones(len(y),dtype=bool)),('dominant_six',heavy),('outside_dominant_six',~heavy)]:
                labels=y[mask];groups=accounts[mask]
                rows.append({'model_id':model,'strategy':strategy,'fold':fold,'group':group,'status':'PASS',
                    'composition':{'rows':int(mask.sum()),'positive':int(labels.sum()),'negative':int(len(labels)-labels.sum()),
                        'prevalence':float(labels.mean()) if len(labels) else None,'accounts':len(set(groups)),
                        'positive_containing_accounts':len(set(groups[labels==1]))},'metrics':supported_metrics(labels,scores[mask])})
    summary={f'{m}-{s}-{g}':aggregates([r for r in rows if (r['model_id'],r['strategy'],r['group'])==(m,s,g)])
        for m,s in configurations for g in ['all','dominant_six','outside_dominant_six']}
    output={'scope':'Exploratory label-aware retrospective diagnostic; fixed Phase 1 group; not independent test or causal evidence',
        'fixed_membership_source_sha256':ctx.heavy_source_sha,'classifier_fits':0,'rows':rows,'summary':summary}
    write_json(ctx.report/'subgroups.json',output)
    return output


def stress(ctx,result,directory,selected):
    configurations=[('M02','I00'),('M04','I00')]+selected
    rows=[];scenario_accounting={};started=time.perf_counter()
    private=ctx.private/'stress';private.mkdir(exist_ok=True)
    for scenario in ctx.protocol['robustness']['scenarios']:
        print('Raw corruption:',scenario,flush=True)
        features=[extract_record(corrupt_record(serving_raw(raw),scenario)) for raw in ctx.raw]
        frame=canonical_frame(features,index=ctx.frame.index)
        eligible=np.array([o.eligible and bool(f.substantive_sources) for o,f in zip(ctx.outcomes,features,strict=True)])
        scenario_accounting[scenario]={'rows':len(features),'eligible':int(eligible.sum()),'ineligible':int((~eligible).sum()),
            'quality':dict(Counter('recovered' if f.issue_codes else 'clean' for f in features)),
            'issue_counts':dict(Counter(code for f in features for code in f.issue_codes)),
            'canonical_missing':{n:int(frame[n].isna().sum()) for n in frame.columns},
            'source_state_counts':{ctx.protocol['robustness']['scenarios'][scenario]['field']:dict(Counter(f.states[ctx.protocol['robustness']['scenarios'][scenario]['field']] for f in features))}}
        for model,strategy in configurations:
            for fold in [1,2,3]:
                idx=ctx.fold(fold)['validation'];mask=eligible[idx]
                bundle=bundle_for(ctx,result,directory,model,strategy,fold);state=joblib.hash(bundle)
                scores=np.full(len(idx),np.nan);scores[mask]=bundle.predict_canonical(frame.iloc[idx].loc[mask])
                require(joblib.hash(bundle)==state,'Raw stress inference mutated fitted state')
                comparison=paired_coverage(ctx.y[idx],ctx.scores[(model,strategy,fold)],scores,mask)
                rows.append({'model_id':model,'strategy':strategy,'fold':fold,'scenario':scenario,'status':'PASS',
                    'metrics':comparison['corrupted'],'comparison':comparison,'fitted_state_unchanged':True})
                np.savez_compressed(private/f'{model}-{strategy}-f{fold}-{scenario}.npz',source_indices=idx,eligible=mask,positive_scores=scores)
    summary={}
    for model,strategy in configurations:
        base=[ctx.refs[(model,'I00',f)] for f in [1,2,3]] if strategy=='I00' else [r for r in result['rows'] if r['stage']=='B' and (r['model_id'],r['strategy'])==(model,strategy)]
        for scenario in ctx.protocol['robustness']['scenarios']:
            current=[r for r in rows if (r['model_id'],r['strategy'],r['scenario'])==(model,strategy,scenario)]
            # Aggregate the matched comparisons, including partial coverage explicitly.
            matched=[{**r,'metrics':r['comparison']['matched_original']} for r in current]
            summary[f'{model}-{strategy}-{scenario}']={'aggregate':aggregates(current),
                'paired_vs_matched_original':paired_differences(current,matched),'full_coverage_all_folds':all(r['comparison']['full_coverage'] for r in current)}
    output={'classifier_fits':0,'scenarios':scenario_accounting,'rows':rows,'summary':summary,
        'original_canonical_missing':{n:int(ctx.frame[n].isna().sum()) for n in ctx.frame.columns},'wall_seconds':time.perf_counter()-started,
        'limits':'Artificial single corruptions on original held-out sessions; no production-corruption distribution or hidden-stream claim'}
    write_json(ctx.report/'robustness.json',output);return output


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['train','frozen-private-dir','stage-a-evidence','evidence-dir']:parser.add_argument('--'+name,required=True)
    parser.add_argument('--report-dir',default='reports/phase3/continuation')
    return parser.parse_args()


def main():
    with threadpool_limits(limits=1):
        ctx=Context(arguments());require(not (ctx.report/'robustness.json').exists(),'Refusing to overwrite stress evidence')
        result,directory=continuation_results(ctx);selected,evidence=choose_treatments(result)
        write_json(ctx.report/'diagnostic_selection.json',{'created_utc_before_diagnostics':datetime.now(timezone.utc).isoformat(),
            'additional':selected,'selection_evidence':evidence,'config':ctx.snapshot('D/subgroups'),
            'bc_results_sha256':sha256(ctx.report/'bc_results.json')})
        subgroups(ctx,result);stress(ctx,result,directory,selected);ctx.final_invariants()
        print('Subgroups and same-fitted stress completed; zero classifier fits',flush=True)


if __name__=='__main__':main()
