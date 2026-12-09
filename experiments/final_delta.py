"""Exactly three A15A weighted U01 fits, retained comparisons and bounded diagnostics."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.common import sha256,write_json,private_directory,clean_json
from analysis.freeze import run as verify_frozen,fingerprint
from experiments.config import load_config,estimator_for
from experiments.metrics import evaluate
from experiments.protocols import supported_metrics,aggregates,paired_differences,corrupt_record,paired_coverage
from experiments.targeted_protocols import objective_mass,distribution,account_diagnostics
from experiments.delta_protocols import tempered_positive_weights,fixed_threshold_diagnostics
from experiments.stage_a import require,convergence,save_private_predictions,hardware
from fraud_pipeline.artifacts import load_artifact
from fraud_pipeline.candidate_ua import CandidateInference
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame,STREAM_COLUMNS
from fraud_pipeline.validation import extract_dataset,read_csv


def diagnostics(candidate,fold,labels,scores,accounts,heavy):
    overall=supported_metrics(labels,scores);dominant=np.isin(accounts,list(heavy));rows=[];private_rows=[]
    for name,mask in [('all',np.ones(len(labels),dtype=bool)),('dominant_six',dominant),('outside_dominant_six',~dominant)]:
        y=labels[mask];a=accounts[mask]
        account_aggregate,details=account_diagnostics(y,scores[mask],a)
        account_aggregate['positive_account_recall_at_group_diagnostic']=account_aggregate.pop('positive_account_recall_at_global_fold_diagnostic')
        overall_account_recalls=[]
        for detail in details:
            detail['recall_at_group_diagnostic_threshold']=detail.pop('recall_at_global_fold_diagnostic_threshold')
            fixed=fixed_threshold_diagnostics(labels,scores,mask&(accounts==detail['account_id']),overall['recall_at_fpr_le_0.01'])
            detail['recall_at_overall_fold_diagnostic_threshold']=fixed.get('recall')
            if detail['positive'] and fixed.get('recall') is not None:overall_account_recalls.append(fixed['recall'])
        account_aggregate['positive_account_recall_at_overall_fold_diagnostic']=distribution(overall_account_recalls)
        account_aggregate['interpretation']='Support-aware account distributions; GROUP-specific and OVERALL-fold threshold recalls explicitly separate; no deployment threshold'
        rows.append({'candidate':candidate,'fold':fold,'group':name,'status':'PASS',
            'composition':{'rows':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum()),'prevalence':float(y.mean()),
                'accounts':len(set(a)),'positive_containing_accounts':len(set(a[y==1]))},
            'metrics':supported_metrics(y,scores[mask]),'at_overall_fold_threshold':fixed_threshold_diagnostics(labels,scores,mask,overall['recall_at_fpr_le_0.01']),
            'account_distribution':account_aggregate})
        private_rows.extend({'candidate':candidate,'fold':fold,'group':name,**r} for r in details)
    return rows,private_rows


def run(args):
    root=Path(__file__).resolve().parents[1];output=private_directory(args.output);report=Path(args.report);report.mkdir(parents=True,exist_ok=True)
    require(not (output/'effective_config.json').exists(),'Fresh delta destination required, no implicit fit retry')
    protocol_path=root/'configs/experiments.delta.a15a.v1.json';protocol=json.loads(protocol_path.read_text())
    require(protocol['approval']=='A15A' and protocol['new_classifier_fits']==3,'Only approved three-fit protocol is executable')
    load_artifact(root/'artifacts') # Verify unchanged trusted baseline runtime/source/component bindings; no fitting.
    proof=verify_frozen(args.train,args.frozen_dir,root/'configs/evaluation.v1.json',root/'reports/phase1/evaluation_freeze.json',root/'reports/phase1/splits.json',verify_only=True)
    frozen_path=Path(args.frozen_dir)/'frozen/s03.v1.json';frozen=json.loads(frozen_path.read_text())
    accepted=json.loads((root/'reports/phase5/a14/effective_config.json').read_text());accepted_results=json.loads((root/'reports/phase5/a14/results.json').read_text())
    require(sha256(args.train)==accepted['source_sha256'] and sha256(frozen_path)==accepted['frozen_sha256'],'Accepted source/frozen binding differs')
    current_sha=json.loads((root/'reports/phase5/a14/candidate_performance.json').read_text())['current_module_sha256']
    require(sha256(root/'src/fraud_pipeline/candidate_ua.py')==current_sha,'Accepted optimized U01 implementation changed')
    for name in ['schema','features','validation','preprocessing','inference']:
        path=f'src/fraud_pipeline/{name}.py';require(sha256(root/path)==accepted['implementation_sha256'][path],'Protected source binding differs')
    frame,outcomes=extract_dataset(args.train,training=True)
    require(all(o.eligible for o in outcomes),'Frozen evaluation coverage changed')
    require([[o.session_id,o.account_id] for o in outcomes]==frozen['row_identity_private'],'Original identity/order changed')
    y=np.array([o.label for o in outcomes]);accounts=np.array([o.account_id for o in outcomes])
    with (Path(args.frozen_dir)/'accounts.csv').open(newline='') as h:account_table=list(csv.DictReader(h))
    account_table.sort(key=lambda r:int(r['positives']),reverse=True);heavy={r['account_id'] for r in account_table[:6]}
    config=load_config(root/'configs/experiments.stage_a.v1.json');effective=estimator_for(config,'M02').get_params()
    require(clean_json(effective)==accepted['effective_estimator']['parameters'],'A10 effective estimator drift')
    registry=json.loads(Path(args.a14_registry).read_text());bundles={};scores={};rows=[];private_accounts=[]
    prepared={'approval':'A15A','created_utc_before_fits':datetime.now(timezone.utc).isoformat(),'protocol':protocol,
        'protocol_sha256':sha256(protocol_path),'source_sha256':sha256(args.train),'frozen_sha256':sha256(frozen_path),
        'partition_set_sha256':proof['partition_set_sha256'],'effective_estimator':effective,'hardware':hardware(),
        'code_sha256':{str(p.relative_to(root)):sha256(p) for p in sorted(list((root/'src/fraud_pipeline').glob('*.py'))+list((root/'experiments').glob('*.py')))},
        'retained_A14_registry_sha256':sha256(args.a14_registry),'fixed_group_table_sha256':sha256(Path(args.frozen_dir)/'accounts.csv')}
    write_json(output/'effective_config.json',prepared);write_json(report/'effective_config.json',prepared)
    for candidate in ['F01-I00','U01-I00']:
        for fold in frozen['folds']:
            number=fold['fold'];entry=next(e for e in registry if e['candidate']==candidate and e['fold']==number)
            require(sha256(entry['bundle'])==entry['bundle_sha256'],'Retained bundle checksum mismatch')
            bundle=joblib.load(entry['bundle']);path=Path(entry['bundle']).parent/'heldout_predictions.csv'
            with path.open(newline='') as h:prediction=list(csv.DictReader(h))
            vi=fold['validation'];require([int(r['source_index_zero_based']) for r in prediction]==vi,'Retained row indices differ')
            require(all(r['session_id']==outcomes[i].session_id and r['account_id']==accounts[i] and int(r['label'])==y[i] for r,i in zip(prediction,vi,strict=True)),'Retained identity/labels differ')
            score=np.array([float(r['positive_score']) for r in prediction]);state=joblib.hash(bundle)
            np.testing.assert_allclose(bundle.predict_canonical(frame.iloc[vi]),score,rtol=1e-12,atol=1e-12)
            require(joblib.hash(bundle)==state,'Retained inference mutated fitted state')
            metrics=supported_metrics(y[vi],score);reference=next(r for r in accepted_results['rows'] if r['candidate']==candidate and r['fold']==number)
            require({k:metrics[k] for k in reference['metrics']}==reference['metrics'],'Retained metric identity differs')
            bundles[(candidate,number)]=bundle;scores[(candidate,number)]=score
            rows.append({'candidate':candidate,'fold':number,'status':'REUSED','metrics':metrics,'new_fit':False})
    fits=[{'candidate':'U01-W15T','fold':f,'status':'NOT_RUN','fit_attempts':0} for f in [1,2,3]]
    started=time.perf_counter();write_json(output/'fit_journal.json',fits)
    for row in fits:
        number=row['fold'];fold=next(f for f in frozen['folds'] if f['fold']==number);ti,vi=fold['train'],fold['validation']
        require(not set(accounts[ti])&set(accounts[vi]) and not set(ti)&set(vi),'Frozen isolation violated')
        pre=bundles[('U01-I00',number)].preprocessor;pre_state=joblib.hash(pre)
        # Reused learned state is bound to these exact original training rows.
        original_train=frame.iloc[ti];base=pre.base_
        numeric=original_train.loc[:,base.numeric_names_].to_numpy(dtype=float)
        medians=np.array([0 if np.isnan(v).all() else np.nanmedian(v) for v in numeric.T])
        np.testing.assert_array_equal(base.statistics_,medians)
        np.testing.assert_equal(pre.statistics_,float(np.nanmedian(original_train.ua_major)))
        x=pre.transform(original_train);v=pre.transform(frame.iloc[vi]);weights=tempered_positive_weights(y[ti],accounts[ti])
        estimator=estimator_for(config,'M02');folder=output/f'U01-W15T-f{number}';folder.mkdir()
        row.update(status='FITTING',fit_attempts=1);write_json(output/'fit_journal.json',fits)
        clock=time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always');estimator.fit(x,y[ti],sample_weight=weights)
            fit_seconds=time.perf_counter()-clock
            bundle=CandidateInference(pre,estimator,'major_numeric');joblib.dump(bundle,folder/'candidate.joblib',compress=3)
            np.save(folder/'sample_weights.npy',weights)
            score=bundle.predict_canonical(frame.iloc[vi]);save_private_predictions(folder/'heldout_predictions.csv',outcomes,vi,score)
            require(joblib.hash(pre)==pre_state,'Training transform/scoring mutated reused preprocessing')
            p=y[ti]==1;dominant=np.isin(accounts[ti],list(heavy))
            row.update(status='PASS',metrics=supported_metrics(y[vi],score),new_fit=True,encoded_dimension=x.shape[1],
                fit_seconds=fit_seconds,warnings=[{'category':w.category.__name__,'message':str(w.message)} for w in captured],convergence=convergence(estimator,captured),
                training_indices_sha256=fingerprint(ti),validation_indices_sha256=fingerprint(vi),
                objective_before=objective_mass(y[ti],accounts[ti],np.ones(len(ti)),heavy),objective_after=objective_mass(y[ti],accounts[ti],weights,heavy),
                weight_distribution=distribution(weights),positive_weight_distribution=distribution(weights[p]),
                positive_effective_sample_size=float(weights[p].sum()**2/(weights[p]@weights[p])),
                objective_masses={'positive_training_accounts':len(set(accounts[ti][p])),'dominant_positive_training_accounts':len(set(accounts[ti][p&dominant])),
                    'positive_unweighted':int(p.sum()),'positive_weighted':float(weights[p].sum()),'negative_unweighted':int((~p).sum()),'negative_weighted':float(weights[~p].sum()),
                    'dominant_positive_before':int((p&dominant).sum()),'dominant_positive_after':float(weights[p&dominant].sum()),'other_positive_before':int((p&~dominant).sum()),'other_positive_after':float(weights[p&~dominant].sum())})
            bundles[('U01-W15T',number)]=bundle;scores[('U01-W15T',number)]=score;rows.append(row)
            write_json(folder/'result.json',row)
        except Exception as error:
            row.update(status='FAIL',error_type=type(error).__name__);write_json(output/'fit_journal.json',fits);raise
        write_json(output/'fit_journal.json',fits);print(json.dumps({'fold':number,'status':row['status'],'AP':row['metrics']['average_precision'],'fit_seconds':fit_seconds}),flush=True)
    subgroup_rows=[];serving=[]
    for candidate in ['F01-I00','U01-I00','U01-W15T']:
        for fold in frozen['folds']:
            number=fold['fold'];idx=fold['validation'];bundle=bundles[(candidate,number)]
            diagnostic,details=diagnostics(candidate,number,y[idx],scores[(candidate,number)],accounts[idx],heavy)
            subgroup_rows.extend(diagnostic);private_accounts.extend(details)
            if candidate=='U01-W15T':
                entry=next(e for e in registry if e['candidate']=='U01-I00' and e['fold']==number)
                serving.append({'candidate':candidate,'fold':number,'bundle':str(output/f'{candidate}-f{number}'/'candidate.joblib'),
                    'bundle_sha256':sha256(output/f'{candidate}-f{number}'/'candidate.joblib'),'fixture':entry['fixture']})
    write_json(output/'private_account_metrics.json',private_accounts);write_json(output/'serving_registry.json',serving)
    raw=[r.fields for r in read_csv(args.train,training=True)];stress=[]
    for scenario in protocol['corruption_scenarios']:
        features=[extract_record(corrupt_record({n:r[n] for n in STREAM_COLUMNS},scenario)) for r in raw]
        damaged=canonical_frame(features)
        for candidate in ['F01-I00','U01-I00','U01-W15T']:
            for fold in frozen['folds']:
                number=fold['fold'];idx=fold['validation'];mask=np.array([bool(features[i].substantive_sources) and outcomes[i].eligible for i in idx])
                if candidate=='U01-W15T':
                    bundle=bundles[(candidate,number)];state=joblib.hash(bundle);s=np.full(len(idx),np.nan);s[mask]=bundle.predict_canonical(damaged.iloc[idx].loc[mask])
                    require(joblib.hash(bundle)==state,'Stress inference mutated fitted state')
                    np.savez_compressed(output/f'{candidate}-f{number}'/f'{scenario}.npz',indices=idx,eligible=mask,scores=s)
                else:
                    entry=next(e for e in registry if e['candidate']==candidate and e['fold']==number)
                    saved=np.load(Path(entry['bundle']).parent/f'{scenario}.npz');np.testing.assert_array_equal(saved['indices'],idx);np.testing.assert_array_equal(saved['eligible'],mask);s=saved['scores']
                comparison=paired_coverage(y[idx],scores[(candidate,number)],s,mask)
                groups,details=diagnostics(candidate,number,y[idx][mask],s[mask],accounts[idx][mask],heavy)
                stress.append({'candidate':candidate,'fold':number,'scenario':scenario,'status':'PASS','metrics':comparison['corrupted'],'comparison':comparison,'groups':groups})
        print('Same-fitted delta scenario:',scenario,flush=True)
    summary={}
    for candidate in ['F01-I00','U01-I00','U01-W15T']:
        current=[r for r in rows if r['candidate']==candidate]
        summary[candidate]={'overall':aggregates(current),'paired_vs_U01':paired_differences(current,[r for r in rows if r['candidate']=='U01-I00']),
            'subgroups':{g:aggregates([r for r in subgroup_rows if r['candidate']==candidate and r['group']==g]) for g in ['all','dominant_six','outside_dominant_six']},
            'corruption':{s:aggregates([r for r in stress if r['candidate']==candidate and r['scenario']==s]) for s in protocol['corruption_scenarios']}}
    for path,digest in prepared['code_sha256'].items():require(sha256(root/path)==digest,'Code changed during three-fit run')
    require(sha256(protocol_path)==prepared['protocol_sha256'],'Protocol changed during fits')
    result={'approval':'A15A','status':'PASS','new_classifier_fits':3,'preprocessor_fits':0,'rows':rows,'subgroups':subgroup_rows,'stress':stress,'summary':summary,
        'wall_seconds':time.perf_counter()-started,'final_refit_or_promotion':False,'Phase5':'IN PROGRESS / final decision gate'}
    write_json(output/'results.json',result);write_json(report/'results.json',result)
    print('Exactly three weighted fits complete; final refit/promotion not executed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen-dir','a14-registry','output','report']:p.add_argument('--'+n,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):run(a)
