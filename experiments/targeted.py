"""A14 bounded candidate fits and completion diagnostics, never final refit/promotion."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from importlib.metadata import version
import csv
import json
from pathlib import Path
import time
import warnings
from shutil import copyfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.common import sha256,write_json,clean_json,private_directory
from analysis.freeze import fingerprint
from experiments.continuation import Context
from experiments.diagnostics import continuation_results
from experiments.config import estimator_for
from experiments.stage_a import require,convergence,save_private_predictions,hardware
from experiments.protocols import supported_metrics,aggregates,paired_differences,retained_eligibility,corrupt_record,paired_coverage
from experiments.targeted_protocols import account_weights,objective_mass,account_diagnostics
from fraud_pipeline.candidate_ua import MajorPreprocessor,CandidateInference
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.schema import canonical_frame,feature_names_for,STREAM_COLUMNS
from fraud_pipeline.features import extract_record
from fraud_pipeline.inference import positive_class_scores,validate_scores


def run(args):
    output=private_directory(args.output_private);report=Path(args.output_report);report.mkdir(parents=True,exist_ok=True)
    require(not (output/'effective_config.json').exists(),'New candidate run destination required; no implicit retry')
    # Context independently verifies original source/row mapping/frozen protocol,
    # effective estimator parameters and retained A9/A10 implementation bindings.
    ctx=Context(args);accepted,retained=continuation_results(ctx)
    root=ctx.root;protocol_path=root/'configs/experiments.targeted.a14.v1.json'
    protocol=json.loads(protocol_path.read_text());require(protocol['approval']=='A14','Wrong authorization')
    require(protocol['new_classifier_fits']==12 and len(protocol['new_candidates'])==4,'Bounded registry changed')
    snapshot={'approval':'A14','created_utc_before_fits':datetime.now(timezone.utc).isoformat(),
        'protocol':protocol,'protocol_sha256':sha256(protocol_path),'ua_contract_sha256':sha256(root/'configs/candidate_ua.a14.v1.json'),
        'effective_estimator':ctx.prepared_a['effective_estimators']['M02'],
        'source_sha256':ctx.prepared_a['source_sha256'],'frozen_sha256':ctx.proof['private_document_sha256'],
        'partition_set_sha256':ctx.proof['partition_set_sha256'],'baseline_schema_sha256':ctx.prepared_a['schema_sha256'],
        'baseline_preprocessing_sha256':ctx.prepared_a['preprocessing_config_sha256'],
        'implementation_sha256':{str(p.relative_to(root)):sha256(p) for p in sorted(list((root/'src/fraud_pipeline').glob('*.py'))+list((root/'experiments').glob('*.py')))},
        'runtime':{n:version(n) for n in ['scikit-learn','numpy','scipy','pandas','joblib']},'hardware':hardware()}
    write_json(output/'effective_config.json',snapshot);write_json(report/'effective_config.json',snapshot)
    bundles={};scores={};rows=[];private_accounts=[];retained_predictions={}
    frame_hash=joblib.hash(ctx.frame);started=time.perf_counter()
    for fold in [1,2,3]:
        full=ctx.accepted_bundle('M02',fold)
        bundles[('F01-I00',fold)]=CandidateInference(full.preprocessor,full.estimator,'F01')
        scores[('F01-I00',fold)]=ctx.scores[('M02','I00',fold)]
        row=ctx.refs[('M02','I00',fold)]
        retained_predictions[('F01-I00',fold)]=ctx.stage_a/row['experiment_id']/'heldout_predictions.csv'
        rows.append({'candidate':'F01-I00','fold':fold,'status':'REUSED','metrics':row['metrics'],'encoded_dimension':len(full.preprocessor.get_feature_names_out()),'new_classifier_fit':False})
        row=next(r for r in accepted['rows'] if r['model_id']=='M02' and r['variant']=='F05' and r['fold']==fold)
        folder=retained/row['experiment_id'];bundle=joblib.load(folder/'fold_inference.joblib')
        retained_predictions[('F05-I00',fold)]=folder/'heldout_predictions.csv'
        require(fingerprint(bundle.preprocessor.manifest())==row['preprocessing_manifest_sha256'],'F05 preprocessing identity changed')
        require(clean_json(bundle.estimator.get_params())==snapshot['effective_estimator']['parameters'],'F05 estimator differs')
        with (folder/'heldout_predictions.csv').open(newline='') as handle:prediction=list(csv.DictReader(handle))
        idx=ctx.fold(fold)['validation']
        require([int(p['source_index_zero_based']) for p in prediction]==idx,'F05 validation indices differ')
        require(all(p['session_id']==ctx.outcomes[i].session_id and p['account_id']==ctx.accounts[i] and int(p['label'])==ctx.y[i] for p,i in zip(prediction,idx,strict=True)),'F05 row identity/labels differ')
        scores[('F05-I00',fold)]=validate_scores(np.array([float(p['positive_score']) for p in prediction]),len(idx))
        bundles[('F05-I00',fold)]=CandidateInference(bundle.preprocessor,bundle.estimator,'F05')
        require(retained_eligibility(ctx.outcomes,'F05').all(),'F05 loses frozen coverage; stop for policy review')
        rows.append({'candidate':'F05-I00','fold':fold,'status':'REUSED','metrics':row['metrics'],'encoded_dimension':row['encoded_dimension'],'new_classifier_fit':False})

    for declaration in protocol['new_candidates']:
        for fold in [1,2,3]:
            candidate=declaration['id'];kind=declaration['representation'];directory=output/f'{candidate}-f{fold}';directory.mkdir()
            row={'candidate':candidate,'fold':fold,'status':'NOT_RUN','new_classifier_fit':True};rows.append(row)
            write_json(output/'progress.json',rows)
            f=ctx.fold(fold);ti,vi=f['train'],f['validation'];train,valid=ctx.frame.iloc[ti],ctx.frame.iloc[vi]
            require(train.index.tolist()==ti and valid.index.tolist()==vi,'Original partition mapping changed')
            pre=ModelPreprocessor('M02') if kind=='F01' else MajorPreprocessor(kind)
            estimator=estimator_for(ctx.config,'M02');weights=account_weights(ctx.accounts[ti],declaration['weighting'])
            require(np.isfinite(weights).all() and (weights>0).all() and np.isclose(weights.mean(),1),'Weight invariant failed')
            fit_start=time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always');clock=time.perf_counter();pre.fit(train);pre_seconds=time.perf_counter()-clock
                    state=joblib.hash(pre);x=pre.transform(train);v=pre.transform(valid)
                    clock=time.perf_counter()
                    estimator.fit(x,ctx.y[ti],**({} if declaration['weighting']=='none' else {'sample_weight':weights}))
                    fit_seconds=time.perf_counter()-clock
                    bundle=CandidateInference(pre,estimator,kind);predicted=bundle.predict_canonical(valid)
                require(joblib.hash(pre)==state,'Candidate transform mutated training preprocessing')
                require(clean_json(estimator.get_params())==snapshot['effective_estimator']['parameters'],'Estimator config drift')
                row.update(status='PASS',metrics=supported_metrics(ctx.y[vi],predicted),encoded_dimension=x.shape[1],
                    preprocessor_fit_seconds=pre_seconds,classifier_fit_seconds=fit_seconds,wall_seconds=time.perf_counter()-fit_start,
                    warnings=[{'category':w.category.__name__,'message':str(w.message)} for w in captured],convergence=convergence(estimator,captured),
                    training_indices_sha256=fingerprint(ti),validation_indices_sha256=fingerprint(vi),
                    training_objective_before=objective_mass(ctx.y[ti],ctx.accounts[ti],np.ones(len(ti)),ctx.heavy),
                    training_objective_after=objective_mass(ctx.y[ti],ctx.accounts[ti],weights,ctx.heavy),
                    train_only_preprocessing_weights=True,validation_order_and_natural_prevalence_preserved=True)
                joblib.dump(bundle,directory/'candidate.joblib',compress=3);np.save(directory/'sample_weights.npy',weights)
                save_private_predictions(directory/'heldout_predictions.csv',ctx.outcomes,vi,predicted)
                write_json(directory/'preprocessing.json',pre.manifest());write_json(directory/'result.json',row)
                bundles[(candidate,fold)]=bundle;scores[(candidate,fold)]=predicted
            except Exception as error:
                row.update(status='FAIL',error_type=type(error).__name__);write_json(output/'progress.json',rows)
                raise
            write_json(output/'progress.json',rows)
            print(json.dumps({'candidate':candidate,'fold':fold,'status':row['status'],'AP':row['metrics']['average_precision'],'fit_seconds':fit_seconds}),flush=True)

    candidates=['F01-I00','F05-I00']+[c['id'] for c in protocol['new_candidates']]
    subgroup_rows=[];account_rows=[];serving_registry=[]
    for candidate in candidates:
        for fold in [1,2,3]:
            idx=ctx.fold(fold)['validation'];labels=ctx.y[idx];accounts=ctx.accounts[idx];predicted=scores[(candidate,fold)]
            heavy=np.isin(accounts,list(ctx.heavy))
            for name,mask in [('all',np.ones(len(idx),dtype=bool)),('dominant_six',heavy),('outside_dominant_six',~heavy)]:
                y=labels[mask];a=accounts[mask]
                subgroup_rows.append({'candidate':candidate,'fold':fold,'group':name,'status':'PASS',
                    'composition':{'rows':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum()),'prevalence':float(y.mean()),
                        'accounts':len(set(a)),'positive_containing_accounts':len(set(a[y==1]))},'metrics':supported_metrics(y,predicted[mask])})
                aggregate,private=account_diagnostics(y,predicted[mask],a)
                account_rows.append({'candidate':candidate,'fold':fold,'group':name,**aggregate})
                private_accounts.extend({'candidate':candidate,'fold':fold,'group':name,**r} for r in private)
            bundle=bundles[(candidate,fold)];directory=output/f'{candidate}-f{fold}';directory.mkdir(exist_ok=True)
            if (candidate,fold) in retained_predictions:
                copyfile(retained_predictions[(candidate,fold)],directory/'heldout_predictions.csv')
            joblib.dump(bundle,directory/'candidate.joblib',compress=3)
            selection=idx[:8]
            fixture=[{n:ctx.raw[i][n] for n in STREAM_COLUMNS} for i in selection]
            fixture.extend(corrupt_record(fixture[0],s) for s in protocol['corruption_scenarios'])
            write_json(directory/'serving_inputs.json',fixture)
            serving_registry.append({'candidate':candidate,'fold':fold,'bundle':str(directory/'candidate.joblib'),
                'bundle_sha256':sha256(directory/'candidate.joblib'),'fixture':str(directory/'serving_inputs.json')})
    write_json(output/'private_account_metrics.json',private_accounts)
    write_json(output/'serving_registry.json',serving_registry)
    stress_rows=[];scenario_accounting={}
    for scenario in protocol['corruption_scenarios']:
        features=[extract_record(corrupt_record({n:r[n] for n in STREAM_COLUMNS},scenario)) for r in ctx.raw]
        damaged=canonical_frame(features,index=ctx.frame.index)
        for candidate in candidates:
            for fold in [1,2,3]:
                idx=ctx.fold(fold)['validation'];bundle=bundles[(candidate,fold)];state=joblib.hash(bundle)
                allowed=set(STREAM_COLUMNS)-{'client_ua'} if bundle.representation=='F05' else set(STREAM_COLUMNS)
                eligible=np.array([ctx.outcomes[i].eligible and bool(set(features[i].substantive_sources)&allowed) for i in idx])
                changed=np.full(len(idx),np.nan);changed[eligible]=bundle.predict_canonical(damaged.iloc[idx].loc[eligible])
                require(joblib.hash(bundle)==state,'Corruption inference mutated fitted state')
                comparison=paired_coverage(ctx.y[idx],scores[(candidate,fold)],changed,eligible)
                stress_rows.append({'candidate':candidate,'fold':fold,'scenario':scenario,'status':'PASS','metrics':comparison['corrupted'],'comparison':comparison})
                np.savez_compressed(output/f'{candidate}-f{fold}'/f'{scenario}.npz',indices=idx,eligible=eligible,scores=changed)
        scenario_accounting[scenario]={'records':len(features),'source_substantive_coverage':sum(bool(f.substantive_sources) for f in features),
            'issue_counts':dict(Counter(c for f in features for c in f.issue_codes))}
        print('Completed same-fitted raw scenario:',scenario,flush=True)
    summary={}
    baseline=[r for r in rows if r['candidate']=='F01-I00']
    for candidate in candidates:
        current=[r for r in rows if r['candidate']==candidate]
        summary[candidate]={'overall':aggregates(current),'paired_vs_F01':paired_differences(current,baseline),
            'subgroups':{g:aggregates([r for r in subgroup_rows if r['candidate']==candidate and r['group']==g]) for g in ['all','dominant_six','outside_dominant_six']},
            'corruption':{s:aggregates([r for r in stress_rows if r['candidate']==candidate and r['scenario']==s]) for s in protocol['corruption_scenarios']}}
    require(joblib.hash(ctx.frame)==frame_hash,'Original canonical frame mutated')
    require(sha256(protocol_path)==snapshot['protocol_sha256'],'Protocol changed during experiment')
    for name,digest in snapshot['implementation_sha256'].items():require(sha256(root/name)==digest,'Implementation changed during experiment')
    ctx.final_invariants()
    result={'approval':'A14','status':'PASS','new_classifier_fits':12,'retained_classifier_fits_reused':6,
        'rows':rows,'subgroups':subgroup_rows,'account_distributions':account_rows,'stress':stress_rows,
        'scenario_accounting':scenario_accounting,'summary':summary,'wall_seconds':time.perf_counter()-started,
        'Phase5':'IN PROGRESS; final candidate decision gate, not final refit/promotion/comprehensive verification',
        'limitations':protocol['limitations']}
    write_json(output/'results.json',result);write_json(report/'results.json',result)
    print('A14 targeted experiments complete, fits12, seconds',result['wall_seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen-private-dir','stage-a-evidence','evidence-dir','output-private','output-report']:parser.add_argument('--'+n,required=True)
    parser.add_argument('--report-dir',default='reports/phase3/continuation');args=parser.parse_args()
    with threadpool_limits(limits=1):run(args)
