"""A11: verified Stage A reuse, bounded B/C fits, then subgroup and raw-input stress."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback
import warnings

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from analysis.common import clean_json, private_directory, sha256, write_json
from analysis.freeze import fingerprint, run as verify_frozen
from experiments.config import load_config, effective_parameters, estimator_for
from experiments.stage_a import require, timed, convergence, hardware, save_private_predictions
from experiments.protocols import (METRICS, account_support, training_treatment, retained_eligibility,
    validate_provenance, aggregates, paired_differences, metric_value, supported_metrics, corrupt_record, paired_coverage)
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame, feature_names_for
from fraud_pipeline.validation import extract_dataset, read_csv
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.inference import FittedInference, positive_class_scores, validate_scores


class Context:
    def __init__(self, args):
        self.root=Path(__file__).resolve().parents[1]
        self.protocol=json.loads((self.root/'configs/experiments.continuation.v1.json').read_text())
        require(self.protocol['approval']=='A11', 'A11 protocol is required')
        self.config=load_config(self.root/'configs/experiments.stage_a.v1.json')
        self.accepted=json.loads((self.root/'reports/phase3/stage_a/results.json').read_text())
        self.prepared_a=json.loads((self.root/'reports/phase3/stage_a/effective_parameters.json').read_text())
        require(sha256(self.root/'configs/experiments.stage_a.v1.json')==self.accepted['experiment_config_sha256'], 'Stage A config changed')
        require(clean_json(effective_parameters(self.config))==self.prepared_a['effective_estimators'],'Effective estimator defaults changed')
        for name, expected in self.prepared_a['implementation_sha256'].items():
            require(sha256(self.root/name)==expected,'Accepted Stage A implementation changed')
        require(sha256(self.root/'configs/feature_schema.v1.json')==self.prepared_a['schema_sha256'],'Schema changed')
        require(sha256(self.root/'configs/preprocessing.v1.json')==self.prepared_a['preprocessing_config_sha256'],'Preprocessing changed')
        self.proof=verify_frozen(args.train,args.frozen_private_dir,self.root/'configs/evaluation.v1.json',
            self.root/'reports/phase1/evaluation_freeze.json',self.root/'reports/phase1/splits.json',verify_only=True)
        self.frozen=json.loads((Path(args.frozen_private_dir)/'frozen/s03.v1.json').read_text())
        require(self.proof['private_document_sha256']==self.accepted['frozen_document_sha256'],'Frozen identity changed')
        self.frame,self.outcomes=extract_dataset(args.train,training=True)
        require(all(o.eligible for o in self.outcomes),'Original evaluation coverage incomplete')
        require([[o.session_id,o.account_id] for o in self.outcomes]==self.frozen['row_identity_private'],'Original row mapping changed')
        self.raw=[r.fields for r in read_csv(args.train,training=True)]
        self.y=np.asarray([o.label for o in self.outcomes],dtype=np.int64)
        self.accounts=np.asarray([o.account_id for o in self.outcomes])
        with (Path(args.frozen_private_dir)/'accounts.csv').open(newline='',encoding='utf-8') as handle:
            accounts=list(csv.DictReader(handle))
        accounts.sort(key=lambda r:int(r['positives']),reverse=True)
        self.heavy={r['account_id'] for r in accounts[:6]}
        audit=json.loads((self.root/'reports/phase1/audit.json').read_text())
        require(sum(int(r['positives']) for r in accounts[:6])==int(self.y.sum())-audit['accounts']['outside_top6_positives'], 'Fixed Phase 1 group definition differs')
        self.heavy_source_sha=sha256(Path(args.frozen_private_dir)/'accounts.csv')
        self.stage_a=None
        for directory in Path(args.stage_a_evidence).glob('stage-a-*'):
            path=directory/'effective_parameters.json'
            if path.exists() and json.loads(path.read_text())==self.prepared_a:
                require(self.stage_a is None,'Ambiguous accepted run; provide an unambiguous evidence root')
                self.stage_a=directory
        require(self.stage_a is not None,'Accepted private Stage A run not found')
        self.refs={};self.scores={};self.bundles={}
        for row in self.accepted['rows']:
            model,fold=row['model_id'],row['fold'];folder=self.stage_a/row['experiment_id']
            identity=json.loads((folder/'reuse_identity.json').read_text())
            require(identity['effective_estimator']==self.prepared_a['effective_estimators'][model], 'Reuse estimator settings differ')
            require(identity['frozen_document_sha256']==self.proof['private_document_sha256'],'Reuse frozen identity differs')
            require(identity['implementation_sha256']==self.prepared_a['implementation_sha256'],'Reuse implementation differs')
            require(sha256(folder/'fold_inference.joblib')==identity['fold_inference_sha256'],'Accepted bundle checksum mismatch')
            require(sha256(folder/'heldout_predictions.csv')==identity['heldout_predictions_sha256'],'Accepted prediction checksum mismatch')
            with (folder/'heldout_predictions.csv').open(newline='',encoding='utf-8') as handle: predictions=list(csv.DictReader(handle))
            indices=self.fold(fold)['validation']
            require([int(p['source_index_zero_based']) for p in predictions]==indices,'Reuse validation order differs')
            require(all(p['session_id']==self.outcomes[i].session_id and p['account_id']==self.outcomes[i].account_id and int(p['label'])==int(self.y[i]) for p,i in zip(predictions,indices,strict=True)),'Reuse identity/labels differ')
            self.scores[(model,'I00',fold)]=validate_scores(np.asarray([float(p['positive_score']) for p in predictions]),len(indices))
            self.refs[(model,'I00',fold)]={**row,'status':'REUSED','strategy':'I00','variant':'F01','stage':'A','reuse_verified':True}
        self.report=Path(args.report_dir);self.report.mkdir(parents=True,exist_ok=True)
        self.private=private_directory(args.evidence_dir)
        self.frame_hash=joblib.hash(self.frame)

    def fold(self, number): return next(f for f in self.frozen['folds'] if f['fold']==number)

    def accepted_bundle(self,model,fold):
        key=(model,'I00',fold)
        if key not in self.bundles:
            row=self.refs[key];bundle=joblib.load(self.stage_a/row['experiment_id']/'fold_inference.joblib')
            require(clean_json(bundle.estimator.get_params())==self.prepared_a['effective_estimators'][model]['parameters'],'Loaded estimator differs')
            require(fingerprint(bundle.preprocessor.manifest())==row['preprocessing_manifest_sha256'],'Loaded preprocessing differs')
            self.bundles[key]=bundle
        return self.bundles[key]

    def snapshot(self,stage):
        paths=list((self.root/'experiments').glob('*.py'))+list((self.root/'src/fraud_pipeline').glob('*.py'))
        return {'approval':'A11','stage':stage,'created_utc_before_run':datetime.now(timezone.utc).isoformat(),
            'protocol':self.protocol,'protocol_sha256':sha256(self.root/'configs/experiments.continuation.v1.json'),
            'effective_estimators':self.prepared_a['effective_estimators'],
            'source_sha256':self.prepared_a['source_sha256'],'frozen_document_sha256':self.proof['private_document_sha256'],
            'partition_set_sha256':self.proof['partition_set_sha256'],'schema_sha256':self.prepared_a['schema_sha256'],
            'preprocessing_config_sha256':self.prepared_a['preprocessing_config_sha256'],
            'fixed_phase1_account_table_sha256':self.heavy_source_sha,
            'code_sha256':{str(p.relative_to(self.root)):sha256(p) for p in sorted(paths)},
            'runtime':{n:version(n) for n in ('scikit-learn','numpy','scipy','pandas','imbalanced-learn','joblib')},'hardware':hardware()}

    def final_invariants(self):
        require(joblib.hash(self.frame)==self.frame_hash,'Canonical original frame mutated')
        require(self.proof['private_document_sha256']==self.accepted['frozen_document_sha256'],'Frozen binding changed')


def fit_new(ctx,row,run_dir):
    model,strategy,variant,number=(row[k] for k in ('model_id','strategy','variant','fold'))
    fold=ctx.fold(number);train_idx,valid_idx=fold['train'],fold['validation']
    coverage=retained_eligibility(ctx.outcomes,variant)
    row['retained_source_coverage']={'training_eligible':int(coverage[train_idx].sum()),'training_rows':len(train_idx),
        'validation_eligible':int(coverage[valid_idx].sum()),'validation_rows':len(valid_idx)}
    require(coverage[train_idx].all() and coverage[valid_idx].all(),'Ablation changes original coverage; stop for policy review')
    names=feature_names_for(variant);train=ctx.frame.iloc[train_idx].loc[:,names];valid=ctx.frame.iloc[valid_idx].loc[:,names]
    require(train.index.tolist()==train_idx and valid.index.tolist()==valid_idx,'Original partition order changed')
    pre,est=ModelPreprocessor(model,variant),estimator_for(ctx.config,model);trace={}
    directory=run_dir/row['experiment_id'];directory.mkdir()
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        timed(trace,'preprocessor_fit_original_training',lambda:pre.fit(train));state=joblib.hash(pre)
        x=timed(trace,'training_transform',lambda:pre.transform(train));v=timed(trace,'validation_transform',lambda:pre.transform(valid))
        treated,labels,sample_indices,weights,treatment=timed(trace,'training_treatment',lambda:training_treatment(x,ctx.y[train_idx],strategy))
        source_indices=np.asarray(train_idx)[sample_indices]
        treatment['before']=account_support(ctx.y[train_idx],ctx.accounts[train_idx],ctx.heavy,train_idx)
        treatment['after']=account_support(labels,ctx.accounts[source_indices],ctx.heavy,source_indices,weights)
        require(est.get_params().get('class_weight') is None,'Do not combine native class weights and sample weights')
        fit_call=lambda:est.fit(treated,labels,**({'sample_weight':weights} if weights is not None else {}))
        timed(trace,'estimator_fit',fit_call)
        scores=timed(trace,'validation_scoring',lambda:positive_class_scores(est,v));metrics=timed(trace,'metrics',lambda:supported_metrics(ctx.y[valid_idx],scores))
    require(joblib.hash(pre)==state,'Inference transform mutated learned preprocessing')
    require(clean_json(est.get_params())==ctx.prepared_a['effective_estimators'][model]['parameters'],'Fixed estimator config changed')
    validate_provenance(pre,variant)
    bundle=FittedInference(pre,est);manifest=pre.manifest()
    row.update(status='PASS',metrics=metrics,treatment=treatment,encoded_dimension=v.shape[1],
        warnings=[{'category':w.category.__name__,'message':str(w.message)} for w in captured],convergence=convergence(est,captured),
        original_validation_order_preserved=True,preprocessing_fit_before_resampling=True,preprocessing_state_unchanged=True,
        complete_retained_provenance=True,preprocessing_manifest_sha256=fingerprint(manifest),
        training_source_indices_sha256=fingerprint(source_indices.tolist()),effective_estimator_sha256=fingerprint(ctx.prepared_a['effective_estimators'][model]))
    timed(trace,'private_serialization',lambda:joblib.dump(bundle,directory/'fold_inference.joblib',compress=3))
    save_private_predictions(directory/'heldout_predictions.csv',ctx.outcomes,valid_idx,scores)
    np.save(directory/'training_source_indices.npy',source_indices)
    if weights is not None:np.save(directory/'sample_weights.npy',weights)
    write_json(directory/'preprocessing.json',manifest)
    row['timings']=trace['timings'];row['total_wall_seconds']=time.perf_counter()-started
    write_json(directory/'reuse_identity.json',{'row':row,'frozen_document_sha256':ctx.proof['private_document_sha256'],
        'protocol_sha256':sha256(ctx.root/'configs/experiments.continuation.v1.json'),
        'fold_inference_sha256':sha256(directory/'fold_inference.joblib'),'heldout_predictions_sha256':sha256(directory/'heldout_predictions.csv')})
    write_json(directory/'result.json',row)
    return scores


def run_bc(ctx):
    require(not (ctx.report/'bc_results.json').exists(),'Refusing to overwrite accepted B/C results')
    directory=ctx.private/('continuation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'));directory.mkdir()
    write_json(ctx.report/'bc_effective_config.json',ctx.snapshot('B/C'));write_json(directory/'effective_config.json',ctx.snapshot('B/C'))
    registry=[]
    for model in ['M02','M04']:
        for strategy in ['I01','I02','I03']:
            for fold in [1,2,3]:registry.append({'stage':'B','model_id':model,'strategy':strategy,'variant':'F01','fold':fold,'status':'NOT_RUN','metrics':None,'experiment_id':f'B-{model}-{strategy}-F01-S03-f{fold}'})
    for model in ['M02','M04']:
        for variant in ['F00','F02','F03','F04','F05']:
            for fold in [1,2,3]:registry.append({'stage':'C','model_id':model,'strategy':'I00','variant':variant,'fold':fold,'status':'NOT_RUN','metrics':None,'experiment_id':f'C-{model}-I00-{variant}-S03-f{fold}'})
    started=time.perf_counter();fatal=None
    for row in registry:
        if row['stage']=='C' and row['model_id']=='M04' and time.perf_counter()-started>600:
            row['reason']='Optional HGB ablation stopped by predeclared engineering-budget guard';continue
        print('Starting',row['experiment_id'],flush=True)
        try:
            fit_new(ctx,row,directory)
        except Exception as error:
            row.update(status='FAIL',reason=f'{type(error).__name__}; details retained privately')
            (directory/'failure.txt').write_text(traceback.format_exc());fatal=error
        write_json(directory/'progress.json',registry)
        print(json.dumps({'experiment':row['experiment_id'],'status':row['status'],'AP':None if row['metrics'] is None else row['metrics']['average_precision'],'warnings':len(row.get('warnings',[]))}),flush=True)
        if fatal:break
    ctx.final_invariants()
    b=[r for r in registry if r['stage']=='B'];c=[r for r in registry if r['stage']=='C']
    reused=[ctx.refs[(m,'I00',f)] for m in ['M02','M04'] for f in [1,2,3]]
    summary={'B':{},'C':{}}
    for model in ['M02','M04']:
        reference=[r for r in reused if r['model_id']==model]
        for strategy in ['I00','I01','I02','I03']:
            rows=reference if strategy=='I00' else [r for r in b if r['model_id']==model and r['strategy']==strategy]
            summary['B'][f'{model}-{strategy}']={'aggregate':aggregates(rows),'paired_vs_I00':paired_differences(rows,reference)}
        for variant in ctx.protocol['stage_c_variants']:
            rows=reference if variant=='F01' else [r for r in c if r['model_id']==model and r['variant']==variant]
            summary['C'][f'{model}-{variant}']={'aggregate':aggregates(rows),'paired_vs_F01':paired_differences(rows,reference)}
    result={'approval':'A11','new_classifier_fits_intended':48,'status_counts':{s:sum(r['status']==s for r in registry) for s in ['PASS','FAIL','NOT_RUN']},
        'rows':registry,'stage_a_reused_rows':reused,'summary':summary,'wall_seconds':time.perf_counter()-started,
        'private_run_name':directory.name,'no_stage_a_retraining':True,'phase3_status':'IN PROGRESS; final approval/refit/artifact pending'}
    write_json(ctx.report/'bc_results.json',result);write_json(directory/'results.json',result)
    if fatal:raise RuntimeError('A11 fitting aborted; remaining fits NOT_RUN') from fatal
    print('B/C completed:',result['status_counts'],'seconds',result['wall_seconds'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['train','frozen-private-dir','stage-a-evidence','evidence-dir']:parser.add_argument('--'+name,required=True)
    parser.add_argument('--report-dir',default='reports/phase3/continuation')
    args=parser.parse_args()
    with threadpool_limits(limits=1):run_bc(Context(args))


if __name__=='__main__':main()
