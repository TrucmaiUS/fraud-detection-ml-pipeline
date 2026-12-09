"""Independent A15A actual-data checks and one matched candidate-only performance trial."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from threadpoolctl import threadpool_limits
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.candidate_fast import FastCandidateInference,_typed_single_frame
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.validation import extract_dataset,process_record,RawRecord,IdentityPolicy,read_csv
from fraud_pipeline.schema import canonical_frame,STREAM_COLUMNS
from fraud_pipeline.features import extract_record


def forbidden(*args,**kwargs):raise AssertionError('No fitting in independent candidate verification')


def independent_low(labels,scores):
    positive=int(labels.sum());negative=len(labels)-positive
    if not positive or negative<100:return None
    fpr,tpr,threshold=roc_curve(labels,scores,drop_intermediate=False)
    fp=np.rint(fpr*negative).astype(int);tp=np.rint(tpr*positive).astype(int)
    valid=np.flatnonzero(100*fp<=negative)
    best=max(valid,key=lambda i:(tp[i],-fp[i],threshold[i]))
    return {'tp':int(tp[best]),'fp':int(fp[best]),'recall':float(tp[best]/positive),'threshold':float(threshold[best])}


def verify(args):
    private=Path(args.delta_private);output=private/'verification';output.mkdir(exist_ok=False)
    result=json.loads(Path(args.results).read_text());prepared=json.loads((private/'weighted/effective_config.json').read_text())
    assert file_sha(args.train)==prepared['source_sha256'] and file_sha(Path(args.frozen_dir)/'frozen/s03.v1.json')==prepared['frozen_sha256']
    frozen=json.loads((Path(args.frozen_dir)/'frozen/s03.v1.json').read_text());frame,outcomes=extract_dataset(args.train,training=True)
    assert [[o.session_id,o.account_id] for o in outcomes]==frozen['row_identity_private']
    y=np.array([o.label for o in outcomes]);accounts=np.array([o.account_id for o in outcomes])
    with (Path(args.frozen_dir)/'accounts.csv').open(newline='') as h:account_table=list(csv.DictReader(h))
    account_table.sort(key=lambda r:int(r['positives']),reverse=True);heavy={r['account_id'] for r in account_table[:6]}
    a14=json.loads(Path(args.a14_registry).read_text());weighted=json.loads((private/'weighted/serving_registry.json').read_text())
    entries=[e for e in a14 if e['candidate'] in ('F01-I00','U01-I00')]+weighted
    checks=[];models={}
    for entry in entries:
        key=(entry['candidate'],entry['fold']);fold=next(f for f in frozen['folds'] if f['fold']==entry['fold']);ti,vi=fold['train'],fold['validation']
        assert not set(accounts[ti])&set(accounts[vi]) and not set(ti)&set(vi)
        assert file_sha(entry['bundle'])==entry['bundle_sha256']
        bundle=joblib.load(entry['bundle']);models[key]=bundle
        with (Path(entry['bundle']).parent/'heldout_predictions.csv').open(newline='') as h:rows=list(csv.DictReader(h))
        assert [int(r['source_index_zero_based']) for r in rows]==vi
        assert all(r['session_id']==outcomes[i].session_id and r['account_id']==accounts[i] and int(r['label'])==y[i] for r,i in zip(rows,vi,strict=True))
        score=np.array([float(r['positive_score']) for r in rows]);state=joblib.hash(bundle)
        np.testing.assert_allclose(bundle.predict_canonical(frame.iloc[vi]),score,atol=1e-12,rtol=1e-12)
        assert joblib.hash(bundle)==state
        expected=next(r for r in result['rows'] if (r['candidate'],r['fold'])==key)['metrics']
        np.testing.assert_allclose([average_precision_score(y[vi],score),roc_auc_score(y[vi],score)],
            [expected['average_precision'],expected['roc_auc']],rtol=1e-12,atol=1e-12)
        overall=independent_low(y[vi],score);assert overall['tp']==expected['recall_at_fpr_le_0.01']['true_positives'] and overall['fp']==expected['recall_at_fpr_le_0.01']['false_positives']
        for g in [r for r in result['subgroups'] if (r['candidate'],r['fold'])==key]:
            dominant=np.isin(accounts[vi],list(heavy));mask=np.ones(len(vi),dtype=bool) if g['group']=='all' else dominant if g['group']=='dominant_six' else ~dominant
            labels=y[vi][mask];s=score[mask];low=independent_low(labels,s)
            np.testing.assert_allclose([average_precision_score(labels,s),roc_auc_score(labels,s)],
                [g['metrics']['average_precision'],g['metrics']['roc_auc']],atol=1e-12,rtol=1e-12)
            if low is None:assert g['metrics']['recall_at_fpr_le_0.01']['status']=='NOT_REPORTED'
            else:assert low['tp']==g['metrics']['recall_at_fpr_le_0.01']['true_positives'] and low['fp']==g['metrics']['recall_at_fpr_le_0.01']['false_positives']
            decisions=s>=overall['threshold'];fixed=g['at_overall_fold_threshold']
            assert int((decisions&(labels==1)).sum())==fixed['true_positives']
            assert int((decisions&(labels==0)).sum())==fixed['false_positives']
        if key[0]=='U01-W15T':
            labels=y[ti];positive=labels==1;counts=Counter(accounts[ti][positive]);n=positive.sum();a=len(counts)
            expected_weights=np.ones(len(ti));expected_weights[positive]=[.5+.5*n/(a*counts[v]) for v in accounts[ti][positive]]
            weights=np.load(Path(entry['bundle']).parent/'sample_weights.npy');np.testing.assert_allclose(weights,expected_weights,atol=1e-13,rtol=1e-13)
            assert np.isclose(weights[positive].sum(),n,rtol=1e-13) and np.array_equal(weights[~positive],np.ones((~positive).sum()))
            reference=models[('U01-I00',key[1])].preprocessor
            assert bundle.preprocessor.manifest()==reference.manifest()
            np.testing.assert_array_equal(bundle.preprocessor.scaler_.mean_,reference.scaler_.mean_)
            np.testing.assert_array_equal(bundle.preprocessor.scaler_.scale_,reference.scaler_.scale_)
        checks.append({'candidate':key[0],'fold':key[1],'status':'PASS','rows':len(vi)})
    # Compare typed canonical values/dtypes against the authoritative batch frame.
    selected=np.linspace(0,len(outcomes)-1,128,dtype=int)
    constructed=pd.concat([_typed_single_frame(outcomes[i].features) for i in selected],ignore_index=True)
    pd.testing.assert_frame_equal(constructed,frame.iloc[selected].reset_index(drop=True),check_exact=True)
    raw=[r.fields for r in read_csv(args.train,training=True)];stress_checks=0
    for scenario in ['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']:
        features=[]
        for record in raw:
            r={n:record[n] for n in STREAM_COLUMNS}
            if scenario=='blank_timestamp':r['event_ts']=''
            elif scenario=='truncated_sensor':r['sensor_payload']=r['sensor_payload'][:-1]
            elif scenario=='invalid_handshake':r['handshake_ms']='N/A'
            else:r['retry_count']='-'
            features.append(extract_record(r))
        damaged=canonical_frame(features)
        for entry in weighted:
            key=(entry['candidate'],entry['fold']);saved=np.load(Path(entry['bundle']).parent/f'{scenario}.npz');idx=saved['indices'];mask=saved['eligible'];bundle=models[key]
            expected_mask=np.array([outcomes[i].eligible and bool(features[i].substantive_sources) for i in idx]);np.testing.assert_array_equal(mask,expected_mask)
            state=joblib.hash(bundle);score=bundle.predict_canonical(damaged.iloc[idx].loc[mask])
            np.testing.assert_allclose(score,saved['scores'][mask],atol=1e-12,rtol=1e-12);assert joblib.hash(bundle)==state;stress_checks+=1
    performance=[];roundtrips=[]
    for entry in [e for e in entries if e['candidate'] in ('U01-I00','U01-W15T')]:
        key=(entry['candidate'],entry['fold']);old=models[key];fast=FastCandidateInference(old.preprocessor,old.estimator)
        fixture=json.loads(Path(entry['fixture']).read_text());outcomes_sample=[process_record(RawRecord(i+1,r),IdentityPolicy()) for i,r in enumerate(fixture)]
        assert all(fast.eligible(o) for o in outcomes_sample)
        expected_frame=canonical_frame([o.features for o in outcomes_sample]);expected_transform=old.preprocessor.transform(expected_frame)
        new_frame=pd.concat([_typed_single_frame(o.features) for o in outcomes_sample],ignore_index=True)
        pd.testing.assert_frame_equal(expected_frame,new_frame,check_exact=True)
        np.testing.assert_array_equal(expected_transform,fast.preprocessor.transform(new_frame))
        expected=old.predict_canonical(expected_frame);path=output/f'{key[0]}-f{key[1]}-prototype.joblib'
        joblib.dump(fast,path,compress=3);restored=joblib.load(path);state=joblib.hash(restored)
        actual=np.array([restored.score_outcome(o) for o in outcomes_sample]);np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
        assert joblib.hash(restored)==state
        roundtrips.append({'candidate':key[0],'fold':key[1],'status':'PASS','rows':len(actual),'bytes':path.stat().st_size,'max_score_difference':float(np.max(np.abs(actual-expected))),'fitted_state_unchanged':True})
        if key[0]!='U01-I00':continue # One matched performance investigation, no candidate benchmark sweep.
        observations={'before':[],'after':[]};blocks=[];old_state=joblib.hash(old);fast_state=joblib.hash(fast)
        for name,model in [('before',old),('after',fast),('after',fast),('before',old)]:
            model.score_outcome(outcomes_sample[0]);samples=[];values=[]
            for index,record in enumerate(fixture):
                clock=time.perf_counter();outcome=process_record(RawRecord(index+1,record),IdentityPolicy());value=model.score_outcome(outcome)
                samples.append(time.perf_counter()-clock);values.append(value)
            np.testing.assert_allclose(values,expected,atol=1e-12,rtol=1e-12)
            observations[name].extend(samples);blocks.append({'path':name,'mean_seconds':float(np.mean(samples))})
        assert joblib.hash(old)==old_state and joblib.hash(fast)==fast_state
        before=float(np.mean(observations['before']));after=float(np.mean(observations['after']))
        performance.append({'fold':key[1],'status':'PASS','records':len(fixture),'calls_each_path':len(observations['before']),
            'before_mean_seconds':before,'after_mean_seconds':after,'reduction_fraction':1-after/before,'blocks':blocks,
            'transform_exact':True,'canonical_values_dtypes_exact':True,'prediction_parity':True,'fitted_state_unchanged':True})
        print('Matched U01 prototype fold',key[1],before,after,flush=True)
    assert not any(n.startswith(('experiments','analysis')) for n in sys.modules)
    assert all(importlib.util.find_spec(n) is None for n in ['imblearn','pytest','matplotlib'])
    return {'approval':'A15A','status':'PASS','independent_fold_checks':checks,'heldout_prediction_rows':sum(r['rows'] for r in checks),
        'weighted_corruption_checks':stress_checks,'canonical_actual_rows_checked':128,'prototype_roundtrips':roundtrips,'performance':performance,
        'training_weight_formula_class_masses_and_state_verified':True,'both_threshold_scopes_independently_verified':True,
        'inference_only_dependencies':True,'fit_APIs_blocked':True,'new_classifier_fits':0,
        'method':'Warm ABBA matched within-process12rawfixtures/fold, oneCPU/threads1; raw validation/extraction through genuine score, no queue/sink/import/load. Fresh identity per independent call, not replay duplicate bypass.',
        'limits':'Candidate-only prototype, protected core/default artifact/loader unchanged; not production promotion/full streaming benchmark or final artifact verification'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen-dir','a14-registry','delta-private','results','report']:p.add_argument('--'+n,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1),patch.object(LogisticRegression,'fit',forbidden),patch.object(StandardScaler,'fit',forbidden),patch.object(OneHotEncoder,'fit',forbidden),patch.object(ModelPreprocessor,'fit',forbidden),patch.object(MajorPreprocessor,'fit',forbidden):r=verify(a)
    Path(a.report).write_text(json.dumps(r,indent=2)+'\n');print('Independent weights/metrics/thresholds/prototype serving PASS, zero fits')
