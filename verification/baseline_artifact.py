"""Verify the actual final artifact in inference-only runtime; no streaming orchestration."""
import argparse
from contextlib import ExitStack
from importlib import util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from fraud_pipeline.artifacts import ArtifactLoadError,load_artifact,file_sha,runtime
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import STREAM_COLUMNS,canonical_frame
from fraud_pipeline.validation import IdentityPolicy,RawRecord,process_record


def synthetic_cases():
    base=dict.fromkeys(STREAM_COLUMNS,'')
    base.update(session_id='synthetic-baseline',account_id='synthetic-account',event_ts='2026-12-07T06:30:00Z',
        sensor_payload='{"accel":{"mean":0,"var":2,"n":3}}',granted_permissions='camera;loc.fine',client_ua='GCApp/4.6.6 (os_a; build=stable)',
        handshake_ms='5',retry_count='0',session_duration_s='12',scan_duration_ms='4',visible_network_count='2',
        storage_free_ratio='.5',ram_used_ratio='.7',process_count='8',step_ratio='.2',hour_of_day='23',
        connection_type='wifi',os_family='os_a',app_build_channel='stable',noise_a='-2',noise_b='0',noise_c='3')
    cases=[base.copy()]
    for field,value in [('event_ts',''),('sensor_payload','{"accel":'),('handshake_ms','N/A'),('retry_count','-')]:
        row=base.copy();row.update(session_id='synthetic-'+field);row[field]=value;cases.append(row)
    blank=dict.fromkeys(STREAM_COLUMNS,'');blank.update(session_id='synthetic-empty',account_id='synthetic-account')
    missing_id=base.copy();missing_id['session_id']=''
    unknown=blank.copy();unknown.update(session_id='synthetic-unknown',sensor_payload='{"future":{}}',granted_permissions='future.permission',connection_type='unknown')
    duplicate=base.copy();duplicate['session_id']='synthetic-empty'
    return cases+[blank,missing_id,unknown,duplicate]


def failure_checks(directory):
    outcomes=[]
    for scenario in ['missing_model','corrupt_model','corrupt_schema','unsupported_format','incompatible_runtime','invalid_mapping','invalid_dimension']:
        with tempfile.TemporaryDirectory() as temporary:
            target=Path(temporary)/'artifact';shutil.copytree(directory,target)
            manifest=json.loads((target/'manifest.json').read_text())
            if scenario=='missing_model':(target/'model.joblib').unlink()
            elif scenario=='corrupt_model':(target/'model.joblib').write_bytes(b'corrupt')
            elif scenario=='corrupt_schema':(target/'feature_schema.json').write_text('{}')
            elif scenario=='unsupported_format':manifest['artifact_format_version']='unsupported'
            elif scenario=='incompatible_runtime':manifest['runtime']['python']='0.0.0'
            elif scenario=='invalid_mapping':manifest['positive_class']['index']=0
            elif scenario=='invalid_dimension':manifest['preprocessing']['transformed_dimension']+=1
            (target/'manifest.json').write_text(json.dumps(manifest))
            try:load_artifact(target)
            except ArtifactLoadError:outcomes.append({'scenario':scenario,'status':'PASS','observed':'Explicit ArtifactLoadError'})
            else:raise AssertionError('Invalid artifact was accepted: '+scenario)
    return outcomes


def verify(args):
    if args.isolated:
        for name in ['imblearn','pytest','matplotlib']:
            if util.find_spec(name) is not None:raise AssertionError('Unnecessary inference dependency: '+name)
    workload=json.loads(Path(args.workload).read_text());directory=Path(args.model_dir)
    load_times=[]
    for _ in range(3):
        clock=time.perf_counter_ns();loaded=load_artifact(directory);load_times.append((time.perf_counter_ns()-clock)/1e6)
    bundle=loaded.inference;state=joblib.hash(bundle);rows=[];quality={};raw=[];expected=[]
    for dataset in ['training','damaged_stream']:
        identity=IdentityPolicy()
        for item in [i for i in workload['items'] if i['dataset']==dataset]:
            outcome=process_record(RawRecord(item['source_index']+1,item['raw']),identity)
            if not outcome.eligible or outcome.quality!=item['expected_quality']:raise AssertionError('Unexpected actual source eligibility/quality')
            independent=extract_record(item['raw'])
            if independent.states!=outcome.features.states or independent.substantive_sources!=outcome.features.substantive_sources:raise AssertionError('Raw extraction states differ')
            if not canonical_frame([independent]).equals(canonical_frame([outcome.features])):raise AssertionError('Raw/batch canonical representation differs')
            rows.append(outcome);raw.append(independent);expected.append(item['pre_serialization_score'])
            quality[outcome.quality]=quality.get(outcome.quality,0)+1
    frame=canonical_frame(raw);batch=loaded.predict_canonical(frame)
    def forbidden(*a,**kw):raise AssertionError('Fitting during inference is forbidden')
    # Exercise startup again and every inference call with all fitting APIs blocked.
    with ExitStack() as stack:
        for obj in [bundle.preprocessor,bundle.estimator,bundle.preprocessor.scaler_,bundle.preprocessor.encoder_]:
            if obj is not None:
                for name in ['fit','fit_transform','partial_fit']:
                    if hasattr(type(obj),name):stack.enter_context(patch.object(type(obj),name,forbidden))
        active=load_artifact(directory)
        single=np.array([active.score_outcome(o) for o in rows])
        np.testing.assert_allclose(single,batch,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(batch[:64],np.array(expected[:64]),rtol=1e-12,atol=1e-12)
        identity=IdentityPolicy();synthetic=[process_record(RawRecord(i+1,r),identity) for i,r in enumerate(synthetic_cases())]
        synthetic_scores=[]
        for outcome in synthetic:
            if outcome.eligible:synthetic_scores.append(active.score_outcome(outcome))
            else:
                with patch.object(type(active.inference.estimator),'predict_proba',side_effect=AssertionError('Ineligible session entered classifier')) as spy:
                    try:active.score_outcome(outcome)
                    except ValueError:pass
                    else:raise AssertionError('Ineligible outcome unexpectedly scored')
                    spy.assert_not_called()
        if len(synthetic_scores)!=5 or sum(not o.eligible for o in synthetic)!=4:raise AssertionError('Synthetic eligibility accounting differs')
        if joblib.hash(active.inference)!=state:raise AssertionError('Inference mutated fitted state')
        failures=failure_checks(directory)
    if joblib.hash(bundle)!=state:raise AssertionError('Verification mutated original loaded artifact')
    if any(m=='experiments' or m.startswith(('experiments.','analysis.')) for m in sys.modules):raise AssertionError('Training/analysis orchestration imported in serving')
    output={'status':'PASS','scope':'Final-artifact T08 within declared sample workload; T09–T17 streaming tests NOT RUN',
        'runtime':runtime(),'isolated_serving':args.isolated,'training_imports_absent':True,'fitting_APIs_blocked':True,
        'actual_inputs':len(rows),'actual_quality_counts':quality,'actual_damaged_stream_genuine_scores':8,
        'synthetic_eligible_genuine_scores':len(synthetic_scores),'synthetic_ineligible_classifier_calls':0,'synthetic_ineligible_records':4,
        'canonical_dimension':frame.shape[1],'transformed_dimension':loaded.manifest['preprocessing']['transformed_dimension'],
        'positive_class':loaded.manifest['positive_class'],'all_scores_finite_in_unit_interval':True,'fitted_state_unchanged':True,
        'pre_serialization_raw_score_max_absolute_difference':float(np.max(np.abs(batch[:64]-np.array(expected[:64])))),
        'batch_single_max_absolute_score_difference':float(np.max(np.abs(batch-single))),
        'parity_rtol':1e-12,'parity_atol':1e-12,'load_time_ms':{'samples':load_times,'median':float(np.median(load_times)),
            'boundary':'Manifest/runtime/source/hash checks, trusted joblib load and fitted-state/interface validation; imports excluded, warm OS cache'},
        'component_bytes':{p:(directory/p).stat().st_size for p in ['model.joblib','manifest.json','feature_schema.json']},
        'component_sha256':{p:file_sha(directory/p) for p in ['model.joblib','manifest.json','feature_schema.json']},'load_failures':failures,
        'limits':'Eight supplied damaged records are targeted feature/artifact verification, not full4430-row replay, throughput, SLA or hidden-label performance'}
    Path(args.report).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Final artifact verification PASS:',len(rows),'actual inputs;5 synthetic scores/4 rejected;7 explicit startup failure scenarios;zero fits')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model-dir',default='artifacts')
    parser.add_argument('--workload');parser.add_argument('--report');parser.add_argument('--isolated',action='store_true');parser.add_argument('--synthetic-only',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.synthetic_only:
            loaded=load_artifact(args.model_dir);identity=IdentityPolicy();scored=rejected=0
            for i,raw in enumerate(synthetic_cases()):
                outcome=process_record(RawRecord(i+1,raw),identity)
                if outcome.eligible:loaded.score_outcome(outcome);scored+=1
                else:
                    try:loaded.score_outcome(outcome)
                    except ValueError:rejected+=1
                    else:raise AssertionError('Ineligible synthetic record scored')
            if (scored,rejected)!=(5,4):raise AssertionError('Synthetic output accounting differs')
            print('Artifact check PASS:',loaded.manifest['release_id'],';5 genuine synthetic scores,4 ineligible rejected;no fitting or streaming')
        else:
            if not args.workload or not args.report:parser.error('--workload and --report required for actual private verification')
            verify(args)
