"""Synthetic-only intelligent-monitoring demonstration; no risk-model training."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import io
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from fraud_pipeline.artifacts import fingerprint, file_sha
from fraud_pipeline.explanations import explain_outcome
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.features import extract_record
from fraud_pipeline.validation import RawRecord, IdentityPolicy, process_record
from fraud_pipeline.extension_novelty import ReferenceNovelty
from fraud_pipeline.extension_monitor import WindowMonitor
from fraud_pipeline.monitoring_profiles import package_profile, reference_identity, load_profile, CONFIG_PATHS, ROOT
from fraud_pipeline.streaming import Config, run_pipeline
from fraud_pipeline.extension_replay import replay
from verification.baseline_artifact import synthetic_cases
from verification.streaming_smoke import write_csv, read_rows


def synthetic_profile(loaded):
    """A fictional reference for demonstration only, with disjoint synthetic account sets."""
    def rows(prefix, size):
        answer=[]
        for i in range(size):
            row=synthetic_cases()[0].copy()
            row.update(session_id=f'synthetic-{prefix}-{i}',account_id=f'synthetic-{prefix}-account-{i%4}',
                handshake_ms=str(10+i%31),retry_count=str(i%3),noise_a=str((i%11)-5),
                client_ua=f'GCApp/{4+i%2}.6.6 (os_a; build=stable)')
            answer.append(row)
        return answer
    proper,calibration=rows('proper',256),rows('calibration',128)
    assert not {r['account_id'] for r in proper} & {r['account_id'] for r in calibration}
    train=canonical_frame([extract_record(r) for r in proper]);cal=canonical_frame([extract_record(r) for r in calibration])
    detector=ReferenceNovelty().fit(train,cal)
    risks=loaded.predict_canonical(train);novelty=detector.evaluate(train)['score']
    source=fingerprint({'synthetic_proper':proper,'synthetic_calibration':calibration})
    profile={'novelty':detector,'monitor':WindowMonitor().fit(train,risks,novelty),
        'risk_median':float(np.median(risks)),'semantics':'Fictional synthetic demo reference; no fraud calibration or real training profile',
        'source_sha256':source,'config_sha256':file_sha(ROOT/CONFIG_PATHS[1])}
    identity=reference_identity('synthetic_demo',source,fingerprint({'generator':'intelligent-demo-v1','source':source}),256,128)
    return profile,identity


def run(model_dir, report=None):
    loaded=load_release(model_dir)
    profile,identity=synthetic_profile(loaded)
    rows=synthetic_cases()
    for i in range(256):
        row=synthetic_cases()[0].copy();row.update(session_id=f'synthetic-shift-{i}',
            account_id=f'synthetic-demo-account-{i%4}',connection_type='future_transport')
        rows.append(row)
    def forbidden(*args,**kwargs):raise AssertionError('Fit during demonstration serving')
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);source=root/'synthetic.csv';write_csv(source,rows)
        pins=package_profile(profile,root/'reference',loaded,identity)
        with ExitStack() as stack:
            for cls in (LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor,MajorPreprocessor,ReferenceNovelty,WindowMonitor):
                for name in ('fit','fit_transform','partial_fit'):
                    if hasattr(cls,name):stack.enter_context(patch.object(cls,name,forbidden))
            valid=load_profile(root/'reference',loaded,pins['reference_id'],pins['manifest_sha256'])
            baseline=run_pipeline(Config(input_path=source,model_dir=Path(model_dir),run_dir=root/'default',queue_capacity=2),stderr=io.StringIO())
            optional=replay(Config(input_path=source,model_dir=Path(model_dir),run_dir=root/'optional',queue_capacity=2),
                direct=True,sidecars=True,profile=valid,stderr=io.StringIO())
            outcome=process_record(RawRecord(1,rows[0]),IdentityPolicy());explanation=explain_outcome(loaded,outcome)
        assert baseline.exit_code==optional.exit_code==3
        left,right=read_rows(root/'default/scores.csv'),read_rows(root/'optional/scores.csv')
        assert len(left)==len(right)==265
        for a,b in zip(left,right,strict=True):
            assert all(a[k]==b[k] for k in ('record_index','session_id','status','issue_codes'))
            if a['status']=='failed':assert a['risk_score']==b['risk_score']==''
            else:np.testing.assert_allclose(float(a['risk_score']),float(b['risk_score']),rtol=1e-12,atol=1e-12)
        events=[json.loads(line) for line in (root/'optional/extensions.jsonl').read_text().splitlines()]
        summary=json.loads((root/'optional/extensions_summary.json').read_text())
        high=sum(r.get('novelty',{}).get('high',False) for r in events)
        recurring=sum(r.get('pattern',{}).get('recurring',False) for r in events)
        warnings=sum(bool(r.get('monitor',{}).get('alerts')) for r in events)
        assert high>0 and recurring>0 and warnings>0
        assert summary['failures']=={} and summary['novelty_fitted_state_unchanged'] and summary['monitor_reference_unchanged']
        result={'status':'PASS','source':'All reference and replay sessions are synthetic; existing U01 classifier only',
            'reference_kind':'synthetic_demo','no_private_inputs':True,'risk_classifier_fits':0,
            'reference_preparation':'Synthetic-only unsupervised reference; all fit APIs blocked during serving',
            'records':265,'counters':optional.summary['counters'],'demo_replay_exit':3,'demo_exit':0,
            'default_fast_path_prediction_parity':'PASS, rtol=atol=1e-12',
            'high_novelty_observations':high,'recurring_signature_observations':recurring,'distribution_warning_checks':warnings,
            'reference_compatibility_validation':'PASS','reference_fitted_state_unchanged':True,
            'synthetic_explanation':{'risk_score':explanation['risk_score'],'intercept':explanation['intercept'],
                'logit':explanation['logit'],'groups':explanation['groups']},
            'meaning':'Novelty means unfamiliarity; drift means reference distribution change; recurring signatures are repeated source patterns, not validated emerging fraud clusters. None confirms fraud.'}
    if report:Path(report).write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model-dir',required=True);parser.add_argument('--report')
    args=parser.parse_args();run(args.model_dir,args.report)
