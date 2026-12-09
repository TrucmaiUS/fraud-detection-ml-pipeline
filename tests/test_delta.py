"""Independent A15A weight/threshold/fast-path fixtures; no classifier fitting."""
from dataclasses import replace
import joblib
import numpy as np
import pandas as pd
import pytest
from experiments.delta_protocols import tempered_positive_weights,fixed_threshold_diagnostics
from experiments.metrics import recall_at_fpr_one_percent
from fraud_pipeline.candidate_ua import MajorPreprocessor,CandidateInference
from fraud_pipeline.candidate_fast import FastCandidateInference,_typed_single_frame
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import FEATURE_NAMES,canonical_frame,SchemaInvariantError
from fraud_pipeline.validation import RawRecord,process_record,IdentityPolicy
from test_features import valid,blank


class ConstantEstimator:
    classes_=np.array([0,1])
    def predict_proba(self,frame):return np.tile([.75,.25],(len(frame),1))


def test_tempered_weights_analytic_and_class_mass():
    # Positive a:3 sessions, b:1. Npos4/Apos2 => a:5/6, b:1.5.
    y=np.array([1,1,1,1,0,0]);a=np.array(['a','a','a','b','a','c'])
    w=tempered_positive_weights(y,a)
    np.testing.assert_allclose(w,[5/6,5/6,5/6,1.5,1,1])
    assert w[y==1].sum()==pytest.approx(4) and w[y==0].sum()==2
    assert w.mean()==pytest.approx(1)
    changed=a.copy();changed[-2:]=['b','b']
    np.testing.assert_array_equal(w,tempered_positive_weights(y,changed))


@pytest.mark.parametrize('labels,accounts',[([0,0],['a','b']),([1,1],['a','b']),([0,2],['a','b']),([0,1],['a'])])
def test_weight_bad_training_support_rejected(labels,accounts):
    with pytest.raises(ValueError):tempered_positive_weights(labels,accounts)


def test_overall_threshold_is_not_subgroup_retuned():
    labels=np.r_[1,1,np.zeros(100,dtype=int)]
    scores=np.r_[.9,.8,.85,np.full(99,.1)]
    overall=recall_at_fpr_one_percent(labels,scores)
    mask=np.zeros(102,dtype=bool);mask[[1,2,3]]=True
    r=fixed_threshold_diagnostics(labels,scores,mask,overall)
    assert r['threshold']==.8 and r['true_positives']==1 and r['false_positives']==1
    assert r['false_positive_rate']==.5
    assert r['recall']==1
    none={**overall,'threshold':'+infinity','predict_none':True}
    r=fixed_threshold_diagnostics(labels,scores,mask,none)
    assert r['true_positives']==r['false_positives']==0


@pytest.fixture
def inference_pair():
    train=canonical_frame([extract_record(valid(client_ua=f'gcapp/{m}.2.3 (os_a; build=stable)')) for m in [2,4]])
    pre=MajorPreprocessor('major_numeric').fit(train)
    est=ConstantEstimator()
    return CandidateInference(pre,est,'major_numeric'),FastCandidateInference(pre,est)


@pytest.mark.parametrize('changes',[{}, {'handshake_ms':'0','retry_count':'0'}, {'event_ts':''},
    {'sensor_payload':'{"accel":'}, {'sensor_payload':'{}'}, {'sensor_payload':'{"future":{}}'},
    {'client_ua':'future-client'}, {'client_ua':''}, {'connection_type':'future'},
    {'handshake_ms':'N/A','retry_count':'-'}, {'granted_permissions':'camera;future.token;camera'},
    {'sensor_payload':'{"accel":{"mean":0,"var":2,"n":3},"gyro":{"mean":4,"var":"bad","n":2}}'}])
def test_fast_canonical_values_dtypes_transform_score_parity(inference_pair,changes):
    old,fast=inference_pair;outcome=process_record(RawRecord(1,valid(**changes)),IdentityPolicy())
    a=canonical_frame([outcome.features]);b=_typed_single_frame(outcome.features)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    state=joblib.hash(fast);values=old.preprocessor.transform(a)
    np.testing.assert_array_equal(values,fast.preprocessor.transform(b))
    assert old.score_outcome(outcome)==fast.score_outcome(outcome)==.25
    assert joblib.hash(fast)==state


@pytest.mark.parametrize('name,value',[('ua_major',-1.),('ua_minor',.5),('ua_patch',np.inf),
    ('retry_count',.5),('hour_of_day',24.),('sensor_accel_var',-1.),('sensor_count',3.),
    ('sensor_gyro_mean',1.),('permission_count',0.),('permission_camera',np.nan),
    ('permission_count',np.nan),('connection_type','UPPER')])
def test_fast_rejection_parity_including_joint_invariants(inference_pair,name,value):
    old,fast=inference_pair;outcome=process_record(RawRecord(1,valid()),IdentityPolicy())
    values=list(outcome.features.values);values[FEATURE_NAMES.index(name)]=value
    bad=replace(outcome,features=replace(outcome.features,values=tuple(values)))
    for model in [old,fast]:
        with pytest.raises(SchemaInvariantError):model.score_outcome(bad)


def test_fast_ineligible_and_all_missing_major(inference_pair):
    old,fast=inference_pair
    outcome=process_record(RawRecord(1,blank()),IdentityPolicy())
    for model in [old,fast]:
        with pytest.raises(ValueError):model.score_outcome(outcome)
    pre=MajorPreprocessor('major_numeric').fit(canonical_frame([extract_record(valid(client_ua=''))]*2))
    model=FastCandidateInference(pre,ConstantEstimator())
    outcome=process_record(RawRecord(1,valid(client_ua='gcapp/6.2.3 (os_a; build=stable)')),IdentityPolicy())
    values=pre.transform(_typed_single_frame(outcome.features))
    np.testing.assert_array_equal(values[:,-2:],[[6,0]])
    assert model.score_outcome(outcome)==.25


def test_fast_canonical_schema_rejections(inference_pair):
    old,fast=inference_pair;frame=canonical_frame([extract_record(valid())])
    for bad in [frame.iloc[:,::-1],frame.drop(columns=['ua_patch']),frame.assign(ua_major=frame.ua_major.astype('int64'))]:
        for model in [old,fast]:
            with pytest.raises(SchemaInvariantError):model.predict_canonical(bad)
    with pytest.raises(ValueError):FastCandidateInference(None,ConstantEstimator())
