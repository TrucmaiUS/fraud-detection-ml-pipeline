"""Independent artifact/startup fixtures; manually specified LR state, zero classifier fits."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest

from experiments.config import estimator_for,load_config
from fraud_pipeline.artifacts import ArtifactLoadError,ROOT,build_manifest,file_sha,load_artifact,estimator_state_hash
from fraud_pipeline.inference import FittedInference
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import FEATURE_NAMES,canonical_frame
from fraud_pipeline.validation import IdentityPolicy,RawRecord,process_record
from test_features import valid,blank


def write_manifest(directory,value):
    (directory/'manifest.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


@pytest.fixture
def artifact(tmp_path):
    frame=canonical_frame([extract_record(valid(handshake_ms='2')),extract_record(valid(handshake_ms='6'))])
    pre=ModelPreprocessor('M02').fit(frame)
    est=estimator_for(load_config('configs/experiments.stage_a.v1.json'),'M02')
    # Analytic logistic fixture: logit = standardized handshake, all other coefficients zero.
    # No estimator.fit call; expected scores are independently 1/(1+exp(±1)).
    est.classes_=np.array([0,1]);est.n_features_in_=len(pre.get_feature_names_out())
    est.coef_=np.zeros((1,est.n_features_in_));est.coef_[0,0]=1
    est.intercept_=np.zeros(1);est.n_iter_=np.array([1])
    bundle=FittedInference(pre,est);joblib.dump(bundle,tmp_path/'model.joblib',compress=3)
    (tmp_path/'feature_schema.json').write_bytes((ROOT/'configs/feature_schema.v1.json').read_bytes())
    manifest=build_manifest(bundle,tmp_path/'model.joblib',tmp_path/'feature_schema.json',
        {'source_sha256':'0'*64,'rows':2},'synthetic-a12-fixture',datetime.now(timezone.utc).isoformat())
    write_manifest(tmp_path,manifest)
    return tmp_path,manifest,frame,bundle


def test_analytic_scores_raw_batch_single_roundtrip_no_training(artifact):
    path,manifest,frame,bundle=artifact
    def forbidden(*args,**kwargs):raise AssertionError('Fitting during serving is forbidden')
    state=joblib.hash(bundle)
    with patch.object(type(bundle.preprocessor),'fit',forbidden),patch.object(type(bundle.estimator),'fit',forbidden):
        loaded=load_artifact(path)
        expected=np.array([1/(1+math.e),math.e/(1+math.e)])
        np.testing.assert_allclose(loaded.predict_canonical(frame),expected,rtol=0,atol=1e-15)
        for i,h in enumerate(['2','6']):
            outcome=process_record(RawRecord(i+1,valid(session_id=f'synthetic-{i}',handshake_ms=h)),IdentityPolicy())
            assert loaded.score_outcome(outcome)==pytest.approx(expected[i],abs=1e-15)
    assert joblib.hash(bundle)==state
    assert manifest['schema']['base_names']==list(FEATURE_NAMES)
    assert set(vars(loaded.inference))=={'preprocessor','estimator'}


@pytest.mark.parametrize('name',['model.joblib','manifest.json','feature_schema.json'])
def test_required_component_missing_fails_explicitly(artifact,name):
    path,*_=artifact;(path/name).unlink()
    with pytest.raises(ArtifactLoadError):load_artifact(path)


@pytest.mark.parametrize('name',['model.joblib','feature_schema.json'])
def test_checksum_failure_happens_before_deserialization(artifact,name):
    path,*_=artifact;(path/name).write_bytes((path/name).read_bytes()+b'corruption')
    with patch('fraud_pipeline.artifacts.joblib.load',side_effect=AssertionError('Must not deserialize')) as spy:
        with pytest.raises(ArtifactLoadError,match='checksum'):load_artifact(path)
        spy.assert_not_called()


@pytest.mark.parametrize('case',['version','runtime','schema_version','order','implementation','components','timestamp','unknown_top_field'])
def test_incompatible_manifest_rejected_before_joblib(artifact,case):
    path,m,*_=artifact
    if case=='version':m['artifact_format_version']='99.0.0'
    elif case=='runtime':m['runtime']['dependencies']['scikit-learn']='0.0'
    elif case=='schema_version':m['schema']['version']='99.0.0'
    elif case=='order':m['schema']['base_names'].reverse()
    elif case=='implementation':m['implementation_sha256']['src/fraud_pipeline/features.py']='0'*64
    elif case=='components':m['components']['../outside.joblib']=m['components'].pop('model.joblib')
    elif case=='timestamp':m['created_utc']='2026-12-08T00:00:00'
    elif case=='unknown_top_field':m['private_rows']=['synthetic']
    write_manifest(path,m)
    with patch('fraud_pipeline.artifacts.joblib.load',side_effect=AssertionError('Must not deserialize')) as spy:
        with pytest.raises(ArtifactLoadError):load_artifact(path)
        spy.assert_not_called()


@pytest.mark.parametrize('text',['{','{"x":1,"x":2}','{"x":NaN}','[]','null'])
def test_invalid_manifest_json_never_repairs(artifact,text):
    path,*_=artifact;(path/'manifest.json').write_text(text)
    with pytest.raises(ArtifactLoadError):load_artifact(path)


@pytest.mark.parametrize('case',['dimension','positive_index','positive_label','classes','parameters','pre_state','est_state','provenance','layout','dtype','training_rows','model_id','class_path'])
def test_loaded_state_must_match_declared_fitted_contract(artifact,case):
    path,m,*_=artifact
    if case=='dimension':m['preprocessing']['transformed_dimension']+=1
    elif case=='positive_index':m['positive_class']['index']=0
    elif case=='positive_label':m['positive_class']['label']=0
    elif case=='classes':m['positive_class']['classes']=[1,0]
    elif case=='parameters':m['model']['effective_parameters']['C']=2
    elif case=='pre_state':m['preprocessing']['fitted_state_hash']='0'*40
    elif case=='est_state':m['estimator_state_hash']='0'*40
    elif case=='provenance':m['preprocessing']['provenance'][0]['source']=['label']
    elif case=='layout':m['preprocessing']['transformed_names'].reverse()
    elif case=='dtype':m['preprocessing']['output_dtype']='float32'
    elif case=='training_rows':m['training']['rows']=3
    elif case=='model_id':m['model']['model_id']='M04'
    elif case=='class_path':m['model']['class_path']='synthetic.OtherEstimator'
    write_manifest(path,m)
    with pytest.raises(ArtifactLoadError):load_artifact(path)


def test_trusted_but_invalid_payload_is_explicit_startup_failure(artifact):
    path,m,*_=artifact;joblib.dump({'unexpected':'object'},path/'model.joblib')
    m['components']['model.joblib']={'sha256':file_sha(path/'model.joblib'),'bytes':(path/'model.joblib').stat().st_size};write_manifest(path,m)
    with pytest.raises(ArtifactLoadError,match='only fitted'):load_artifact(path)


def test_ineligible_missing_duplicate_unknown_only_never_calls_classifier(artifact):
    path,*_=artifact;loaded=load_artifact(path);identity=IdentityPolicy()
    cases=[blank(),valid(),valid(session_id=''),blank(session_id='synthetic-unknown',sensor_payload='{"future":{}}',granted_permissions='future.permission',connection_type='unknown')]
    outcomes=[process_record(RawRecord(i+1,r),identity) for i,r in enumerate(cases)]
    assert not any(o.eligible for o in outcomes)  # Failed first identity is still reserved.
    with patch.object(type(loaded.inference.estimator),'predict_proba',side_effect=AssertionError('Ineligible row reached classifier')) as spy:
        for o in outcomes:
            with pytest.raises(ValueError,match='Ineligible'):loaded.score_outcome(o)
        spy.assert_not_called()


def test_recovered_eligible_missing_value_produces_genuine_analytic_score(artifact):
    path,*_=artifact;loaded=load_artifact(path)
    outcome=process_record(RawRecord(1,valid(handshake_ms='N/A')),IdentityPolicy())
    assert outcome.eligible and outcome.quality=='recovered'
    # Median=4 -> standardized value=0 -> logistic(0)=0.5; no fabricated score path.
    assert loaded.score_outcome(outcome)==.5


def test_sklearn_singleton_stride_roundtrip_hash_is_value_stable(artifact,tmp_path):
    _,_,frame,bundle=artifact;est=bundle.estimator
    vector=np.r_[est.coef_[0],est.intercept_]
    est.coef_=vector[:-1][None,:];est.intercept_=vector[-1:]
    assert est.coef_.strides[0]==0  # Actual sklearn1.8 binary fit representation.
    state=estimator_state_hash(est);before=est.coef_.copy();path=tmp_path/'stride.joblib'
    joblib.dump(est,path);restored=joblib.load(path)
    assert restored.coef_.strides[0]!=0
    assert estimator_state_hash(restored)==state
    np.testing.assert_equal(restored.coef_,before)
    np.testing.assert_allclose(restored.predict_proba(bundle.preprocessor.transform(frame)),est.predict_proba(bundle.preprocessor.transform(frame)),rtol=0,atol=0)
    assert est.coef_.strides[0]==0  # Hashing did not alter the estimator.
