"""Independent A18 profile compatibility, failure isolation and on-demand explanations."""
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest

from fraud_pipeline.artifacts import file_sha, fingerprint
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.monitoring_profiles import package_profile, load_profile, ProfileLoadError
from fraud_pipeline.explanations import explain_outcome
from fraud_pipeline.extension_replay import replay
from fraud_pipeline.streaming import Config
from fraud_pipeline.validation import RawRecord,process_record,IdentityPolicy
from verification.intelligent_demo import synthetic_profile
from verification.streaming_smoke import write_csv
from verification.baseline_artifact import synthetic_cases


@pytest.fixture(scope='module')
def fitted():
    loaded=load_release('artifacts/releases/ua-major-i00-v1')
    profile,identity=synthetic_profile(loaded)
    return loaded,profile,identity


@pytest.fixture
def packaged(fitted,tmp_path):
    loaded,profile,identity=fitted
    pins=package_profile(profile,tmp_path/'profile',loaded,identity)
    return loaded,tmp_path/'profile',pins


def test_profile_round_trip_exact_fitted_state(packaged,fitted):
    loaded,directory,pins=packaged
    result=load_profile(directory,loaded,pins['reference_id'],pins['manifest_sha256'])
    assert joblib.hash(result.data)==joblib.hash(fitted[1])
    assert result.manifest['binding']['model_release']=='ua-major-i00-v1'


def test_exact_pinned_manifest_bytes_are_parsed_once(packaged):
    loaded,directory,pins=packaged;original=Path.read_bytes;reads=[]
    def read(path):
        if path==directory/'manifest.json':
            reads.append(path)
            assert len(reads)==1,'A second metadata read could race the verified checksum'
        return original(path)
    with patch.object(Path,'read_bytes',read):
        load_profile(directory,loaded,pins['reference_id'],pins['manifest_sha256'])
    assert len(reads)==1


@pytest.mark.parametrize('case',['version','release','model','schema','config','implementation','runtime','reference','reference_count','source','component_name','size','checksum','timestamp','extra'])
def test_incompatible_manifest_fails_before_deserialization(packaged,case):
    loaded,directory,pins=packaged;path=directory/'manifest.json';m=json.loads(path.read_text())
    if case=='version':m['version']='999'
    elif case=='release':m['binding']['model_release']='other'
    elif case=='model':m['binding']['model_manifest_sha256']='0'*64
    elif case=='schema':m['binding']['canonical_schema_version']='999'
    elif case=='config':m['binding']['configuration_sha256']['configs/monitoring.v1.json']='0'*64
    elif case=='implementation':m['binding']['implementation_sha256']={}
    elif case=='runtime':m['binding']['runtime']['python']='0.0.0'
    elif case=='reference':m['reference_id']='0'*64
    elif case=='reference_count':m['reference']['calibration_rows']=1
    elif case=='source':m['reference']['kind']='private_training_reference'
    elif case=='component_name':m['component']['filename']='../other.joblib'
    elif case=='size':m['component']['bytes']+=1
    elif case=='checksum':m['component']['sha256']='0'*64
    elif case=='timestamp':m['created_utc']='2026-01-01T00:00:00'
    else:m['unexpected']=True
    path.write_text(json.dumps(m));sha=file_sha(path)
    with patch('fraud_pipeline.monitoring_profiles.joblib.load',side_effect=AssertionError('unpickle forbidden')) as spy:
        with pytest.raises(ProfileLoadError):load_profile(directory,loaded,pins['reference_id'],sha)
        spy.assert_not_called()


@pytest.mark.parametrize('case',['wrong_pin','wrong_reference','missing_manifest','corrupt_payload','duplicate_json','nonstandard_json'])
def test_profile_integrity_and_expected_identity(packaged,case):
    loaded,directory,pins=packaged
    if case=='wrong_pin':pins['manifest_sha256']='0'*64
    elif case=='wrong_reference':pins['reference_id']='0'*64
    elif case=='missing_manifest':(directory/'manifest.json').unlink()
    elif case=='corrupt_payload':(directory/'profile.joblib').write_bytes(b'bad')
    else:
        (directory/'manifest.json').write_text('{"version":"1","version":"2"}' if case=='duplicate_json' else '{"version":NaN}')
        pins['manifest_sha256']=file_sha(directory/'manifest.json')
    with patch('fraud_pipeline.monitoring_profiles.joblib.load',side_effect=AssertionError('unpickle forbidden')) as spy:
        with pytest.raises(ProfileLoadError):load_profile(directory,loaded,pins['reference_id'],pins['manifest_sha256'])
        spy.assert_not_called()


@pytest.mark.parametrize('case',['median','calibration','numeric_layout','histogram','replay_state','class','state_hash'])
def test_invalid_fitted_payload_rejected_after_trusted_load(packaged,fitted,case):
    loaded,directory,pins=packaged;p=deepcopy(fitted[1]);m=json.loads((directory/'manifest.json').read_text())
    if case=='median':p['risk_median']=float('nan')
    elif case=='calibration':p['novelty'].calibration[0]=float('nan')
    elif case=='numeric_layout':p['novelty'].numeric_reference.pop('handshake_ms')
    elif case=='histogram':p['monitor'].reference['handshake_ms']['counts'][0]=-1
    elif case=='replay_state':p['monitor'].count=1
    elif case=='class':p['novelty']=object()
    else:m['fitted_state_hash']='wrong'
    joblib.dump(p,directory/'profile.joblib',compress=3)
    m['component'].update(bytes=(directory/'profile.joblib').stat().st_size,sha256=file_sha(directory/'profile.joblib'))
    (directory/'manifest.json').write_text(json.dumps(m));sha=file_sha(directory/'manifest.json')
    with pytest.raises(ProfileLoadError):load_profile(directory,loaded,pins['reference_id'],sha)


def test_incompatible_profile_rejected_before_any_acceptance(packaged,tmp_path):
    loaded,directory,pins=packaged;source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    result=replay(Config(input_path=source,run_dir=tmp_path/'run'),sidecars=True,profile_dir=directory,
        profile_manifest_sha256=pins['manifest_sha256'],reference_id='0'*64)
    assert result.exit_code==1 and result.summary['counters']['accepted']==0


def test_raw_profile_api_cannot_skip_compatibility(fitted,tmp_path):
    source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    result=replay(Config(input_path=source,run_dir=tmp_path/'run'),sidecars=True,profile=fitted[1])
    assert result.exit_code==1 and result.summary['counters']['accepted']==0


def test_profile_component_failure_isolated_from_scoring(packaged,tmp_path):
    loaded,directory,pins=packaged;source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    from fraud_pipeline.extension_novelty import ReferenceNovelty
    with patch.object(ReferenceNovelty,'_evaluate_validated',side_effect=RuntimeError('optional detector failed')):
        result=replay(Config(input_path=source,run_dir=tmp_path/'run'),direct=True,sidecars=True,profile_dir=directory,
            profile_manifest_sha256=pins['manifest_sha256'],reference_id=pins['reference_id'])
    assert result.exit_code==3 and result.summary['counters']['scored']==5 and result.summary['counters']['failed']==4
    report=json.loads((tmp_path/'run/extensions_summary.json').read_text());assert report['failures']=={'novelty':1}
    assert result.summary['artifact']['fitted_state_unchanged']


@pytest.mark.parametrize('model_dir',['artifacts','artifacts/releases/ua-major-i00-v1'])
def test_explanation_uses_default_inference_and_exact_positive_logit(model_dir):
    loaded=load_release(model_dir);state=joblib.hash(loaded.inference)
    outcome=process_record(RawRecord(1,synthetic_cases()[0]),IdentityPolicy())
    with patch('fraud_pipeline.extension_direct.DirectInference.score_outcome',side_effect=AssertionError('Direct path forbidden')):
        result=explain_outcome(loaded,outcome)
    assert result['risk_score']==loaded.score_outcome(outcome)
    assert result['intercept']+sum(c['logit_contribution'] for c in result['contributions'])==pytest.approx(result['logit'])
    assert sum(result['groups'].values())+result['intercept']==pytest.approx(result['logit'])
    assert joblib.hash(loaded.inference)==state


def test_ineligible_explanation_never_calls_classifier(fitted):
    loaded,_,_=fitted;outcome=process_record(RawRecord(1,synthetic_cases()[6]),IdentityPolicy())
    with patch.object(loaded.inference.estimator,'predict_proba',side_effect=AssertionError('ineligible')) as spy:
        with pytest.raises(ValueError):explain_outcome(loaded,outcome)
        spy.assert_not_called()
