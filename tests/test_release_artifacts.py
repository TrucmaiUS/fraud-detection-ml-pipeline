"""Strict v2 fixtures: analytic classifier state, no predictive estimator fits."""
from datetime import datetime,timezone
import json
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from fraud_pipeline import artifacts as v1
from fraud_pipeline import release_artifacts as r
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.candidate_fast import FastCandidateInference
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame
from test_features import valid


@pytest.fixture(scope='module')
def specimen(tmp_path_factory):
    directory=tmp_path_factory.mktemp('v2')
    # Stable thirteen categories, including three reserved missing slots.
    old=json.loads((v1.ROOT/'artifacts/manifest.json').read_text())
    base=v1.load_artifact(v1.ROOT/'artifacts').inference.preprocessor
    frame=canonical_frame([extract_record(valid(handshake_ms='2')),extract_record(valid(handshake_ms='6'))])
    frame=frame.iloc[np.arange(15368)%2].reset_index(drop=True).copy()
    for name,vocabulary in zip(base.categorical_names_,base.encoder_.categories_):
        known=[v for v in vocabulary if v!='__MISSING__']
        frame[name]=pd.array([known[i%len(known)] for i in range(len(frame))],dtype=pd.StringDtype(storage='python'))
    pre=MajorPreprocessor('major_numeric').fit(frame)
    est=LogisticRegression(solver='lbfgs',C=1.,max_iter=1000,fit_intercept=True,random_state=42)
    est.classes_=np.array([0,1]);est.n_features_in_=141;est.coef_=np.zeros((1,141));est.coef_[0,0]=1
    est.intercept_=np.zeros(1);est.n_iter_=np.array([1])
    bundle=FastCandidateInference(pre,est);joblib.dump(bundle,directory/'model.joblib',compress=3)
    (directory/'feature_schema.json').write_text(json.dumps(r.release_schema()))
    training={'source_sha256':r.SOURCE_SHA,'rows':15368,'labels':{'0':14722,'1':646},'classifier_fits':1,
        'configuration_sha256':v1.file_sha(v1.ROOT/'configs/release.ua-major.v2.json'),
        'accepted_development_partition_sha256':'30223ea2bfa56a651d8223b51b0508893897488ea34849a0108fbb1e96ac4490'}
    manifest=r.build_manifest(bundle,directory,training,datetime.now(timezone.utc).isoformat())
    (directory/'manifest.json').write_text(json.dumps(manifest))
    return directory,manifest,bundle,frame.iloc[:2]


def test_roundtrip_analytic_prediction_and_no_fit(specimen):
    path,m,bundle,frame=specimen
    before=joblib.hash(bundle)
    with patch.object(LogisticRegression,'fit',side_effect=AssertionError('No fit')):
        loaded=r.load_release(path)
        np.testing.assert_allclose(loaded.predict_canonical(frame),[1/(1+np.e),np.e/(1+np.e)],atol=1e-15,rtol=0)
    assert joblib.hash(bundle)==before
    names=m['preprocessing']['layout']['output_feature_names']
    assert names[63]=='missing__handshake_ms' and names[-2:]==['value__ua_major','missing__ua_major']


@pytest.mark.parametrize('case',['version','release','runtime','source','rows','labels','partition','configuration','core',
    'candidate','layout','projection','positive','estimator','extra','checksum','missing','duplicate_json','nonfinite_json'])
def test_before_deserialization_rejections(specimen,tmp_path,case):
    import copy,shutil
    path,original,*_=specimen;m=copy.deepcopy(original)
    for p in path.iterdir():shutil.copyfile(p,tmp_path/p.name)
    if case=='version':m['artifact_format_version']='9.0.0'
    elif case=='release':m['release_id']='unapproved'
    elif case=='runtime':m['runtime']['python']='0'
    elif case=='source':m['training']['source_sha256']='0'*64
    elif case=='rows':m['training']['rows']=1
    elif case=='labels':m['training']['labels']['1']=1
    elif case=='partition':m['training']['accepted_development_partition_sha256']='0'*64
    elif case=='configuration':m['training']['configuration_sha256']='0'*64
    elif case=='core':m['implementation_sha256']['src/fraud_pipeline/features.py']='0'*64
    elif case=='candidate':m['implementation_sha256']['src/fraud_pipeline/candidate_fast.py']='0'*64
    elif case=='layout':m['preprocessing']['layout']['output_feature_names'].reverse()
    elif case=='projection':m['schema_sha256']='0'*64
    elif case=='positive':m['positive_class']['index']=0
    elif case=='estimator':m['model']['effective_parameters']['C']=2.
    elif case=='extra':m['unapproved']=True
    elif case=='checksum':(tmp_path/'model.joblib').write_bytes(b'corrupt')
    elif case=='missing':(tmp_path/'model.joblib').unlink()
    text=json.dumps(m)
    if case=='duplicate_json':text='{"artifact_format_version":"2.0.0",'+text[1:]
    if case=='nonfinite_json':text=text[:-1]+',"bad":NaN}'
    (tmp_path/'manifest.json').write_text(text)
    with patch.object(r.joblib,'load',side_effect=AssertionError('Must reject first')) as spy:
        with pytest.raises(v1.ArtifactLoadError):r.load_release(tmp_path)
        spy.assert_not_called()


@pytest.mark.parametrize('case',['extra_payload','extra_pre','extra_base','extra_est','coef','intercept','classes','dimension',
    'iteration','median','base_median','ua_scale','base_scale','samples','vocabulary','fingerprint'])
def test_post_deserialization_state_rejections(specimen,case):
    import copy
    _,m,original,_=specimen;b=copy.deepcopy(original)
    if case=='extra_payload':b.raw_records=[]
    elif case=='extra_pre':b.preprocessor.raw_records=[]
    elif case=='extra_base':b.preprocessor.base_.raw_records=[]
    elif case=='extra_est':b.estimator.raw_records=[]
    elif case=='coef':b.estimator.coef_[0,0]=np.nan
    elif case=='intercept':b.estimator.intercept_[0]=np.inf
    elif case=='classes':b.estimator.classes_=np.array([1,0])
    elif case=='dimension':b.estimator.n_features_in_=140
    elif case=='iteration':b.estimator.n_iter_[0]=1000
    elif case=='median':b.preprocessor.statistics_=np.inf
    elif case=='base_median':b.preprocessor.base_.statistics_[0]=np.nan
    elif case=='ua_scale':b.preprocessor.scaler_.scale_[0]=0
    elif case=='base_scale':b.preprocessor.base_.scaler_.var_[0]=-1
    elif case=='samples':b.preprocessor.scaler_.n_samples_seen_=2
    elif case=='vocabulary':b.preprocessor.base_.encoder_.categories_[0][0]='invalid'
    elif case=='fingerprint':b.estimator.coef_[0,0]+=1
    with pytest.raises(v1.ArtifactLoadError):r.validate_fitted(b,m)


def test_a12_dispatch_unchanged():
    path=v1.ROOT/'artifacts'
    a=r.load_release(path);b=v1.load_artifact(path)
    assert joblib.hash(a.inference)==joblib.hash(b.inference)
