"""Trusted inference-only v1/v2 dispatcher. Integrity is not authenticity.

Only deserialize artifacts obtained from a trusted publisher. A replacement
manifest can bless malicious joblib bytes; checksums do not sandbox pickle.
"""
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from fraud_pipeline import artifacts as v1
from fraud_pipeline.candidate_fast import FastCandidateInference
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.preprocessing import ModelPreprocessor, POLICIES
from fraud_pipeline.schema import FEATURE_NAMES, NUMERIC, CATEGORICAL, feature_names_for, load_contract

VERSION='2.0.0'
RELEASE='ua-major-i00-v1'
DEFAULT_MODEL_DIR='artifacts/releases/'+RELEASE
SOURCE_SHA='2cb1b464d706010b75d61e134142b4140bd9797a2f221c13231a9257a070d853'
require=v1.require


def implementation_bindings():
    return {**v1.bindings(), **{p:v1.file_sha(v1.ROOT/p) for p in (
        'src/fraud_pipeline/candidate_ua.py','src/fraud_pipeline/candidate_fast.py',
        'src/fraud_pipeline/release_artifacts.py','configs/release.ua-major.v2.json')}}


def effective_parameters():
    # The effective sklearn 1.8 A10 configuration, including its deprecated
    # default marker, is recorded rather than passed as a deprecated argument.
    return v1.json_value(LogisticRegression(solver='lbfgs',C=1.,max_iter=1000,
        fit_intercept=True,random_state=42).get_params(deep=True))


def release_schema():
    return {'artifact_format_version':VERSION,'canonical':load_contract(),
        'projection':{'id':'U01','representation':'major_numeric','source_slots':67,
            'names':[n for n in FEATURE_NAMES if n not in ('ua_minor','ua_patch')],
            'validated_canonical_slots':69,'removed_predictors':['ua_minor','ua_patch']},
        'transformed_blocks':['63 non-UA numeric values','63 non-UA missing masks',
            'training-fitted structured one-hot','scaled ua_major','missing ua_major']}


def scaler_state(scaler):
    return v1.json_value({'parameters':scaler.get_params(),'mean':scaler.mean_,
        'variance':scaler.var_,'scale':scaler.scale_,'samples':scaler.n_samples_seen_,
        'input_dimension':scaler.n_features_in_})


def preprocessing_state(pre):
    return {'class_path':v1.class_path(pre),'fitted_state_hash':joblib.hash(pre),
        'base_manifest':pre.base_.manifest(),'base_scaler':scaler_state(pre.base_.scaler_),
        'base_encoder_parameters':{k:('float64' if k=='dtype' else v1.json_value(v)) for k,v in pre.base_.encoder_.get_params().items()},
        'ua_median':pre.statistics_,'ua_fallback':0.,'ua_scaler':scaler_state(pre.scaler_),
        'layout':pre.manifest()}


def build_manifest(bundle,directory,training,created_utc):
    directory=Path(directory)
    return v1.json_value({'artifact_format':'joblib.fitted-inference','artifact_format_version':VERSION,
        'release_id':RELEASE,'approval':'A15B','created_utc':created_utc,'runtime':v1.runtime(),
        'implementation_sha256':implementation_bindings(),'training':training,
        'model':{'model_id':'M02','imbalance':'I00','features':'U01','representation':'major_numeric',
            'class_path':v1.class_path(bundle.estimator),'effective_parameters':bundle.estimator.get_params()},
        'schema_sha256':v1.fingerprint(release_schema()),'preprocessing':preprocessing_state(bundle.preprocessor),
        'estimator_state_hash':v1.estimator_state_hash(bundle.estimator),
        'positive_class':{'classes':[0,1],'label':1,'index':1,'method':'predict_proba',
            'semantics':'Continuous positive-class ranking score; not calibrated probability or decision threshold'},
        'components':{n:{'bytes':(directory/n).stat().st_size,'sha256':v1.file_sha(directory/n)}
            for n in ('model.joblib','feature_schema.json')}})


def validate_before_load(directory,m):
    expected={'artifact_format','artifact_format_version','release_id','approval','created_utc','runtime',
        'implementation_sha256','training','model','schema_sha256','preprocessing','estimator_state_hash','positive_class','components'}
    require(type(m) is dict and set(m)==expected,'Incomplete/unsupported v2 manifest fields')
    require((m['artifact_format'],m['artifact_format_version'],m['release_id'],m['approval'])==
        ('joblib.fitted-inference',VERSION,RELEASE,'A15B'),'Unsupported artifact/release identity')
    timestamp=datetime.fromisoformat(m['created_utc'].replace('Z','+00:00'))
    require(timestamp.utcoffset() is not None and timestamp.utcoffset().total_seconds()==0,'Creation timestamp must be UTC')
    require(m['runtime']==v1.runtime(),'Runtime/dependency compatibility mismatch')
    require(m['implementation_sha256']==implementation_bindings(),'Implementation/configuration binding mismatch')
    require(m['model']=={'model_id':'M02','imbalance':'I00','features':'U01','representation':'major_numeric',
        'class_path':'sklearn.linear_model._logistic.LogisticRegression','effective_parameters':effective_parameters()},'Effective estimator configuration mismatch')
    training=m['training']
    require(training['source_sha256']==SOURCE_SHA and type(training['rows']) is int and training['rows']==15368
        and training['labels']=={'0':14722,'1':646} and training['classifier_fits']==1,'Training provenance/count mismatch')
    require(training['accepted_development_partition_sha256']=='30223ea2bfa56a651d8223b51b0508893897488ea34849a0108fbb1e96ac4490','Frozen partition binding mismatch')
    require(training['configuration_sha256']==v1.file_sha(v1.ROOT/'configs/release.ua-major.v2.json'),'Training configuration binding mismatch')
    require(m['positive_class']=={'classes':[0,1],'label':1,'index':1,'method':'predict_proba',
        'semantics':'Continuous positive-class ranking score; not calibrated probability or decision threshold'},'Positive-class mapping mismatch')
    require(set(m['components'])=={'model.joblib','feature_schema.json'},'Required components mismatch')
    for name,entry in m['components'].items():
        path=directory/name
        require(type(entry) is dict and set(entry)=={'bytes','sha256'} and type(entry['bytes']) is int and entry['bytes']>0,'Invalid component declaration')
        require(path.is_file() and path.stat().st_size==entry['bytes'] and v1.file_sha(path)==entry['sha256'],'Component checksum/size mismatch: '+name)
    schema=release_schema()
    require(v1.read_manifest(directory/'feature_schema.json')==schema and m['schema_sha256']==v1.fingerprint(schema),'Canonical/projection schema mismatch')
    p=m['preprocessing'];layout=p['layout'];base=p['base_manifest']
    names=layout['output_feature_names']
    numeric=[n for n in NUMERIC if not n.startswith('ua_')]
    expected_names=['value__'+n for n in numeric]+['missing__'+n for n in numeric]
    expected_names += ['category__'+n+'__'+v for n in CATEGORICAL for v in base['categories'][n]]
    expected_names += ['value__ua_major','missing__ua_major']
    require(names==expected_names and len(names)==len(set(names))==141 and layout['encoded_dimension']==141
        and layout['output_dtype']=='float64','Transformed layout/order/dimension mismatch')


def finite_array(value,shape,label):
    require(type(value) is np.ndarray and value.shape==shape and value.dtype.kind in 'fi'
        and np.isfinite(value).all(),'Invalid learned state: '+label)


def validate_fitted(bundle,m):
    require(type(bundle) is FastCandidateInference and set(vars(bundle))=={'preprocessor','estimator','representation'}
        and bundle.representation=='major_numeric','Unsupported concrete fitted inference object')
    p,e=bundle.preprocessor,bundle.estimator
    require(type(p) is MajorPreprocessor and set(vars(p))=={'representation','base_','statistics_','scaler_','output_names_'}
        and p.representation=='major_numeric','Unsupported candidate fitted state')
    base=p.base_
    expected_base={'model_id','variant','feature_names_in_','n_features_in_','numeric_names_','categorical_names_',
        'policy_','schema_version_','preprocessing_version_','base_provenance_','output_provenance_',
        'statistics_','all_missing_','scaler_','encoder_','output_names_'}
    require(type(base) is ModelPreprocessor and set(vars(base))==expected_base and base.model_id=='M02'
        and base.variant=='F05' and base.policy_==POLICIES['M02'],'Unsupported base fitted state')
    require(tuple(base.feature_names_in_)==feature_names_for('F05') and base.n_features_in_==66
        and base.numeric_names_==tuple(n for n in NUMERIC if not n.startswith('ua_'))
        and base.categorical_names_==CATEGORICAL,'Base input layout mismatch')
    require(type(base.encoder_) is OneHotEncoder and type(base.scaler_) is StandardScaler and type(p.scaler_) is StandardScaler,'Unsupported fitted component class')
    finite_array(base.statistics_,(63,),'medians')
    require(type(base.all_missing_) is np.ndarray and base.all_missing_.shape==(63,) and base.all_missing_.dtype==bool,'Invalid all-missing mask')
    require(np.isfinite(p.statistics_) and p.statistics_>=0,'Invalid UA median')
    for scaler,dimension in [(base.scaler_,63),(p.scaler_,1)]:
        require(set(vars(scaler))=={'copy','with_mean','with_std','n_features_in_','n_samples_seen_','mean_','var_','scale_'},'Unexpected scaler attributes')
        for name in ('mean_','var_','scale_'):finite_array(getattr(scaler,name),(dimension,),name)
        require((scaler.var_>=0).all() and (scaler.scale_>0).all() and scaler.n_features_in_==dimension
            and int(scaler.n_samples_seen_)==15368,'Scaler dimension/sample/variance mismatch')
    require(base.encoder_.n_features_in_==3 and base.encoder_.handle_unknown=='ignore'
        and base.encoder_.sparse_output is False and base.encoder_.drop is None,'Encoder configuration mismatch')
    for category in base.encoder_.categories_:
        values=category.tolist()
        require(all(type(v) is str for v in values) and values==sorted(set(values)) and '__MISSING__' in values,'Invalid learned categorical vocabulary')
    require(preprocessing_state(p)==m['preprocessing'],'Complete preprocessing state/fingerprint mismatch')
    require(type(e) is LogisticRegression and set(vars(e))==set(e.get_params())|{'classes_','coef_','intercept_','n_features_in_','n_iter_'},'Unsupported estimator attributes/class')
    require(v1.json_value(e.get_params())==effective_parameters()==m['model']['effective_parameters'],'Estimator parameter mismatch')
    require(e.n_features_in_==141 and e.classes_.dtype.kind in 'iu' and e.classes_.tolist()==[0,1],'Estimator dimension/classes mismatch')
    finite_array(e.coef_,(1,141),'coefficients');finite_array(e.intercept_,(1,),'intercept')
    require(e.n_iter_.shape==(1,) and 0<int(e.n_iter_[0])<1000,'Invalid/nonconverged estimator iteration state')
    require(v1.estimator_state_hash(e)==m['estimator_state_hash'],'Normalized estimator state mismatch')
    state=joblib.hash(bundle);v1.positive_class_scores(e,np.zeros((1,141)))
    require(joblib.hash(bundle)==state,'Startup inference probe mutated fitted state')


def load_release(model_dir=DEFAULT_MODEL_DIR):
    """Validate once at startup. No automatic fallback, repair or fitting."""
    directory=Path(model_dir)
    try:
        m=v1.read_manifest(directory/'manifest.json')
        require(type(m) is dict,'Manifest must be an object')
        version=m.get('artifact_format_version')
        if version==v1.FORMAT_VERSION:return v1.load_artifact(directory)
        require(version==VERSION,'Unsupported artifact format version')
        validate_before_load(directory,m)
        bundle=joblib.load(directory/'model.joblib');validate_fitted(bundle,m)
        return v1.LoadedArtifact(bundle,m)
    except v1.ArtifactLoadError:raise
    except Exception as error:raise v1.ArtifactLoadError('Release startup validation failed; no repair or fallback') from error
