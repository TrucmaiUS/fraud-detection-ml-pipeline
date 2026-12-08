"""Versioned trusted-joblib loading; no training, repair or ingestion side effects."""
from dataclasses import dataclass
from copy import copy
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re

import joblib
import numpy as np
from sklearn.utils.validation import check_is_fitted

from fraud_pipeline.inference import FittedInference, positive_class_scores
from fraud_pipeline.preprocessing import ModelPreprocessor, POLICIES, PREPROCESSING_VERSION
from fraud_pipeline.schema import FEATURE_NAMES, NUMERIC, CATEGORICAL, SCHEMA_VERSION, load_contract

FORMAT_VERSION = '1.0.0'
ROOT = Path(__file__).resolve().parents[2]
CORE = tuple(f'src/fraud_pipeline/{name}.py' for name in ('schema','features','validation','preprocessing','inference'))
DEPENDENCIES = ('cloudpickle','joblib','numpy','pandas','python-dateutil','scikit-learn','scipy','threadpoolctl','tzdata')


class ArtifactLoadError(RuntimeError):
    """Explicit startup failure; callers must stop before ingestion."""


def require(condition,message):
    if not condition:raise ArtifactLoadError(message)


def json_value(value):
    if isinstance(value,dict):return {str(k):json_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,np.ndarray)):return [json_value(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(json_value(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def class_path(value):return type(value).__module__+'.'+type(value).__qualname__
def runtime():return {'python':platform.python_version(),'system':platform.system(),'machine':platform.machine(),
    'dependencies':{name:version(name) for name in DEPENDENCIES}}
def bindings():return {name:file_sha(ROOT/name) for name in CORE+('configs/feature_schema.v1.json','configs/preprocessing.v1.json')}


def estimator_state_hash(estimator):
    """Hash identical learned arrays independently of serialization memory strides.

    sklearn binary LR creates coef_ with a zero singleton-axis stride. Joblib
    reloads an equivalent C-order array. Normalize copies for hashing only;
    neither the fitted estimator nor its predictive values are modified.
    """
    normalized=copy(estimator)
    for name,value in vars(estimator).items():
        if isinstance(value,np.ndarray):setattr(normalized,name,np.array(value,order='C',copy=True))
    return {'algorithm':'joblib.hash-array-c-order-v1','value':joblib.hash(normalized)}


def build_manifest(bundle,model_path,schema_path,training,release_id,created_utc):
    """Describe fitted inference state only; training code owns the explicit refit boundary."""
    pre=bundle.preprocessor;layout=pre.manifest();est=bundle.estimator
    classes=np.asarray(est.classes_);positive_index=int(np.flatnonzero(classes==1)[0])
    schema=load_contract()
    return json_value({'artifact_format':'joblib.fitted-inference','artifact_format_version':FORMAT_VERSION,
        'release_id':release_id,'approval':'A12','created_utc':created_utc,
        'model':{'model_id':pre.model_id,'imbalance':'I00','features':pre.variant,'class_path':class_path(est),'effective_parameters':est.get_params(deep=True)},
        'runtime':runtime(),'implementation_sha256':bindings(),'training':training,
        'schema':{'version':SCHEMA_VERSION,'base_dimension':len(FEATURE_NAMES),'base_names':FEATURE_NAMES,
            'dtypes':{f['name']:f['dtype'] for f in schema['features']}},
        'preprocessing':{'class_path':class_path(pre),'version':PREPROCESSING_VERSION,'policy':layout['policy'],
            'fitted_manifest_sha256':fingerprint(layout),'fitted_state_hash':joblib.hash(pre),
            'transformed_names':layout['output_names'],'transformed_dimension':layout['output_dimension'],
            'output_dtype':layout['output_dtype'],'provenance':layout['provenance']},
        'estimator_state_hash':estimator_state_hash(est),
        'positive_class':{'classes':classes,'label':1,'index':positive_index,'method':'predict_proba',
            'semantics':'Continuous positive-class ranking score in [0,1]; not a calibrated probability or serving decision threshold'},
        'components':{name:{'sha256':file_sha(path),'bytes':Path(path).stat().st_size} for name,path in [('model.joblib',model_path),('feature_schema.json',schema_path)]}})


def read_manifest(path):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ArtifactLoadError('Duplicate manifest key')
            result[key]=value
        return result
    def constant(value):raise ArtifactLoadError('Nonstandard manifest JSON constant')
    try:return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=constant)
    except (OSError,ValueError,UnicodeError) as error:raise ArtifactLoadError('Required manifest is unreadable or invalid') from error


def validate_before_load(directory,manifest):
    require(isinstance(manifest,dict),'Manifest must be an object')
    require(set(manifest)=={'artifact_format','artifact_format_version','release_id','approval','created_utc','model','runtime',
        'implementation_sha256','training','schema','preprocessing','estimator_state_hash','positive_class','components'},'Incomplete/unsupported manifest fields')
    require(manifest['artifact_format']=='joblib.fitted-inference' and manifest['artifact_format_version']==FORMAT_VERSION,'Unsupported artifact format version')
    require(manifest['approval']=='A12' and isinstance(manifest['release_id'],str) and re.fullmatch(r'[a-zA-Z0-9_.-]+',manifest['release_id']),'Invalid release identity')
    timestamp=datetime.fromisoformat(manifest['created_utc'].replace('Z','+00:00'))
    require(timestamp.utcoffset() is not None and timestamp.utcoffset().total_seconds()==0,'Artifact creation timestamp requires UTC')
    require(manifest['runtime']==runtime(),'Artifact runtime/dependencies are incompatible; use the pinned serving image')
    require(manifest['implementation_sha256']==bindings(),'Feature implementation/schema/preprocessing binding differs')
    schema=load_contract();expected={'version':SCHEMA_VERSION,'base_dimension':69,'base_names':list(FEATURE_NAMES),
        'dtypes':{f['name']:f['dtype'] for f in schema['features']}}
    require(manifest['schema']==expected,'Canonical schema/order/dtype mismatch')
    require(manifest['model']['features']=='F01','This inference interface requires full canonical F01 inputs')
    require(set(manifest['components'])=={'model.joblib','feature_schema.json'},'Required artifact components differ')
    for name in ('feature_schema.json','model.joblib'):
        path=directory/name;entry=manifest['components'][name]
        require(path.is_file(),'Required artifact component is missing: '+name)
        require(path.stat().st_size==entry['bytes'] and file_sha(path)==entry['sha256'],'Artifact component checksum/size mismatch: '+name)
    require(json.loads((directory/'feature_schema.json').read_text(encoding='utf-8'))==schema,'Bundled canonical schema differs')
    require(type(manifest['training']['rows']) is int and manifest['training']['rows']>0,'Invalid training row count')
    require(re.fullmatch('[0-9a-f]{64}',manifest['training']['source_sha256']) is not None,'Invalid source fingerprint')


def validate_fitted(bundle,manifest):
    require(type(bundle) is FittedInference and set(vars(bundle))=={'preprocessor','estimator'},'Bundle must contain only fitted preprocessing and estimator')
    pre,est=bundle.preprocessor,bundle.estimator
    require(type(pre) is ModelPreprocessor,'Unsupported fitted preprocessing class')
    check_is_fitted(pre);check_is_fitted(est)
    require(pre.model_id==manifest['model']['model_id'] and pre.variant=='F01','Fitted configuration mismatch')
    require(pre.policy_==POLICIES[pre.model_id]==manifest['preprocessing']['policy'],'Fitted preprocessing policy mismatch')
    require(class_path(pre)==manifest['preprocessing']['class_path'] and pre.preprocessing_version_==manifest['preprocessing']['version']==PREPROCESSING_VERSION,'Preprocessing version/class mismatch')
    require(tuple(pre.feature_names_in_)==FEATURE_NAMES and pre.n_features_in_==69,'Fitted base layout differs')
    require(pre.numeric_names_==NUMERIC and pre.categorical_names_==CATEGORICAL,'Numeric/categorical order differs')
    layout=pre.manifest();declared=manifest['preprocessing'];dimension=layout['output_dimension']
    require(fingerprint(layout)==declared['fitted_manifest_sha256'] and joblib.hash(pre)==declared['fitted_state_hash'],'Fitted preprocessing state mismatch')
    require(layout['output_names']==declared['transformed_names'] and dimension==declared['transformed_dimension'] and len(set(layout['output_names']))==dimension,'Transformed feature layout mismatch')
    require(layout['provenance']==declared['provenance'] and layout['output_dtype']==declared['output_dtype']=='float64_dense','Transformed provenance/dtype mismatch')
    require(class_path(est)==manifest['model']['class_path'] and class_path(est).startswith('sklearn.'),'Estimator class mismatch')
    require(json_value(est.get_params(deep=True))==manifest['model']['effective_parameters'],'Estimator effective configuration mismatch')
    require(estimator_state_hash(est)==manifest['estimator_state_hash'],'Fitted estimator state mismatch')
    require(est.n_features_in_==dimension,'Estimator input dimension differs')
    require(pre.scaler_ is None or int(pre.scaler_.n_samples_seen_)==manifest['training']['rows'],'Preprocessing is not fitted on declared full training rows')
    classes=np.asarray(est.classes_);positive=manifest['positive_class']
    require(classes.shape==(2,) and classes.dtype.kind!='b' and set(classes.tolist())=={0,1},'Binary fitted classes are invalid')
    require(classes.tolist()==positive['classes'] and positive['label']==1 and positive['index']==int(np.flatnonzero(classes==1)[0]) and positive['method']=='predict_proba','Positive-class mapping mismatch')
    # Interface probe only, never an eligibility fallback or a reported session score.
    state=joblib.hash(bundle);positive_class_scores(est,np.zeros((1,dimension),dtype=np.float64))
    require(joblib.hash(bundle)==state,'Startup interface probe mutated fitted state')


@dataclass(frozen=True)
class LoadedArtifact:
    inference: FittedInference
    manifest: dict
    def predict_canonical(self,frame):return self.inference.predict_canonical(frame)
    def score_outcome(self,outcome):return self.inference.score_outcome(outcome)


def load_artifact(model_dir='artifacts'):
    """Load once at startup from an explicitly trusted directory; never fit on failure."""
    directory=Path(model_dir)
    try:
        manifest=read_manifest(directory/'manifest.json');validate_before_load(directory,manifest)
        bundle=joblib.load(directory/'model.joblib');validate_fitted(bundle,manifest)
        return LoadedArtifact(bundle,manifest)
    except ArtifactLoadError:raise
    except Exception as error:
        raise ArtifactLoadError('Artifact startup validation failed; no repair or training fallback') from error
