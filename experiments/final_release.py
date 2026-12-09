"""A15B: exactly one approved full-training U01/I00 refit, no stream learning."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from analysis.common import private_directory,write_json
from analysis.freeze import run as verify_frozen
from experiments.config import load_config,estimator_for
from experiments.stage_a import require,timed,hardware
from fraud_pipeline.artifacts import ROOT,file_sha,json_value,runtime
from fraud_pipeline.release_artifacts import build_manifest,load_release,release_schema
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.candidate_fast import FastCandidateInference
from fraud_pipeline.inference import FittedInference,positive_class_scores
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.validation import extract_dataset


def preflight(train,private_folds,config):
    require(config['approval']=='A15B' and (config['model_id'],config['imbalance'],config['features'],config['classifier_fits'])==('M02','I00','U01',1),'Only approved A15B U01 release may be refitted')
    require(runtime()==config['approved_runtime'],'Use approved runtime and exact pins')
    require(file_sha(train)==config['training_source_sha256'],'Original training fingerprint differs')
    for path,expected in config['accepted_bindings'].items():require(file_sha(ROOT/path)==expected,'Accepted feature/configuration/evaluation evidence changed')
    proof=verify_frozen(train,private_folds,ROOT/'configs/evaluation.v1.json',ROOT/'reports/phase1/evaluation_freeze.json',ROOT/'reports/phase1/splits.json',verify_only=True)
    require(proof['private_document_sha256']==config['frozen_document_sha256'] and proof['partition_set_sha256']==config['partition_set_sha256'],'Frozen S03 binding changed')
    return proof


def run(args):
    config=json.loads((ROOT/'configs/release.ua-major.v2.json').read_text());private=private_directory(args.evidence_dir)
    output=Path(args.model_dir);report=Path(args.report_dir);output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    require(not any((output/p).exists() for p in ['model.joblib','manifest.json','feature_schema.json']),'Refusing to overwrite a serving release')
    require(not (private/'fit_attempt.json').exists(),'One-fit journal already exists; no automatic retry/refit')
    trace={};started=time.perf_counter();proof=timed(trace,'preflight',lambda:preflight(args.train,args.frozen_private_dir,config))
    frame,outcomes=timed(trace,'production_extraction',lambda:extract_dataset(args.train,training=True))
    require(len(frame)==len(outcomes)==config['expected_rows'] and frame.index.tolist()==list(range(len(frame))),'Training row/index mapping differs')
    require(all(o.eligible and o.record_index==i+1 for i,o in enumerate(outcomes)),'Incomplete training eligibility or original row alignment')
    y=np.asarray([o.label for o in outcomes],dtype=np.int64)
    require({str(c):int((y==c).sum()) for c in (0,1)}==config['expected_labels'],'Original label support differs')
    frozen=json.loads((Path(args.frozen_private_dir)/'frozen/s03.v1.json').read_text())
    require([[o.session_id,o.account_id] for o in outcomes]==frozen['row_identity_private'],'Final training source identity/order differs from accepted evidence')
    estimator=estimator_for(load_config(ROOT/'configs/experiments.stage_a.v1.json'),'M02')
    require(json_value({'class':type(estimator).__name__,'parameters':estimator.get_params(deep=True)})==config['effective_estimator'],'Effective LR configuration differs')
    prepared={'approval':'A15B','created_utc_before_fit':datetime.now(timezone.utc).isoformat(),'configuration':config,
        'configuration_sha256':file_sha(ROOT/'configs/release.ua-major.v2.json'),'hardware':hardware(),
        'training_implementation_sha256':file_sha(Path(__file__)),'artifact_loader_sha256':file_sha(ROOT/'src/fraud_pipeline/artifacts.py')}
    write_json(private/'effective_config.json',prepared);write_json(report/'effective_config.json',prepared)
    pre=MajorPreprocessor('major_numeric')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        timed(trace,'full_training_preprocessing_fit',lambda:pre.fit(frame));state=joblib.hash(pre)
        matrix=timed(trace,'full_training_transform',lambda:pre.transform(frame))
        require(joblib.hash(pre)==state,'Training transform mutated fitted state')
        write_json(private/'fit_attempt.json',{'classifier_fits_started':1,'status':'RUNNING','configuration_sha256':prepared['configuration_sha256']})
        try:timed(trace,'single_classifier_fit',lambda:estimator.fit(matrix,y))
        except Exception:
            write_json(private/'fit_attempt.json',{'classifier_fits_started':1,'status':'FAILED','configuration_sha256':prepared['configuration_sha256']});raise
    joblib.dump(FastCandidateInference(pre,estimator),private/'fitted_checkpoint.joblib',compress=3)
    warning_rows=[{'category':w.category.__name__,'message':str(w.message)} for w in captured]
    write_json(private/'fit_attempt.json',{'classifier_fits_started':1,'status':'FITTED','warnings':warning_rows})
    require(not any(issubclass(w.category,ConvergenceWarning) for w in captured),'Final estimator did not converge; no changed-setting retry')
    require(estimator.n_features_in_==matrix.shape[1]==len(pre.get_feature_names_out()),'Fitted input dimensions differ')
    require(matrix.shape==(15368,141),'Approved final transformed dimensions differ')
    bundle=FastCandidateInference(pre,estimator);state=joblib.hash(bundle)
    scores=timed(trace,'full_training_score_invariants_only',lambda:positive_class_scores(estimator,matrix))
    require(joblib.hash(bundle)==state,'Scoring mutated final fitted state')
    np.save(private/'training_scores.npy',scores)
    write_json(private/'fit_checkpoint.json',{'classifier_fits':1,'status':'FITTED','timings':trace['timings'],
        'warnings':warning_rows,'n_iter':estimator.n_iter_.tolist(),'canonical_shape':list(frame.shape),'transformed_shape':list(matrix.shape)})
    schema_path=output/'feature_schema.json';schema_path.write_text(json.dumps(release_schema(),indent=2)+'\n')
    timed(trace,'serialize_final_model',lambda:joblib.dump(bundle,output/'model.joblib',compress=3))
    metadata={'source_sha256':config['training_source_sha256'],'rows':len(frame),'labels':config['expected_labels'],
        'procedure':'One fresh full-training classifier fit; I00 original distribution; no stream input',
        'classifier_fits':1,'configuration_sha256':prepared['configuration_sha256'],
        'accepted_development_partition_sha256':proof['partition_set_sha256']}
    manifest=build_manifest(bundle,output,metadata,datetime.now(timezone.utc).isoformat())
    write_json(output/'manifest.json',manifest)
    loaded=timed(trace,'startup_load_validation',lambda:load_release(output))
    after=timed(trace,'post_load_full_training_parity',lambda:loaded.predict_canonical(frame))
    np.testing.assert_allclose(after,scores,rtol=1e-12,atol=1e-12)
    require(joblib.hash(bundle)==state,'Serialization verification mutated original fitted state')
    result={'status':'PASS','approval':'A15B','classifier_fits':1,'eligible_training_rows':len(frame),'canonical_shape':list(frame.shape),
        'transformed_shape':list(matrix.shape),'classes':estimator.classes_.tolist(),'positive_class_index':manifest['positive_class']['index'],
        'n_iter':estimator.n_iter_.tolist(),'warnings':warning_rows,'all_training_scores_finite_in_unit_interval':True,
        'pre_post_load_max_absolute_score_difference':float(np.max(np.abs(after-scores))),
        'fitted_state_unchanged':True,'component_sha256':{p:file_sha(output/p) for p in ['model.joblib','manifest.json','feature_schema.json']},
        'component_bytes':{p:(output/p).stat().st_size for p in ['model.joblib','manifest.json','feature_schema.json']},
        'timings':trace['timings'],'total_wall_seconds':time.perf_counter()-started,
        'in_sample_predictive_metrics':'NOT REPORTED; scores verify invariants/parity only','phase4':'NOT RUN'}
    write_json(report/'refit.json',result);write_json(private/'refit.json',result)
    write_json(private/'fit_attempt.json',{'classifier_fits_started':1,'status':'COMPLETE','model_sha256':file_sha(output/'model.joblib')})
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['train','frozen-private-dir','evidence-dir']:parser.add_argument('--'+name,required=True)
    parser.add_argument('--model-dir',default='artifacts/releases/ua-major-i00-v1');parser.add_argument('--report-dir',default='reports/phase5/release')
    with threadpool_limits(limits=1):run(parser.parse_args())
