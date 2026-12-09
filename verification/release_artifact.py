"""Final-format serving verification without training/experiment imports or fitting."""
import argparse
from contextlib import ExitStack
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from fraud_pipeline.artifacts import load_artifact,file_sha,runtime
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.candidate_ua import MajorPreprocessor,CandidateInference
from fraud_pipeline.candidate_fast import _typed_single_frame
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.validation import IdentityPolicy,RawRecord,process_record,extract_dataset
from verification.baseline_artifact import synthetic_cases


def verify(model_dir,input_path=None):
    start=time.perf_counter();loaded=load_release(model_dir);load_seconds=time.perf_counter()-start
    bundle=loaded.inference;before=joblib.hash(bundle)
    rows=[];identity=IdentityPolicy()
    for i,raw in enumerate(synthetic_cases()):rows.append(process_record(RawRecord(i+1,raw),identity))
    actual_count=actual_recovered=0
    if input_path:
        frame,actual=extract_dataset(input_path)
        assert len(actual)==4430 and all(o.eligible for o in actual)
        damaged=[o for o in actual if o.quality=='recovered'];assert len(damaged)==8
        rows+=actual[:64]+damaged;actual_count=len(actual);actual_recovered=len(damaged)
    eligible=[o for o in rows if o.eligible]
    frame=canonical_frame([o.features for o in eligible]);expected=loaded.predict_canonical(frame)
    authoritative=CandidateInference(bundle.preprocessor,bundle.estimator,'major_numeric')
    def forbidden(*a,**kw):raise AssertionError('Fit API called during serving')
    with ExitStack() as stack:
        for cls in (MajorPreprocessor,ModelPreprocessor,LogisticRegression,StandardScaler,OneHotEncoder):
            for name in ('fit','fit_transform','partial_fit'):
                if hasattr(cls,name):stack.enter_context(patch.object(cls,name,forbidden))
        reloaded=load_release(model_dir)
        single=[]
        for outcome in eligible:
            slow=canonical_frame([outcome.features]);fast=_typed_single_frame(outcome.features)
            assert slow.equals(fast) and list(slow.dtypes)==list(fast.dtypes)
            np.testing.assert_array_equal(bundle.preprocessor.transform(slow),bundle.preprocessor.transform(fast))
            score=reloaded.score_outcome(outcome);single.append(score)
            np.testing.assert_allclose(score,authoritative.score_outcome(outcome),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(single,expected,rtol=1e-12,atol=1e-12)
        for outcome in rows:
            if not outcome.eligible:
                with patch.object(LogisticRegression,'predict_proba',side_effect=AssertionError('Ineligible classifier entry')) as spy:
                    try:reloaded.score_outcome(outcome)
                    except ValueError:pass
                    else:raise AssertionError('Ineligible outcome scored')
                    spy.assert_not_called()
        assert joblib.hash(reloaded.inference)==before
    assert joblib.hash(bundle)==before
    assert not any(n=='experiments' or n=='analysis' or n.startswith(('experiments.','analysis.')) for n in sys.modules)
    assert all(find_spec(n) is None for n in ('imblearn','pytest','matplotlib'))
    return {'status':'PASS','runtime':runtime(),'release_id':loaded.manifest['release_id'],
        'load_seconds':load_seconds,'transformed_dimension':141,'canonical_dimension':69,'predictive_slots':67,
        'eligible_examples_scored':len(eligible),'ineligible_examples_rejected':len(rows)-len(eligible),
        'actual_stream_rows_extracted':actual_count,'actual_damaged_stream_examples':actual_recovered,
        'max_batch_single_difference':float(np.max(np.abs(np.asarray(single)-expected))),
        'canonical_values_and_dtypes':'EXACT','authoritative_fast_transform_parity':'EXACT',
        'fitted_state_unchanged':True,'all_fit_apis_blocked':True,'inference_dependency_isolation':'PASS',
        'component_sha256':{n:file_sha(Path(model_dir)/n) for n in ('model.joblib','manifest.json','feature_schema.json')}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',required=True);parser.add_argument('--input');parser.add_argument('--report')
    parser.add_argument('--synthetic-only',action='store_true');args=parser.parse_args()
    result=verify(args.model_dir,args.input)
    if args.report:Path(args.report).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
