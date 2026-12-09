"""Isolated experimental fold-bundle feasibility; no final artifact or promotion."""
import argparse
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from threadpoolctl import threadpool_limits
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.validation import process_record,RawRecord,IdentityPolicy


def forbidden(*args,**kwargs):raise AssertionError('Fitting forbidden in isolated candidate serving')


def run(registry_path,destination,candidates=None):
    destination.mkdir(exist_ok=False);registry=json.loads(registry_path.read_text());rows=[]
    for entry in registry:
        if candidates is not None and entry['candidate'] not in candidates:continue
        path=Path(entry['bundle']);assert file_sha(path)==entry['bundle_sha256']
        clock=time.perf_counter();bundle=joblib.load(path);load_seconds=time.perf_counter()-clock
        raw=json.loads(Path(entry['fixture']).read_text())
        outcomes=[process_record(RawRecord(i+1,r),IdentityPolicy()) for i,r in enumerate(raw)]
        assert all(bundle.eligible(o) for o in outcomes)
        frame=canonical_frame([o.features for o in outcomes]);expected=bundle.predict_canonical(frame)
        copy_path=destination/f"{entry['candidate']}-f{entry['fold']}.joblib"
        joblib.dump(bundle,copy_path,compress=3);clock=time.perf_counter();restored=joblib.load(copy_path);roundtrip_load=time.perf_counter()-clock
        np.testing.assert_allclose(restored.predict_canonical(frame),expected,atol=1e-12,rtol=1e-12)
        state=joblib.hash(restored);restored.score_outcome(outcomes[0])
        observations=[];single=[]
        for repetition in range(3):
            for index,record in enumerate(raw):
                clock=time.perf_counter()
                outcome=process_record(RawRecord(index+1,record),IdentityPolicy())
                score=restored.score_outcome(outcome)
                observations.append(time.perf_counter()-clock);single.append(score)
        np.testing.assert_allclose(np.asarray(single).reshape(3,-1),np.tile(expected,(3,1)),atol=1e-12,rtol=1e-12)
        assert joblib.hash(restored)==state
        assert np.isfinite(single).all() and ((np.asarray(single)>=0)&(np.asarray(single)<=1)).all()
        rows.append({'candidate':entry['candidate'],'fold':entry['fold'],'status':'PASS','records':len(raw),'timed_calls':len(observations),
            'bundle_bytes':path.stat().st_size,'load_seconds':load_seconds,'roundtrip_load_seconds':roundtrip_load,
            'mean_end_to_end_seconds':float(np.mean(observations)),'median_end_to_end_seconds':float(np.median(observations)),
            'p95_end_to_end_seconds':float(np.quantile(observations,.95)),
            'max_batch_single_absolute_difference':float(np.max(np.abs(np.asarray(single).reshape(3,-1)-expected))),
            'serialization_roundtrip':True,'fitted_state_unchanged':True,'encoded_dimension':len(bundle.preprocessor.get_feature_names_out())})
        print(json.dumps(rows[-1]),flush=True)
    assert not any(n.startswith(('experiments','analysis')) for n in sys.modules)
    assert all(importlib.util.find_spec(n) is None for n in ['imblearn','pytest','matplotlib'])
    return {'status':'PASS','rows':rows,'runtime':{n:version(n) for n in ['scikit-learn','numpy','pandas','joblib']},
        'inference_only_dependencies':True,'fitting_APIs_blocked':True,
        'protocol':'One warmup call; three repeats of 8 original held-out rows plus four singly corrupted equivalents per fold, same workload across configurations; single CPU/threads1',
        'timing_boundary':'Shared raw validation/extraction + canonical representation + fitted preprocessing + classifier score; excludes queue/logging/sink/load/imports',
        'limitations':'Experimental private fold bundles, not baseline loader-compatible final releases, final T08 closure, full runtime replay or SLA benchmark.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True);parser.add_argument('--private-output',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--candidate',action='append')
    args=parser.parse_args()
    with threadpool_limits(limits=1),patch.object(LogisticRegression,'fit',forbidden),patch.object(StandardScaler,'fit',forbidden),patch.object(OneHotEncoder,'fit',forbidden),patch.object(ModelPreprocessor,'fit',forbidden),patch.object(MajorPreprocessor,'fit',forbidden):
        result=run(args.registry,args.private_output,args.candidate)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
