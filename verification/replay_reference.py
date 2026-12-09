"""Independent full replay reconciliation; never imports streaming orchestration."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.validation import extract_dataset


def reconcile(input_path, model_dir, run_dir):
    source_before=file_sha(input_path)
    components={p.name:file_sha(p) for p in Path(model_dir).iterdir() if p.is_file()}
    started=time.perf_counter()
    frame,outcomes=extract_dataset(input_path)
    loaded=load_release(model_dir);state=joblib.hash(loaded.inference)
    assert all(o.eligible for o in outcomes),'Reference input has ineligible rows; coverage needs explicit review'
    expected=loaded.predict_canonical(frame)
    with (Path(run_dir)/'scores.csv').open(newline='') as handle:
        reader=csv.DictReader(handle)
        assert reader.fieldnames==['record_index','session_id','risk_score','status','issue_codes']
        output=list(reader)
    assert len(output)==len(outcomes)
    actual=[]
    for row,outcome in zip(output,outcomes,strict=True):
        assert int(row['record_index'])==outcome.record_index
        assert row['session_id']==outcome.session_id
        assert row['status']==outcome.quality
        assert json.loads(row['issue_codes'])==list(outcome.issue_codes)
        actual.append(float(row['risk_score']))
    actual=np.array(actual)
    assert np.isfinite(actual).all() and ((actual>=0)&(actual<=1)).all()
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    summary=json.loads((Path(run_dir)/'summary.json').read_text())
    counts=Counter(o.quality for o in outcomes)
    required={'received':len(outcomes),'accepted':len(outcomes),'scores_computed':len(outcomes),
        'scored':len(outcomes),'clean':counts['clean'],'recovered':counts['recovered'],
        'failed':0,'finalized':len(outcomes),'unfinalized':0,'received_not_accepted':0}
    assert summary['counters']==required
    assert summary['exit_code']==0 and summary['completion']['complete'] and summary['completion']['eof']
    assert summary['queue']['pending']==0 and summary['artifact']['load_calls']==1
    assert summary['artifact']['fitted_state_unchanged'] and joblib.hash(loaded.inference)==state
    assert source_before==file_sha(input_path)
    assert components=={p.name:file_sha(p) for p in Path(model_dir).iterdir() if p.is_file()}
    return {'status':'PASS','method':'Independent offline production extraction + batch inference, no streaming import',
        'rows_observed':len(outcomes),'counters_independently_reconciled':required,
        'ordered_indices_identity_multiplicity_status_and_issue_codes':'PASS',
        'finite_range_and_genuine_reference_parity':'PASS','tolerance':{'rtol':1e-12,'atol':1e-12},
        'max_absolute_score_difference':float(np.max(np.abs(actual-expected))),
        'source_sha256':source_before,'artifact_components_sha256':components,
        'input_and_artifact_unchanged':True,'reference_fitted_state_unchanged':True,
        'issue_counts':dict(Counter(c for o in outcomes for c in o.issue_codes)),
        'observed_runtime':{'timing':summary['timing'],'latency':summary['latency'],'queue':summary['queue']},
        'reconciliation_seconds':time.perf_counter()-started,
        'limitation':'Unlabelled stream; no predictive accuracy evidence. One replay, not a benchmark matrix.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ['input','model-dir','run-dir','report']:parser.add_argument('--'+option,required=True,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):result=reconcile(args.input,args.model_dir,args.run_dir)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['observed_runtime']},sort_keys=True))
