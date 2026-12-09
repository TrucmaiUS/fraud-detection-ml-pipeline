"""Paired before/after timing for localized candidate validation delegation."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.validation import process_record,RawRecord,IdentityPolicy
from fraud_pipeline.artifacts import file_sha


def compare(registry,reference_module):
    spec=importlib.util.spec_from_file_location('_reference_candidate',reference_module)
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    before=reference.MajorPreprocessor.transform;after=MajorPreprocessor.transform
    rows=[]
    for entry in json.loads(registry.read_text()):
        if not entry['candidate'].startswith(('U01','U02')):continue
        bundle=joblib.load(entry['bundle']);raw=json.loads(Path(entry['fixture']).read_text())
        records=[process_record(RawRecord(i+1,r),IdentityPolicy()).features for i,r in enumerate(raw)]
        frame=canonical_frame(records)
        np.testing.assert_array_equal(before(bundle.preprocessor,frame),after(bundle.preprocessor,frame))
        state=joblib.hash(bundle);observations={'before':[],'after':[]};blocks=[]
        # ABBA balances first-order drift. Both paths run in the same process,
        # fitted bundle, CPU quota and raw workload with one warmup per block.
        for label,method in [('before',before),('after',after),('after',after),('before',before)]:
            with patch.object(MajorPreprocessor,'transform',method):
                bundle.score_outcome(process_record(RawRecord(1,raw[0]),IdentityPolicy()))
                samples=[]
                for index,record in enumerate(raw):
                    start=time.perf_counter();outcome=process_record(RawRecord(index+1,record),IdentityPolicy())
                    value=bundle.score_outcome(outcome);samples.append(time.perf_counter()-start)
                    assert np.isfinite(value) and 0<=value<=1
                observations[label].extend(samples);blocks.append({'path':label,'mean_seconds':float(np.mean(samples))})
        assert joblib.hash(bundle)==state
        old,new=np.mean(observations['before']),np.mean(observations['after'])
        rows.append({'candidate':entry['candidate'],'fold':entry['fold'],'status':'PASS','raw_records':len(raw),
            'timed_calls_per_path':len(observations['before']),'blocks':blocks,'before_mean_seconds':float(old),
            'after_mean_seconds':float(new),'fraction_reduced':float(1-new/old),'speedup':float(old/new),
            'exact_transformed_values_equal':True,'fitted_state_unchanged':True})
    return {'status':'PASS','rows':rows,'reference_module_sha256':file_sha(reference_module),
        'current_module_sha256':file_sha(Path(__file__).resolve().parents[1]/'src/fraud_pipeline/candidate_ua.py'),
        'protocol':'ABBA within-process blocks, one warmup per block, same raw fixtures/bundle/CPU1/threads1; raw extraction through score, no queue/sink',
        'change':'Candidate validates three UA fields; unchanged A9 base validates all66 non-UA fields once, with original joint constraints',
        'limits':'Small matched workload, shared host; not full streaming benchmark/SLA. Baseline/default runtime remains unchanged.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['registry','reference-module','report']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):result=compare(a.registry,a.reference_module)
    a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
