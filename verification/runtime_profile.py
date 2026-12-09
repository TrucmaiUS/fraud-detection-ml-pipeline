"""Bounded component diagnosis, distinct from normal-runtime benchmarks."""
import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import time
import tempfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from fraud_pipeline.artifacts import load_artifact
from fraud_pipeline.inference import positive_class_scores
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.validation import read_csv,process_record,IdentityPolicy
from fraud_pipeline.streaming import ExtractionTimer
from fraud_pipeline.stream_metrics import Metrics,ObservedQueue,Envelope
from fraud_pipeline.stream_output import CsvSink,JsonLogger


def operational(input_path,model_dir):
    raw=next(read_csv(input_path));outcome=process_record(raw,IdentityPolicy())
    loaded=load_artifact(model_dir);score=loaded.score_outcome(outcome)
    metrics=Metrics();pending=ObservedQueue(64,metrics)
    with tempfile.TemporaryDirectory() as directory:
        sink=CsvSink(Path(directory)/'scores.csv')
        with (Path(directory)/'events.jsonl').open('w') as handle:
            logger=JsonLogger(handle)
            def queue_roundtrip():
                pending.put(Envelope(raw,time.perf_counter()));pending.get()
            def record_metrics():
                with metrics.lock:metrics.samples['inference'].add(.01)
            operations={'queue_put_get_same_thread':queue_roundtrip,'metrics_observation':record_metrics,
                'metrics_snapshot':metrics.snapshot,'JSONL_file_write_flush':lambda:logger.emit('progress',scored=1),
                'CSV_terminal_write_flush':lambda:sink.emit(outcome,score)}
            result={}
            for name,call in operations.items():
                samples=[]
                for _ in range(512):
                    clock=time.perf_counter();call();samples.append(time.perf_counter()-clock)
                result[name]={'calls':512,'mean_seconds':float(np.mean(samples)),'p95_seconds':float(np.quantile(samples,.95))}
        sink.close()
    return {'status':'PASS','components':result,'scope':'Isolated microdiagnosis, temporary local filesystem. Queue roundtrip excludes thread handoff/backpressure; logger file differs from stderr pipe; not actual replay latency or SLA.'}


def diagnose(input_path,model_dir,records=32,repetitions=3):
    raw=list(read_csv(input_path))[:records]
    loaded=load_artifact(model_dir);state=joblib.hash(loaded.inference)
    outcomes=[process_record(r,IdentityPolicy()) for r in raw]
    frames=[canonical_frame([o.features]) for o in outcomes]
    transformed=[loaded.inference.preprocessor.transform(f) for f in frames]
    rows=[]
    operations={
        'validation_extraction_no_profile':lambda i:process_record(raw[i],IdentityPolicy()),
        'validation_extraction_with_profile':lambda i:ExtractionTimer().process(process_record,raw[i],IdentityPolicy()),
        'typed_frame':lambda i:canonical_frame([outcomes[i].features]),
        'fitted_preprocessing':lambda i:loaded.inference.preprocessor.transform(frames[i]),
        'classifier_score_adapter':lambda i:positive_class_scores(loaded.inference.estimator,transformed[i]),
        'complete_unprofiled_inference':lambda i:loaded.score_outcome(process_record(raw[i],IdentityPolicy())),
    }
    # Warm all paths; alternate diagnostic order to reduce simple order effects.
    for call in operations.values():call(0)
    for repetition in range(repetitions):
        names=list(operations)
        if repetition%2:names.reverse()
        for name in names:
            values=[]
            for i in range(len(raw)):
                start=time.perf_counter();operations[name](i);values.append(time.perf_counter()-start)
            rows.append({'operation':name,'repetition':repetition+1,'calls':len(raw),
                'mean_seconds':float(np.mean(values)),'median_seconds':float(np.median(values)),'p95_seconds':float(np.quantile(values,.95))})
    profiler=cProfile.Profile();profiler.runcall(operations['complete_unprofiled_inference'],0)
    stats=pstats.Stats(profiler);top=[]
    for (filename,line,function),(primitive,total,self_time,cumulative,callers) in sorted(stats.stats.items(),key=lambda x:x[1][3],reverse=True)[:20]:
        top.append({'file':Path(filename).name,'function':function,'calls':total,'self_seconds':self_time,'cumulative_seconds':cumulative})
    assert joblib.hash(loaded.inference)==state
    start=time.perf_counter();n=sum(1 for _ in read_csv(input_path));csv_seconds=time.perf_counter()-start
    return {'status':'PASS','records_per_repetition':len(raw),'repetitions':repetitions,'rows':rows,
        'csv_read':{'rows':n,'seconds':csv_seconds},'intrusive_single_call_cprofile':top,
        'fitted_state_unchanged':True,'scope':'Single CPU, threads1; warm component diagnosis, not full application benchmark. cProfile separately intrusive.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--operational-only',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):result=operational(args.input,args.model_dir) if args.operational_only else diagnose(args.input,args.model_dir)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,sort_keys=True))
