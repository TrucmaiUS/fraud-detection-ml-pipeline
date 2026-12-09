"""Bounded actual-serving fault and real signal checks, with private outputs."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import csv
import io
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from unittest.mock import patch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from fraud_pipeline import streaming
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.stream_output import CsvSink
from fraud_pipeline.validation import read_csv
from verification.baseline_artifact import synthetic_cases
from verification.streaming_smoke import CHILD,write_csv,read_rows


def accounting(result):
    s=result.summary;c=s['counters']
    assert c['scored']==c['clean']+c['recovered']
    assert c['finalized']==c['scored']+c['failed']
    assert c['received_not_accepted']==c['received']-c['accepted']
    assert c['unfinalized']==c['accepted']-c['finalized']
    assert not any(t.name in ('inference-worker','csv-producer') for t in threading.enumerate())


def run(args):
    root=Path(args.evidence);root.mkdir(parents=True,exist_ok=False)
    source=root/'input.csv';model=Path(args.model_dir)
    rows=[]
    for i in range(40):
        row=synthetic_cases()[0].copy();row['session_id']=f'synthetic-reliability-{i}';rows.append(row)
    write_csv(source,rows)
    hashes={n:file_sha(model/n) for n in ('model.joblib','manifest.json','feature_schema.json')};source_sha=file_sha(source)
    results=[]
    def record(name,value,code,phase=None):
        assert value.exit_code==code,(name,value.summary)
        accounting(value)
        if phase:assert value.summary['root_error']['phase']==phase
        results.append({'case':name,'status':'PASS','exit_code':code,'counters':value.summary['counters'],
            'root_error':value.summary['root_error'],'thread_cleanup':True})

    def forbidden(*a,**k):raise AssertionError('Fit API during serving')
    with ExitStack() as stack:
        for cls in (MajorPreprocessor,ModelPreprocessor,LogisticRegression,StandardScaler,OneHotEncoder):
            for name in ('fit','fit_transform','partial_fit'):
                if hasattr(cls,name):stack.enter_context(patch.object(cls,name,forbidden))
        for fault in ('producer','validation','inference','invalid_score','write','flush','close','summary'):
            config=streaming.Config(source,model,root/'outputs',run_dir=root/fault,queue_capacity=1,expected_record_count=40)
            def broken_source(path):
                yield next(read_csv(path));raise OSError('Synthetic producer failure')
            def broken_processor(*a):raise RuntimeError('Synthetic implementation invariant failure')
            class Proxy:
                def __init__(self,handle):self.handle=handle
                def write(self,value):
                    if fault=='write':raise OSError('Synthetic filesystem write failure')
                    return self.handle.write(value)
                def flush(self):
                    if fault=='flush':raise OSError('Synthetic filesystem flush failure')
                    return self.handle.flush()
                def close(self):return self.handle.close()
            class Sink(CsvSink):
                def __init__(self,path):
                    super().__init__(path);self.handle=Proxy(self.handle);self.writer=csv.writer(self.handle)
                def close(self):
                    super().close()
                    if fault=='close':raise OSError('Synthetic filesystem close failure')
            with ExitStack() as faults:
                if fault=='summary':faults.enter_context(patch.object(streaming,'write_summary',side_effect=OSError('Synthetic summary failure')))
                if fault in ('inference','invalid_score'):
                    from fraud_pipeline.artifacts import LoadedArtifact
                    injected={'side_effect':RuntimeError('Synthetic model failure')} if fault=='inference' else {'return_value':float('nan')}
                    faults.enter_context(patch.object(LoadedArtifact,'score_outcome',**injected))
                value=streaming.run_pipeline(config,stderr=io.StringIO(),
                    source_factory=broken_source if fault=='producer' else None,
                    processor=broken_processor if fault=='validation' else None,sink_factory=Sink)
            record(fault,value,1,{'producer':'input','validation':'validation','inference':'inference','invalid_score':'inference',
                'write':'output','flush':'output','close':'output_close','summary':'summary'}[fault])
        for fault in ('missing','corrupt','unsupported'):
            target=root/('artifact-'+fault);target.mkdir()
            if fault!='missing':
                for n in hashes:shutil.copyfile(model/n,target/n)
                if fault=='corrupt':(target/'model.joblib').write_bytes(b'corrupt')
                else:
                    m=json.loads((target/'manifest.json').read_text());m['artifact_format_version']='99.0.0'
                    (target/'manifest.json').write_text(json.dumps(m))
            value=streaming.run_pipeline(streaming.Config(source,target,root/'outputs',run_dir=root/('startup-'+fault)),stderr=io.StringIO())
            assert value.exit_code==1 and value.summary['counters']['accepted']==0 and value.run_dir is None
            results.append({'case':'startup_'+fault,'status':'PASS','exit_code':1,'accepted':0})

    # Signals are sent only after observing a genuinely flushed row. Polling is
    # an OS-process observation, not probabilistic concurrency-race induction.
    child=CHILD.replace('for cls in [LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor]:',
        'from fraud_pipeline.candidate_ua import MajorPreprocessor\nfor cls in [LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor,MajorPreprocessor]:')
    for sig in (signal.SIGINT,signal.SIGTERM):
        directory=root/sig.name
        command=[sys.executable,'-c',child,'--input',str(source),'--model-dir',str(model),
            '--run-dir',str(directory),'--queue-capacity','1','--replay-rate','5','--expected-record-count','40']
        with (root/(sig.name+'.jsonl')).open('x') as log:
            process=subprocess.Popen(command,stderr=log,stdout=subprocess.DEVNULL)
            try:
                deadline=time.monotonic()+12
                while time.monotonic()<deadline:
                    output=directory/'scores.csv'
                    if output.exists() and read_rows(output):break
                    assert process.poll() is None
                    time.sleep(.01)
                else:raise AssertionError('No incremental output before signal deadline')
                process.send_signal(sig);assert process.wait(timeout=12)==130
            finally:
                if process.poll() is None:process.kill();process.wait(timeout=3)
        summary=json.loads((directory/'summary.json').read_text());c=summary['counters']
        assert c['accepted']==c['finalized'] and c['unfinalized']==0 and not summary['completion']['eof']
        assert len(read_rows(directory/'scores.csv'))==c['finalized'] and all(summary['invariants'].values())
        results.append({'case':sig.name,'status':'PASS','exit_code':130,'healthy_drain':True,'counters':c})
    assert hashes=={n:file_sha(model/n) for n in hashes} and source_sha==file_sha(source)
    report={'status':'PASS','cases':results,'fit_apis_blocked':True,'input_artifact_unchanged':True,
        'limits':'Filesystem faults injected at real sink interfaces; no claim of destructive disk-full testing. Native calls/external IO remain cooperatively cancellable only.'}
    Path(args.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model-dir','evidence','report'):p.add_argument('--'+n,required=True)
    run(p.parse_args())
