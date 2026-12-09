"""Synthetic gated incremental output and real signal checks for the opt-in CLI."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.extension_replay import Advisory,AdvisorySink
from fraud_pipeline.streaming import Config,run_pipeline
from fraud_pipeline.validation import read_csv
from verification.baseline_artifact import synthetic_cases
from verification.streaming_smoke import write_csv,read_rows


def run(model_dir,report):
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);source=root/'input.csv';write_csv(source,synthetic_cases())
        release=threading.Event();flushed=threading.Event();eof=threading.Event();context={};observed=[]
        def loader(path):
            context['loaded']=DirectInference(load_release(path));context['advisory']=Advisory(context['loaded'])
            return context['loaded']
        def gated(path):
            iterator=read_csv(path)
            yield next(iterator)
            assert release.wait(8),'Producer gate not released'
            yield from iterator
            eof.set()
        class Sink(AdvisorySink):
            def emit(self,outcome,score):
                super().emit(outcome,score)
                if outcome.record_index==1:flushed.set()
        worker=threading.Thread(target=lambda:observed.append(run_pipeline(Config(input_path=source,
            model_dir=Path(model_dir),run_dir=root/'gated',queue_capacity=2),loader=loader,source_factory=gated,
            sink_factory=lambda p:Sink(p,context['advisory']))))
        worker.start()
        try:
            assert flushed.wait(8) and not eof.is_set()
            rows=read_rows(root/'gated/scores.csv');assert len(rows)==1 and rows[0]['risk_score']
        finally:release.set();worker.join(10)
        assert not worker.is_alive() and observed[0].exit_code==3
        assert observed[0].summary['counters']['finalized']==9 and all(observed[0].summary['invariants'].values())
        results.append({'case':'gated_sidecar_score_flushed_before_producer_EOF','status':'PASS','finalized':9,'exit_code':3})
        rows=[]
        for i in range(20):
            row=synthetic_cases()[0].copy();row['session_id']=f'synthetic-signal-{i}';rows.append(row)
        signal_input=root/'signals.csv';write_csv(signal_input,rows)
        for sig in (signal.SIGINT,signal.SIGTERM):
            destination=root/sig.name
            cmd=[sys.executable,'-m','fraud_pipeline.extension_replay','--input',str(signal_input),
                '--model-dir',model_dir,'--run-dir',str(destination),'--direct','--sidecars','--queue-capacity','2',
                '--replay-rate','2','--expected-record-count','20']
            with (root/(sig.name+'.stderr')).open('x') as stderr:
                child=subprocess.Popen(cmd,stderr=stderr,stdout=subprocess.DEVNULL)
                try:
                    deadline=time.monotonic()+12
                    while True:
                        path=destination/'scores.csv'
                        if path.exists() and read_rows(path):break
                        assert child.poll() is None and time.monotonic()<deadline,'No first flushed score'
                        time.sleep(.01) # Poll a concrete flush predicate, not a race timing guess.
                    child.send_signal(sig);code=child.wait(timeout=12)
                finally:
                    if child.poll() is None:child.kill();child.wait(timeout=3)
            summary=json.loads((destination/'summary.json').read_text())
            assert code==130 and not summary['completion']['eof'] and all(summary['invariants'].values())
            assert summary['counters']['accepted']==summary['counters']['finalized']
            assert summary['artifact']['fitted_state_unchanged']
            results.append({'case':sig.name+'_sidecars_healthy_drain','status':'PASS','exit_code':code,
                'accepted_equals_finalized':True,'fitted_state_unchanged':True})
    document={'status':'PASS','source':'Synthetic only, actual pinned serving artifact, no refit','cases':results}
    Path(report).write_text(json.dumps(document,indent=2)+'\n');print(json.dumps(document))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',required=True);p.add_argument('--report',required=True)
    args=p.parse_args();run(args.model_dir,args.report)
