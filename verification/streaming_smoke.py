"""Bounded Phase 4 CLI integration evidence in the serving image; no fitting."""
import argparse
import csv
from importlib import util
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
from fraud_pipeline.artifacts import file_sha,runtime
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import STREAM_COLUMNS,canonical_frame
from verification.baseline_artifact import synthetic_cases

CHILD = '''
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from fraud_pipeline.preprocessing import ModelPreprocessor
def forbidden(*args,**kwargs):raise AssertionError("Fitting during serving")
for cls in [LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor]:cls.fit=forbidden
from fraud_pipeline.streaming import main
code=main(sys.argv[1:])
assert not any(m=="experiments" or m=="analysis" or m.startswith(("experiments.","analysis.")) for m in sys.modules)
raise SystemExit(code)
'''


def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n');writer.writerow(STREAM_COLUMNS)
        for row in rows:writer.writerow([row[n] for n in STREAM_COLUMNS])


def read_rows(path):
    with path.open(newline='',encoding='utf-8') as handle:return list(csv.DictReader(handle))


def run(args):
    root=Path(args.evidence_dir).resolve();repository=Path(__file__).resolve().parents[1]
    if root==repository or repository in root.parents:raise ValueError('Keep raw smoke evidence outside the public repository')
    root.mkdir(parents=True,exist_ok=False)
    for package in ['imblearn','pytest','matplotlib']:
        if util.find_spec(package) is not None:raise RuntimeError('Experiment/test dependency in serving image')
    cases=synthetic_cases();synthetic=root/'normal.csv';write_csv(synthetic,cases[:5])
    source=Path(args.input) if args.input else synthetic
    originals=read_rows(source);expected_recovered=args.expected_recovered if args.input else 4
    model=Path(args.model_dir);results=[]

    def command(path,directory,extra=()):return [sys.executable,'-c',CHILD,'--input',str(path),'--model-dir',str(model),
        '--run-dir',str(directory),'--queue-capacity','2','--metric-sample-capacity','1024',*extra]

    def invoke(name,path,expected_code,extra=(),model_override=False):
        directory=root/name;cmd=command(path,directory,extra)
        if model_override:cmd[cmd.index('--model-dir')+1]=str(root/'missing-model')
        with (root/(name+'.jsonl')).open('x') as log:
            completed=subprocess.run(cmd,stderr=log,stdout=subprocess.DEVNULL,timeout=30)
        if completed.returncode!=expected_code:raise AssertionError('Unexpected CLI exit in '+name)
        return directory

    normal=invoke('normal',source,0,('--expected-record-count',str(len(originals))))
    summary=json.loads((normal/'summary.json').read_text());rows=read_rows(normal/'scores.csv');c=summary['counters']
    assert list(rows[0])==['record_index','session_id','risk_score','status','issue_codes']
    assert len(rows)==len(originals)==c['received']==c['accepted']==c['scored']==c['finalized']
    assert c['recovered']==expected_recovered and c['failed']==c['received_not_accepted']==c['unfinalized']==0
    assert summary['completion']['eof'] and summary['completion']['complete'] and summary['artifact']['load_calls']==1
    assert summary['artifact']['fitted_state_unchanged']
    assert [r['session_id'] for r in rows]==[r['session_id'] for r in originals]
    assert [int(r['record_index']) for r in rows]==list(range(1,len(rows)+1))
    reference=load_release(model).predict_canonical(canonical_frame([extract_record(r) for r in originals]))
    scores=np.array([float(r['risk_score']) for r in rows]);np.testing.assert_allclose(scores,reference,rtol=1e-12,atol=1e-12)
    assert all(summary['invariants'].values())
    results.append({'case':'normal','status':'PASS','exit_code':0,'records':len(rows),'recovered':c['recovered'],'failed':0,
        'model_load_calls':1,'fitted_state_unchanged':True,'eof':True,'reference_batch_max_absolute_difference':float(np.max(np.abs(scores-reference)))})
    failed=root/'record-failures.csv';write_csv(failed,cases)
    directory=invoke('record-failures',failed,3,('--expected-record-count','9'))
    partial=json.loads((directory/'summary.json').read_text());assert partial['counters']['scored']==5 and partial['counters']['failed']==4
    assert all(not r['risk_score'] for r in read_rows(directory/'scores.csv') if r['status']=='failed')
    results.append({'case':'record_failures','status':'PASS','exit_code':3,'scored':5,'failed':4,'eof':True})
    invoke('invalid-config',synthetic,2,('--queue-capacity','0'))
    invoke('missing-artifact',synthetic,1,model_override=True)
    results.extend([{'case':'invalid_configuration','status':'PASS','exit_code':2}, {'case':'missing_artifact','status':'PASS','exit_code':1}])
    interrupt_input=root/'interrupt-input.csv';interrupt_rows=[]
    for index in range(20):
        row=cases[0].copy();row['session_id']=f'synthetic-interrupt-{index}';interrupt_rows.append(row)
    write_csv(interrupt_input,interrupt_rows);directory=root/'interrupted'
    with (root/'interrupted.jsonl').open('x') as log:
        process=subprocess.Popen(command(interrupt_input,directory,('--replay-rate','2','--expected-record-count','20')),stderr=log,stdout=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+12
            while time.monotonic()<deadline:
                path=directory/'scores.csv'
                if path.exists() and read_rows(path):break
                if process.poll() is not None:raise AssertionError('Process ended before controlled interrupt')
                time.sleep(.02)
            else:raise AssertionError('No flushed output before interrupt deadline')
            process.send_signal(signal.SIGINT);code=process.wait(timeout=12)
            assert code==130
        finally:
            if process.poll() is None:process.kill();process.wait(timeout=3)
    interrupted=json.loads((directory/'summary.json').read_text());assert not interrupted['completion']['eof']
    assert interrupted['counters']['accepted']==interrupted['counters']['finalized'] and all(interrupted['invariants'].values())
    results.append({'case':'SIGINT_before_EOF','status':'PASS','exit_code':130,'eof':False,
        'accepted':interrupted['counters']['accepted'],'finalized':interrupted['counters']['finalized']})
    for path in root.glob('*.jsonl'):
        for line in path.read_text().splitlines():
            event=json.loads(line);assert 'timestamp_utc' in event and 'event' in event
            assert 'sensor_payload' not in event and 'session_id' not in event
    output={'status':'PASS','runtime':runtime(),'cases':results,'fitting_APIs_blocked':True,'experiment_dependencies_absent':True,
        'artifact_model_sha256':file_sha(model/'model.joblib'),'normal_counters':c,'normal_timing':summary['timing'],
        'normal_queue':summary['queue'],'normal_latency':summary['latency'],
        'limits':'One bounded integration smoke, not a controlled benchmark, full4430 replay or comprehensive Phase5 verification'}
    Path(args.report).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Phase4 CLI smoke PASS: normal,record failures,startup/config rejection,SIGINT;zero fits;private outputs retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input');parser.add_argument('--expected-recovered',type=int,default=0)
    parser.add_argument('--evidence-dir',required=True);parser.add_argument('--model-dir',default='artifacts');parser.add_argument('--report',required=True)
    run(parser.parse_args())
