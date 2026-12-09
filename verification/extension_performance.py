"""Matched extension microbenchmarks and isolated actual-application measurements."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import joblib
import numpy as np
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.candidate_fast import _typed_single_frame
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.schema import validate_frame
from fraud_pipeline.validation import extract_dataset, read_csv, RawRecord, IdentityPolicy, process_record
from fraud_pipeline.release_artifacts import load_release
from verification.benchmark_release import cgroup, cpu_microseconds


def distribution(seconds):
    a=np.array(seconds)*1000
    return {'samples':len(a),'mean_ms':float(a.mean()),'p50_ms':float(np.median(a)),
            'p95_ms':float(np.quantile(a,.95)),'max_ms':float(a.max())}


def micro(args):
    loaded=load_release(args.model_dir);direct=DirectInference(loaded);state=joblib.hash(loaded.inference)
    frame,outcomes=extract_dataset(args.input);raw=[r.fields for r in read_csv(args.input)]
    selected=list(range(24))+[i for i,o in enumerate(outcomes) if o.quality=='recovered']
    selected=list(dict.fromkeys(selected));frames=[_typed_single_frame(outcomes[i].features) for i in selected]
    samples={n:[] for n in ['raw_original','raw_direct','typed_frame','schema_validation','original_transform','direct_transform','classifier_only','extraction_validation_identity']}
    for i in selected[:4]:loaded.score_outcome(outcomes[i]);direct.score_outcome(outcomes[i])
    # Three ABBA rounds; each path gets six passes with the same row order.
    for _ in range(3):
        for name,path in [('raw_original',loaded),('raw_direct',direct),('raw_direct',direct),('raw_original',loaded)]:
            for i in selected:
                clock=time.perf_counter();outcome=process_record(RawRecord(i+1,raw[i]),IdentityPolicy());score=path.score_outcome(outcome)
                samples[name].append(time.perf_counter()-clock)
                np.testing.assert_allclose(score,loaded.score_outcome(outcomes[i]),rtol=1e-12,atol=1e-12)
    for i,f in zip(selected,frames,strict=True):
        x=loaded.inference.preprocessor.transform(f)
        functions={
            'typed_frame':lambda:_typed_single_frame(outcomes[i].features),
            'schema_validation':lambda:validate_frame(f),
            'original_transform':lambda:loaded.inference.preprocessor.transform(f),
            'direct_transform':lambda:direct.transform(f),
            'classifier_only':lambda:loaded.inference.estimator.predict_proba(x),
            'extraction_validation_identity':lambda:process_record(RawRecord(i+1,raw[i]),IdentityPolicy())}
        for name,fn in functions.items():
            for _ in range(3):
                clock=time.perf_counter();fn();samples[name].append(time.perf_counter()-clock)
    assert state==joblib.hash(loaded.inference)
    result={'status':'PASS','workload':'24 original stream sessions plus all eight actual recovered sessions, deduplicated',
        'rows':len(selected),'order':'3 ABBA rounds; no intrusive profiler; CPU quota1/threads1',
        'boundary':'RawRecord validation/extraction/identity + canonical allocation + validating transform + classifier; process-local monotonic clock',
        'components':{n:distribution(v) for n,v in samples.items()},'fitted_state_unchanged':True,
        'prediction_parity':'rtol=atol=1e-12','source_sha256':file_sha(args.input),
        'environment':{'platform':platform.platform(),'cpu_quota':cgroup('cpu.max'),
            'threads':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}}}
    a=result['components']['raw_original']['p50_ms'];b=result['components']['raw_direct']['p50_ms']
    result['matched_median_reduction_fraction']=1-b/a
    result['predeclared_15pct_gate']=1-b/a>=.15
    Path(args.report).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'micro':'PASS','rows':len(selected),'original_p50_ms':a,'direct_p50_ms':b,'reduction':1-b/a}),flush=True)


def application(args):
    evidence=Path(args.evidence);evidence.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-m','fraud_pipeline.streaming' if args.mode=='original' else 'fraud_pipeline.extension_replay',
        '--input',args.input,'--model-dir',args.model_dir,'--run-dir',str(evidence/'run'),'--queue-capacity','64']
    if args.mode=='original':command+=['--metric-sample-capacity','8192','--expected-record-count',str(args.records)]
    else:
        command+=['--direct']
        if args.mode in ('all','monitor'):
            command+=['--sidecars','--trusted-profile',args.profile,'--profile-sha256',file_sha(args.profile)]
            if args.mode=='monitor':command+=['--no-explanations']
    cpu_before=cpu_microseconds();wall=time.perf_counter()
    with (evidence/'stderr.jsonl').open('x') as stderr:
        child=subprocess.run(command,stderr=stderr,stdout=subprocess.DEVNULL,timeout=1200)
    wall=time.perf_counter()-wall;usage=resource.getrusage(resource.RUSAGE_CHILDREN);cpu_after=cpu_microseconds()
    peak=cgroup('memory.peak');assert child.returncode==0
    summary=json.loads((evidence/'run/summary.json').read_text())
    result={'status':'PASS','mode':args.mode,'timing':summary['timing'],'latency':summary['latency'],
        'queue':summary['queue'],'counters':summary['counters'],'completion':summary['completion'],
        'resources':{'wall_seconds_with_imports_startup_summary':wall,'child_user_cpu_s':usage.ru_utime,
            'child_system_cpu_s':usage.ru_stime,'child_peak_rss_kib':usage.ru_maxrss,
            'container_memory_peak_bytes':int(peak) if peak else None,
            'container_cpu_s':(cpu_after-cpu_before)/1e6 if cpu_after is not None else None,
            'boundary':'Fresh container supervisor+child; sampled before independent reconciliation'},
        'environment':{'cpu_quota':cgroup('cpu.max'),'platform':platform.platform(),
            'threads':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}}}
    extension=evidence/'run/extensions_summary.json'
    if extension.exists():result['extensions']=json.loads(extension.read_text())
    if args.mode in ('all','monitor'):
        assert result['extensions']['failures']=={} and result['extensions']['rows']==args.records
        records=[json.loads(line) for line in (evidence/'run/extensions.jsonl').read_text().splitlines()]
        result['advisory_aggregates']={'high_novelty':sum(r.get('novelty',{}).get('high',False) for r in records),
            'low_risk_high_novelty':sum(r.get('novelty',{}).get('high',False) and r['novelty']['low_risk_relative_to_training_median'] for r in records),
            'recurring_records':sum(r.get('pattern',{}).get('recurring',False) for r in records),
            'monitor_checks':sum('monitor' in r for r in records),
            'monitor_warning_checks':sum(bool(r.get('monitor',{}).get('alerts')) for r in records),
            'novelty_driver_counts':dict(Counter(r['novelty']['driver'] for r in records if r.get('novelty',{}).get('high'))),
            'meaning':'Unlabelled stream distribution diagnostics, not predictive accuracy or threshold-selection evidence'}
    from verification.replay_reference import reconcile
    result['reconciliation']=reconcile(args.input,args.model_dir,evidence/'run')
    Path(args.report).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'mode':args.mode,'status':'PASS','rows':summary['counters']['scored'],
        'throughput':summary['timing']['throughput_scored_per_second'],
        'parity_max_delta':result['reconciliation']['max_absolute_score_difference']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--report',required=True)
    p.add_argument('--mode',choices=['micro','original','direct','all','monitor'],default='micro')
    p.add_argument('--evidence');p.add_argument('--profile');p.add_argument('--records',type=int,default=4430);args=p.parse_args()
    if args.mode=='micro':micro(args)
    else:application(args)
