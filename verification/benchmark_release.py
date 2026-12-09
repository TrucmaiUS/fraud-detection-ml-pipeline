"""One measured official CLI process, then independent reconciliation (not timed)."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time


def cgroup(name):
    path=Path('/sys/fs/cgroup')/name
    return path.read_text().strip() if path.is_file() else None


def cpu_microseconds():
    text=cgroup('cpu.stat')
    return int(dict(line.split() for line in text.splitlines())['usage_usec']) if text else None


def run(args):
    evidence=Path(args.evidence);evidence.mkdir(parents=True,exist_ok=False)
    run_dir=evidence/'run'
    command=[sys.executable,'-m','fraud_pipeline.streaming','--input',args.input,'--model-dir',args.model_dir,
        '--run-dir',str(run_dir),'--queue-capacity',str(args.queue_capacity),'--metric-sample-capacity','8192',
        '--expected-record-count',str(args.records)]
    if args.replay_rate:command+=['--replay-rate',str(args.replay_rate)]
    cpu_before=cpu_microseconds();wall=time.perf_counter()
    with (evidence/'stderr.jsonl').open('x') as stderr:
        completed=subprocess.run(command,stderr=stderr,stdout=subprocess.DEVNULL,timeout=args.timeout)
    wall=time.perf_counter()-wall;usage=resource.getrusage(resource.RUSAGE_CHILDREN);cpu_after=cpu_microseconds()
    peak=cgroup('memory.peak')
    assert completed.returncode==0,'Official CLI did not complete successfully'
    summary=json.loads((run_dir/'summary.json').read_text())
    measured={'status':'PASS','case':args.case,'records':args.records,
        'configuration':{'queue_capacity':args.queue_capacity,'replay_rate':args.replay_rate,'metric_sample_capacity':8192},
        'timing':summary['timing'],'latency':summary['latency'],'queue':summary['queue'],'producer':summary['producer'],
        'counters':summary['counters'],'completion':summary['completion'],
        'resources':{'cli_subprocess_wall_seconds_including_imports_startup_summary':wall,
            'child_user_cpu_seconds':usage.ru_utime,'child_system_cpu_seconds':usage.ru_stime,
            'child_max_rss_kib':usage.ru_maxrss,'container_memory_peak_bytes':int(peak) if peak else None,
            'container_cpu_seconds':(cpu_after-cpu_before)/1e6 if cpu_after is not None else None,
            'memory_boundary':'Fresh container cgroup peak before reconciliation; includes stdlib supervisor plus CLI child; child RSS is separate',
            'cpu_boundary':'cgroup usage delta during CLI subprocess including supervisor wait; child CPU reported separately'},
        'environment':{'platform':platform.platform(),'cpu_quota':cgroup('cpu.max'),
            'cpu_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown'),
            'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}},
        'artifact':{'release_id':summary['artifact']['release_id'],'load_calls':summary['artifact']['load_calls'],
            'fitted_state_unchanged':summary['artifact']['fitted_state_unchanged']}}
    # Import only AFTER resource snapshots. Reference evaluator is independent
    # of producer/worker/coordinator and uses original logical input ordering.
    from verification.replay_reference import reconcile
    measured['reconciliation']=reconcile(args.input,args.model_dir,run_dir)
    Path(args.report).write_text(json.dumps(measured,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'case':args.case,'status':'PASS','rows':args.records,
        'throughput':summary['timing']['throughput_scored_per_second'],
        'parity_max_delta':measured['reconciliation']['max_absolute_score_difference']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input','model-dir','evidence','report','case'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--records',type=int,default=4430);parser.add_argument('--queue-capacity',type=int,default=64)
    parser.add_argument('--replay-rate',type=float);parser.add_argument('--timeout',type=float,default=900)
    run(parser.parse_args())
