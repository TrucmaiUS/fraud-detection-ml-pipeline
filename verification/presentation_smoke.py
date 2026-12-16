"""Synthetic A24 process workflow, output parity, reconstruction and signal verification."""
import argparse
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from fraud_pipeline.presentation import evidence_rows, finalized_row, high_neighbor, observation, support_rows, load_monitoring
from fraud_pipeline.terminal_risk import level, score
from fraud_pipeline.streaming import Config, run_pipeline


def object_at(path): return json.loads(path.read_text(encoding='utf-8'))


def run(model_dir,evidence):
    evidence.mkdir(parents=True,exist_ok=False)
    outputs=evidence/'sessions'
    def command(action,*options):
        return [sys.executable,'-m','fraud_pipeline.presentation',action,'--model-dir',str(model_dir),
                '--output-root',str(outputs),'--plain','--no-interact',*options]
    def invoke(name,cmd):
        with (evidence/(name+'.stdout')).open('wb') as stdout,(evidence/(name+'.stderr')).open('wb') as stderr:
            result=subprocess.run(cmd,stdout=stdout,stderr=stderr,timeout=90)
        return result.returncode
    assert invoke('synthetic',command('synthetic'))==0
    monitoring=next(outputs.glob('demo-*'))
    meta=object_at(monitoring/'presentation.json')
    summary=object_at(monitoring/'run/summary.json')
    assert meta['complete'] and meta['child_reaped'] and meta['child_exit']==3
    assert summary['counters']['finalized']==265 and summary['counters']['scored']==261
    risk=load_monitoring(monitoring,meta).core.risk
    with (monitoring/'run/scores.csv').open(newline='') as handle:
        primary=list(csv.DictReader(handle))
    genuine=[float(r['risk_score']) for r in primary if r['risk_score']]
    assert risk.scored==len(genuine)==summary['counters']['scored']
    observed=Counter(level(value) for value in genuine)
    assert all(risk.counts[band]==observed[band] for band in risk.counts)
    assert risk.maximum==max(genuine) and sum(risk.counts.values())==risk.scored
    assert 'FINAL RISK SUMMARY' in (evidence/'synthetic.stdout').read_text()
    assert score(risk.maximum,4) in (evidence/'synthetic.stdout').read_text()
    records=list(evidence_rows(monitoring))
    high=[r for r in records if r.get('novelty',{}).get('high')]
    recurring=[r for r in records if r.get('pattern',{}).get('recurring')]
    warnings=[r for r in records if r.get('monitor',{}).get('alerts')]
    assert (len(high),len(recurring),len(warnings))==(260,254,1)
    for row in records:
        assert finalized_row(monitoring,row)
        if row.get('novelty_diagnostic'):
            diagnostic=row['novelty_diagnostic']; novelty=row['novelty']
            assert math.isclose(sum(diagnostic['group_deviations'].values())/6,diagnostic['score'],rel_tol=1e-12,abs_tol=1e-12)
            assert novelty['percentile']==1-diagnostic['upper_tail_rank']
            assert novelty['high']==(diagnostic['upper_tail_rank']<=.01)
    baseline=run_pipeline(Config(input_path=monitoring/'synthetic.csv',model_dir=model_dir,run_dir=evidence/'default'),stderr=io.StringIO())
    assert baseline.exit_code==3
    assert (evidence/'default/scores.csv').read_bytes()==(monitoring/'run/scores.csv').read_bytes()
    assert observation(monitoring,high_neighbor(monitoring,0))==high[0]
    support=list(support_rows(monitoring)); assert any(r['pattern']['recurring'] for r in support)
    assert invoke('explain',command('explain','--synthetic'))==0
    explanations=[p for p in outputs.glob('demo-*') if (p/'explanations.json').exists()]
    assert len(explanations)==1
    document=object_at(explanations[0]/'explanations.json')
    assert document['model_loads']==1 and document['scored_selection_support']==7
    for row in document['records']:
        assert len(row['contributions'])==141 and len(row['groups'])==6
        total=sum(term['logit_contribution'] for term in row['contributions'])
        assert math.isclose(row['intercept']+total,row['logit'],rel_tol=1e-12,abs_tol=1e-12)
        assert row['reconstruction']['verified'] and row['reconstruction']['score_absolute_error']<=1e-12
    before=sorted(str(p) for p in outputs.rglob('*'))
    assert invoke('inspect',command('inspect'))==0
    assert before==sorted(str(p) for p in outputs.rglob('*'))
    for filename in ('synthetic.stdout','explain.stdout','inspect.stdout'):
        assert b'\x1b' not in (evidence/filename).read_bytes()
        assert (evidence/filename).read_bytes().isascii()
    # A paced synthetic source makes a real interruption deterministic. The worker
    # is never paused by presenter navigation; only the existing replay pacing is used.
    existing=set(outputs.glob('demo-*'))
    with (evidence/'interrupt.stdout').open('wb') as stdout,(evidence/'interrupt.stderr').open('wb') as stderr:
        child=subprocess.Popen(command('synthetic','--replay-rate','5'),stdout=stdout,stderr=stderr,start_new_session=True)
        deadline=time.monotonic()+45; interrupted=None
        while time.monotonic()<deadline and child.poll() is None:
            fresh=set(outputs.glob('demo-*'))-existing
            if fresh:
                interrupted=next(iter(fresh)); scores=interrupted/'run/scores.csv'
                if scores.exists() and scores.stat().st_size>100:
                    os.kill(child.pid,signal.SIGINT);break
            time.sleep(.05)
        assert child.wait(timeout=45)==130
    interrupted_meta=object_at(interrupted/'presentation.json')
    interrupted_summary=object_at(interrupted/'run/summary.json')
    assert interrupted_meta['signal_forwarded'] and interrupted_meta['child_reaped'] and not interrupted_meta['complete']
    assert interrupted_summary['counters']['unfinalized']==0 and not interrupted_summary['completion']['eof']
    result={'status':'PASS','source':'synthetic only','genuine_scores':summary['counters']['scored'],
        'high_novelty':len(high),'recurring':len(recurring),'warning_checks':len(warnings),
        'default_csv_byte_parity':True,'observation_to_primary_join':True,'novelty_group_mean_and_rank':True,
        'one_load_multi_explanation':True,'all_141_terms_and_exact_sum':True,'inspect_without_replay':True,
        'redirected_plain_ascii':True,'real_sigint_exit':130,'worker_reaped':True}
    result.update(risk_distribution_from_genuine_primary_scores=True,
                  final_risk_summary_retained=True,raw_primary_contract_and_bytes_unchanged=True)
    (evidence/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',required=True,type=Path);p.add_argument('--evidence',required=True,type=Path)
    args=p.parse_args();run(args.model_dir,args.evidence)
