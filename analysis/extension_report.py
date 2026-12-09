"""Render only reviewed aggregate extension evidence; never reads row predictions or IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):return json.loads(Path(path).read_text())
def write(path,document):Path(path).write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    study=read(Path(args.evidence)/'study01/aggregate.json')
    diagnostics=read(Path(args.evidence)/'diagnostics02/aggregate.json')
    micro=read(Path(args.evidence)/'micro-final.json')
    benchmark=[]
    for directory in ('bench','context-bench'):
        for path in sorted((Path(args.evidence)/directory).glob('*.json')):
            d=read(path)
            # Explicit allowlist: no CLI arguments, paths, stderr or individual rows.
            benchmark.append({'case':directory+'/'+path.stem,
                'revision':'context_reuse_final' if directory=='context-bench' else 'initial_prototype',
                'timing_interpretation':('Initial sidecars run after primary flush; worker/E2E values are diagnostic all-work spans, not C6 primary-flush proof'
                    if directory=='bench' and d['mode'] in ('all','monitor') else 'Worker/E2E end at the actual primary CSV flush; C6 preserved'),
                **{k:d[k] for k in (
                'mode','timing','latency','queue','counters','completion','resources','environment')},
                'advisory_aggregates':d.get('advisory_aggregates'),
                'extension_failure_counts':d.get('extensions',{}).get('failures'),
                'novelty_fitted_state_unchanged':d.get('extensions',{}).get('novelty_fitted_state_unchanged'),
                'monitor_reference_unchanged':d.get('extensions',{}).get('monitor_reference_unchanged'),
                'extension_seconds':d.get('extensions',{}).get('seconds'),
                'input_and_artifact_unchanged':d['reconciliation']['input_and_artifact_unchanged'],
                'reference_parity_max_difference':d['reconciliation']['max_absolute_score_difference'],
                'reconciliation_status':d['reconciliation']['status']})
    write(out/'study.json',study);write(out/'diagnostics.json',diagnostics)
    write(out/'microbenchmark.json',micro);write(out/'application.json',benchmark)
    methods=['robust_group_distance','isolation_forest'];labels=['Robust group distance','Isolation Forest']
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    x=np.arange(3)
    for method,label,offset in zip(methods,labels,[-.18,.18]):
        rr=[r for r in study['fold_results'] if r['method']==method]
        axes[0].bar(x+offset,[100*r['legitimate_alert_rate'] for r in rr],.36,label=label)
        scenarios=['numeric','sensor_missing','unknown_category','ua_rollout']
        rates=[100*np.mean([r['shifts'][s]['alert_rate'] for r in rr]) for s in scenarios]
        axes[1].bar(np.arange(4)+offset,rates,.36,label=label)
    axes[0].set(xticks=x,xticklabels=['Fold 1','Fold 2','Fold 3'],ylabel='Flagged legitimate sessions (%)',title='Unseen-account investigation burden')
    axes[1].set(xticks=np.arange(4),xticklabels=['Numeric','Sensor JSON','New category','UA rollout'],ylabel='Flagged shifted sessions (%)',title='Controlled raw-input shifts (three-fold mean)')
    for ax in axes:ax.legend();ax.grid(axis='y',alpha=.2)
    axes[1].set_ylim(0,122);axes[1].set_yticks([0,20,40,60,80,100])
    fig.suptitle('Reference novelty is not fraud detection — frozen account-disjoint development folds')
    fig.savefig(out/'novelty_diagnostics.png',dpi=160);plt.close(fig)
    cases=['bench/prefix-original','bench/prefix-direct','bench/prefix-all','context-bench/prefix-all']
    names=['Unchanged core','Direct prototype','Initial sidecars','Context-reuse sidecars']
    groups=[[r for r in benchmark if r['case'].startswith(c+'-')] for c in cases]
    if all(groups):
        values=[np.mean([r['timing']['throughput_scored_per_second'] for r in rr]) for rr in groups]
        lower=[mean-min(r['timing']['throughput_scored_per_second'] for r in rr) for mean,rr in zip(values,groups)]
        upper=[max(r['timing']['throughput_scored_per_second'] for r in rr)-mean for mean,rr in zip(values,groups)]
        fig,ax=plt.subplots(figsize=(9,4.4),layout='constrained');ax.barh(names,values,xerr=[lower,upper],capsize=4,color=['#61758a','#428d9d','#bd7662','#4a9171'])
        for i,(v,hi) in enumerate(zip(values,upper)):ax.text(v+hi+.2,i,f'{v:.2f}',va='center')
        ax.set(xlabel='Genuine scored sessions / processing second',title='Same 512-session prefix, CPU quota = 1\nMeans and min–max ranges of three runs; no confidence interval')
        ax.grid(axis='x',alpha=.2);ax.set_xlim(0,max(values)*1.15)
        fig.savefig(out/'application_cost.png',dpi=160);plt.close(fig)
    print('Aggregate extension evidence and figures rendered')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
