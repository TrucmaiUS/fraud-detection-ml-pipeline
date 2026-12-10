"""Presentation style and synthesis figures from retained public aggregates only.

Historical report images are deliberately not overwritten. No fitting or data access.
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Accessible blue/orange/purple accents; labels and markers also encode comparisons.
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#626B73', '#E69F00']


def explanation_fixture(audit):
    """Invent one combination from public marginal summaries, without score-based selection."""
    from fraud_pipeline.schema import STRUCTURED_NUMERIC
    numeric = audit['train']['numeric']
    row = {name: format(numeric[name]['all']['quantiles']['0.5'], '.12g')
           for name in STRUCTURED_NUMERIC}
    # These source identities/time/category combinations are teaching choices;
    # marginal medians do not describe a jointly representative real session.
    payload = {sensor: {stat: numeric[f'sensor:{sensor}:{stat}']['all']['quantiles']['0.5']
                        for stat in ('mean', 'var', 'n')}
               for sensor in ('accel', 'gyro', 'grav', 'rot', 'mag')}
    major = int(numeric['ua_major']['all']['quantiles']['0.5'])
    row.update(session_id='synthetic-summary-example', account_id='synthetic-summary-account',
               event_ts='2026-10-05T12:00:00Z', sensor_payload=json.dumps(payload),
               granted_permissions='camera;loc.fine;net.state;wifi.state',
               client_ua=f'GCApp/{major}.0.0 (os_a; build=stable)',
               connection_type='wifi', os_family='os_a', app_build_channel='stable')
    return row


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
        'axes.labelsize': 10, 'axes.titleweight': 'bold',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.prop_cycle': plt.cycler(color=COLORS),
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'figure.dpi': 140, 'savefig.dpi': 240, 'savefig.bbox': 'tight',
        'legend.frameon': False, 'legend.fontsize': 9,
        'axes.axisbelow': True, 'grid.color': '#DDE2E6', 'grid.linewidth': .6,
        'svg.fonttype': 'none',
    })


def synthesis(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    read = lambda p: json.loads((root / p).read_text(encoding='utf-8'))
    destination = root / 'reports/presentation/figures'
    destination.mkdir(parents=True, exist_ok=True)
    style()

    def save(fig, name):
        for suffix in ('png', 'svg'):
            output = destination / f'{name}.{suffix}'
            fig.savefig(output, metadata={'Creator': 'Aggregate presentation'} if suffix == 'svg' else {'Software': 'Matplotlib'})
            if suffix == 'svg':
                output.write_text('\n'.join(line.rstrip() for line in output.read_text(encoding='utf-8').splitlines())+'\n', encoding='utf-8')
        plt.close(fig)

    audit = read('reports/phase1/audit.json')
    accounts = audit['accounts']
    positives = accounts['top_positive_account_counts_ranked'][:6]
    outside = accounts['outside_top6_positives']
    total_positive = sum(positives) + outside
    assert total_positive == 646 and sum(positives) == 583
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    axes[0].barh(['Normal', 'Suspicious'], [14722, total_positive], color=[COLORS[4], COLORS[1]])
    for y, value in enumerate([14722, total_positive]):
        axes[0].text(value+150, y, f'{value:,} ({value/15368:.1%})', va='center')
    axes[0].set(xlim=(0, 18500), xlabel='Labeled sessions', title='Rare positives: 4.2% of sessions')
    values = [sum(positives), outside]
    axes[1].barh(['Six dominant accounts', 'Other 48 positive accounts'], values, color=[COLORS[1], COLORS[0]])
    for y, value in enumerate(values):
        axes[1].text(value+8, y, f'{value:,} ({value/646:.1%})', va='center')
    axes[1].set(xlim=(0, 760), xlabel='Positive sessions', title='Concentration limits generalization')
    fig.suptitle('Observed training data: imbalance and account dependence', fontsize=14)
    save(fig, 'data_concentration')

    summary = read('reports/phase5/release/benchmark_summary.json')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    names = ['A12', 'U01']
    for i, key in enumerate(names):
        item = summary['models'][key]
        metric = item['throughput_scored_per_second'] if 'throughput_scored_per_second' in item else item['throughput']
        axes[0].bar(i, metric['mean'], yerr=metric['sample_sd'], capsize=4, color=COLORS[4 if i == 0 else 0], width=.55)
        axes[0].text(i, metric['mean']+metric['sample_sd']+.9, f"{metric['mean']:.2f}", ha='center')
    axes[0].set(xticks=range(2), xticklabels=['Full-version reference', 'Selected major-only fast path'],
                ylabel='Scored sessions / second', ylim=(0, 38), title='Matched full application, 3 runs each')
    u01 = summary['models']['U01']['latency']
    ms = [u01[x]['p95']['mean'] for x in ['inference', 'end_to_end_scored']]
    axes[1].barh(['Core inference', 'End-to-end including queueing'], ms, color=[COLORS[0], COLORS[1]])
    for y, value in enumerate(ms):
        axes[1].text(value+35, y, f'{value:,.2f} ms', va='center')
    axes[1].set(xlim=(0, 3150), xlabel='Mean of exact per-run P95 latency (ms)', title='Backpressure explains the latency gap')
    fig.suptitle('Retained controlled benchmark: 4,430 rows, CPU 1, queue 64, unthrottled', fontsize=13)
    fig.supxlabel('Single host; error bars = descriptive run SD, not CI. Throughput excludes startup/summary. No new benchmark.', fontsize=9)
    save(fig, 'serving_tradeoffs')
    return destination


if __name__ == '__main__':
    print(synthesis())
