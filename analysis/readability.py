"""Readable notebook figures, derived from retained aggregates or executed fixtures.

This module only presents values. It never trains, changes evidence or accesses raw data.
"""
import matplotlib.pyplot as plt
import textwrap
import sys
import numpy as np
from matplotlib.container import BarContainer
from analysis.presentation import COLORS, style

BLUE, ORANGE, GREEN, PURPLE, GRAY, GOLD = COLORS
LABEL_AUDIT = []


def number(value, kind='metric'):
    if kind == 'count': return f'{value:,.0f}'
    if kind == 'percent': return f'{value:.1%}'
    if kind == 'delta': return f'{value:+.4f}'
    if kind == 'ms': return f'{value:,.2f}' if abs(value) < 1000 else f'{value:,.1f}'
    if kind == 'scientific': return f'{value:.2e}'
    return f'{value:.4f}'


def label(ax, x, y, value, text=None, *, offset=(0, 5), ha='center', va='bottom', color='#222222', size=10):
    assert np.isfinite(value), 'Only finite retained values can be annotated'
    text = number(value) if text is None else text
    result = ax.annotate(text, (x, y), xytext=offset, textcoords='offset points',
                         ha=ha, va=va, fontsize=size, color=color, clip_on=False)
    result.set_gid('verified-numerical-label')
    frame=sys._getframe(1)
    while frame.f_code.co_name in ('bars','grouped') and frame.f_back is not None:frame=frame.f_back
    LABEL_AUDIT.append({'value': float(value), 'display': text,'context':frame.f_code.co_name})
    return result


def bars(ax, container, kind='metric', *, horizontal=False, size=10, padding=5, texts=None):
    assert isinstance(container, BarContainer)
    for i, rect in enumerate(container):
        value = rect.get_width() if horizontal else rect.get_height()
        text = texts[i] if texts is not None else number(value, kind)
        if horizontal:
            label(ax, rect.get_x()+value, rect.get_y()+rect.get_height()/2, value, text,
                  offset=(padding if value >= 0 else -padding, 0),
                  ha='left' if value >= 0 else 'right', va='center', size=size)
        else:
            label(ax, rect.get_x()+rect.get_width()/2, rect.get_y()+value, value, text,
                  offset=(0, padding if value >= 0 else -padding),
                  va='bottom' if value >= 0 else 'top', size=size)


def finish(fig, title=None, note=None):
    if title: fig.suptitle(textwrap.fill(title,84), fontsize=14, fontweight='bold')
    if note: fig.supxlabel(textwrap.fill(note,145), fontsize=9, color='#444444')
    fig.tight_layout(pad=1.2)
    plt.show()
    plt.close(fig)


def grouped(ax, names, columns, *, kind='metric', colors=None, width=.72, horizontal=False):
    """Labeled grouped bars. Categories/legend order also identify series without color."""
    series = list(columns)
    positions = np.arange(len(names))
    for i, key in enumerate(series):
        loc = positions+(i-(len(series)-1)/2)*width/len(series)
        fn = ax.barh if horizontal else ax.bar
        kwargs = {'height' if horizontal else 'width': width/len(series)}
        container = fn(loc, columns[key], label=key, color=(colors or [GRAY, BLUE])[i], **kwargs)
        bars(ax, container, kind, horizontal=horizontal, size=9)
    if horizontal: ax.set_yticks(positions, names)
    else: ax.set_xticks(positions, names)
    return ax


MODEL_NAMES = {'M01': 'Dummy prior', 'M02': 'Logistic Regression', 'M03': 'Random Forest',
               'M04': 'HistGradientBoosting', 'M08': 'MLP'}
UA_NAMES = {'F01-I00': 'Full UA version\n(reference)', 'F05-I00': 'No UA predictors',
            'U01-I00': 'Numeric UA major\n(selected)', 'U02-I00': 'One-hot UA major'}


def fold_composition(data):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    grouped(ax, [f'Fold {int(v)}' for v in data.fold],
            {'Training accounts': data.train_accounts, 'Validation accounts': data.validation_accounts}, kind='count', colors=[GRAY, BLUE])
    ax.set(ylabel='Accounts', ylim=(0, max(data.train_accounts)*1.3))
    ax.legend(loc='upper right', ncols=2)
    finish(fig, 'No account appears in both sides of a development fold',
           'Frozen account-disjoint 3-fold CV; account counts do not imply equal session or class counts.')


def family_comparison(data):
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    y = np.arange(len(data)); values = data.AP.to_numpy(); sd = data.AP_SD.to_numpy()
    ax.errorbar(values, y, xerr=sd, fmt='none', ecolor=GRAY, capsize=4)
    for i, (v, s, name) in enumerate(zip(values, sd, data.model)):
        ax.scatter(v, i, marker='D' if name=='Logistic Regression' else 'o',
                   s=75 if name=='Logistic Regression' else 40, color=BLUE if name=='Logistic Regression' else GRAY, zorder=3)
        label(ax, v, i, v, f'{v:.4f}', offset=(0, 8), ha='center', va='bottom')
    ax.set(yticks=y, yticklabels=data.model, xlim=(0, 1.12), xlabel='Average Precision (AP)');ax.invert_yaxis()
    finish(fig, 'A linear classifier was competitive in the fixed family screen',
           'Mean of 3 account-disjoint development folds; horizontal bars = descriptive fold SD, not CI. Full-UA inputs.')


def class_treatments(data):
    names = {'I00':'Original distribution', 'I01':'Balanced class weights',
             'I02':'Random oversampling', 'I03':'Random undersampling'}
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 7.0), sharex=True)
    for ax, family in zip(axes, ['M02','M04']):
        subset = data[data.configuration.str.startswith(family)].copy()
        y = np.arange(len(subset)); values=subset.paired_AP_change.to_numpy()
        container=ax.barh(y, values, color=[GREEN if v>0 else ORANGE if v<0 else GRAY for v in values],height=.62)
        bars(ax,container,'delta',horizontal=True)
        ax.axvline(0,color=GRAY,lw=1)
        ax.set(yticks=y,yticklabels=[names[n.split('-')[1]] for n in subset.configuration],
               xlim=(-.086,.018),xlabel='Mean paired change in AP',title=MODEL_NAMES[family]);ax.invert_yaxis()
    gain=float(data.loc[data.configuration.eq('M02-I02'),'paired_AP_change'].iloc[0])
    finish(fig, f'Most class treatments reduced AP; LR oversampling gained only {gain:+.4f}',
           'Same original validation rows in 3 frozen folds. Signed AP differences, not percentage changes or confidence intervals.')


def ua_comparison(data):
    keys=list(UA_NAMES);d=data.set_index('candidate').loc[keys]
    fig,ax=plt.subplots(figsize=(9.4,4.7));x=np.arange(4)
    ax.errorbar(x,d.AP,yerr=d.AP_SD,fmt='none',ecolor=GRAY,capsize=5,zorder=1)
    for i,(key,row) in enumerate(d.iterrows()):
        ax.scatter(i,row.AP,marker='*' if key=='U01-I00' else 'o',s=150 if key=='U01-I00' else 45,
                   color=BLUE if key=='U01-I00' else GRAY,zorder=3)
        label(ax,i,row.AP,row.AP,f'{row.AP:.4f}',offset=(10,0),ha='left',va='center',color=BLUE if key=='U01-I00' else '#222222')
    delta=d.loc['U01-I00','AP']-d.loc['F05-I00','AP']
    ax.text(.03,.08,f'Selected minus no UA: {delta:+.5f} AP',transform=ax.transAxes,fontsize=10,
            bbox={'facecolor':'#EDF5FA','edgecolor':'none','pad':7})
    ax.set(xticks=x,xticklabels=list(UA_NAMES.values()),ylabel='Mean Average Precision',ylim=(.82,1.005),xlim=(-.3,3.55))
    finish(fig,'Major-only UA led retained grouped CV, narrowly ahead of removing UA',
           'Points = means of 3 development folds; vertical bars = descriptive fold SD, not statistical confidence intervals.')


def tempered_weights(data):
    d=data.set_index('candidate').loc[['F01-I00','U01-I00','U01-W15T']]
    fig,ax=plt.subplots(figsize=(9,4.3))
    container=ax.bar(range(3),d.AP,color=[GRAY,BLUE,ORANGE],width=.58);bars(ax,container)
    delta=d.loc['U01-W15T','AP']-d.loc['U01-I00','AP']
    ax.set(xticks=range(3),xticklabels=['Full UA reference','Major-only, unweighted\n(selected)','Major-only, tempered\npositive-account weights'],ylim=(0,1.06),ylabel='Mean development-fold AP')
    finish(fig,'Redistributing positive-account weight reduced overall AP',
           f'Tempered minus unweighted major-only: {delta:+.4f} AP. Lower concentration did not imply better generalization.')


def corruption_comparison(data):
    keys=['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']
    names=['Blank UTC timestamp','Truncated sensor JSON','Malformed handshake','Malformed retry count']
    d=data.pivot(index='scenario',columns='candidate',values='AP').loc[keys]
    fig,ax=plt.subplots(figsize=(10.2,5.5))
    grouped(ax,names,{'Full-UA reference':d['F01-I00'],'Major-only selected':d['U01-I00']},horizontal=True)
    ax.set(xlim=(0,1.15),xlabel='Mean fold Average Precision');ax.set_ylim(len(d)-.05,-.7);ax.legend(loc='lower left',ncols=2)
    for i in range(len(d)):
        delta=d.iloc[i]['U01-I00']-d.iloc[i]['F01-I00']
        label(ax,1.01,i,delta,f'Δ {delta:+.4f}',offset=(0,0),ha='left',va='center',size=9)
    finish(fig,'The selected model ranked higher in all four tested corruption scenarios',
           'Same fitted fold models; one raw-input corruption at a time. This does not cover all corruptions or prove calibrated scores.')


def outcomes(counts):
    fig,ax=plt.subplots(figsize=(8.4,4));values=[counts.get(k,0) for k in ['clean','recovered','failed']]
    container=ax.bar(['Clean: genuine score','Recovered: genuine score','Failed: empty score'],values,color=[BLUE,ORANGE,GRAY],width=.55)
    bars(ax,container,'count');ax.set(ylim=(0,max(values)+1.3),ylabel='Synthetic terminal records')
    finish(fig,'A damaged record can score; an ineligible record must remain unscored',
           'Executed fictional nine-record replay. Quality outcomes are not fraud labels.')


def source_states(examples):
    """Read executed extractor outcomes; show why NaN alone cannot decide eligibility."""
    from matplotlib.patches import FancyBboxPatch
    assert len(examples) == 4
    fig, ax = plt.subplots(figsize=(12, 5.3))
    ax.set(xlim=(0, 12), ylim=(-.7, 5.3)); ax.axis('off')
    columns=[(.1, 2.1, 'Synthetic input'), (2.45, 2.3, 'Extracted value / state'),
             (5.0, 2.8, 'Whole-record decision'), (8.1, 3.65, 'Next step')]
    for x, width, heading in columns:
        ax.text(x+width/2, 4.85, heading, ha='center', va='center', fontweight='bold', fontsize=11)
    for i, row in enumerate(examples):
        y=3.7-i*1.05
        value=row['extracted value']
        text='NaN' if np.isnan(value) else f'{value:g}'
        # Eligibility comes from process_record, never from the displayed number.
        eligible=row['eligible']; color=BLUE if eligible else ORANGE
        raw=row['raw input'] if row['raw input'] else '(blank)'
        entries=[row['case']+'\n'+row['source field']+' = '+raw, text+'\n'+row['source state'],
                 ('Eligible\nOther valid information' if i in (1, 2) else 'Eligible\nObserved information')
                 if eligible else 'Ineligible\nNo substantive information',
                 'Reuse training-fitted preprocessing\nthen score' if eligible else 'Stop before imputation\nNo classifier call']
        for (x,width,_),entry in zip(columns,entries):
            ax.add_patch(FancyBboxPatch((x,y-.36),width,.72,boxstyle='round,pad=.03',
                                       facecolor='#F4F7F9',edgecolor=color,linewidth=1))
            ax.text(x+width/2,y,entry,ha='center',va='center',fontsize=9.5,linespacing=1.5)
        for left,right in zip(columns,columns[1:]):
            ax.annotate('',(right[0]-.04,y),(left[0]+left[1]+.04,y),arrowprops={'arrowstyle':'->','color':GRAY})
    finish(fig,'The same NaN can mean an expected gap or damage; eligibility uses the whole record',
           'Executed synthetic extractor/eligibility outcomes. Arrows explain processing order, not measured timings. Imputation never creates eligibility.')


def incremental_delivery(visible_rows, producer_eof, final_scored):
    """Explain the existing gated witness without inventing measured timestamps."""
    from matplotlib.patches import FancyBboxPatch
    assert visible_rows == 1 and not producer_eof and final_scored == 2
    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    ax.set(xlim=(-1.6, 5.1), ylim=(-.85, 3.2)); ax.axis('off')
    for y,name in [(2,'Producer'),(1,'Worker'),(0,'CSV / observer')]:
        ax.hlines(y,-.1,4.9,color='#D6DEE3',lw=1,zorder=0)
        ax.text(-.62,y,name,ha='right',va='center',fontsize=10)
    events=[(0,2,'1. First record\naccepted',BLUE),
            (1,2,'2. Gate closed\nCannot reach EOF',ORANGE),
            (2,1,'3. Compute\nfirst score',BLUE),
            (3,0,'4. Read one\nflushed score',BLUE),
            (4,2,'5. Release gate\nProducer finishes',GRAY)]
    for x,y,text,color in events:
        ax.add_patch(FancyBboxPatch((x-.43,y-.32),.86,.64,boxstyle='round,pad=.025',
                                   facecolor='white',edgecolor=color,linewidth=1.5))
        ax.text(x,y,text,ha='center',va='center',fontsize=9)
    for (x,y,_,_),(xx,yy,_,_) in zip(events,events[1:]):
        ax.annotate('',(xx-.45,yy),(x+.45,y),arrowprops={'arrowstyle':'->','color':GRAY})
    ax.text(2.35,2.65,'Gate stays closed until the first CSV row is observed',ha='center',fontsize=10,color=ORANGE)
    ax.text(2.35,-.65,f'Executed witness: {visible_rows} visible row; producer EOF = {producer_eof}; {final_scored} final scores',
            ha='center',fontsize=11,fontweight='bold')
    finish(fig,'A visible score before the producer can finish demonstrates incremental output',
           'Illustrative event positions, not measured durations. The table and assertions come from the executed gated-producer experiment.')


def component_diagnosis(components):
    keys=['validation_extraction_no_profile','validation_extraction_with_profile','typed_frame','fitted_preprocessing','classifier_score_adapter']
    names=['Validate + extract (no profiler)','Validate + extract (with profiler)','Build typed frame','Fitted preprocessing','Classifier score adapter']
    values=components.loc[keys,'mean_seconds'].to_numpy()*1000
    fig,ax=plt.subplots(figsize=(9.8,4.5));container=ax.barh(names,values,color=[GRAY,GRAY,BLUE,BLUE,GRAY],height=.62)
    bars(ax,container,'ms',horizontal=True);ax.invert_yaxis();ax.set(xlim=(0,max(values)*1.20),xlabel='Retained mean time per call (ms)')
    finish(fig,'Data preparation dominated the classifier, so optimization targeted overhead',
           '32 records × 3 repetitions, CPU 1. Separate operation boundaries can overlap; do not sum them into application latency.')


def optimization(data):
    fig,ax=plt.subplots(figsize=(9.2,4.3));y=np.arange(len(data))
    ax.hlines(y,data.after_ms,data.before_ms,color='#BFC8CF',lw=3)
    ax.scatter(data.before_ms,y,color=GRAY,marker='o',label='Before',s=45)
    ax.scatter(data.after_ms,y,color=BLUE,marker='D',label='After',s=50)
    for i,row in data.iterrows():
        label(ax,row.before_ms,i,row.before_ms,f'{row.before_ms:.2f}',offset=(7,0),ha='left',va='center')
        label(ax,row.after_ms,i,row.after_ms,f'{row.after_ms:.2f}',offset=(-7,0),ha='right',va='center')
    names=[('Numeric major' if row.candidate=='U01-I00' else 'One-hot major')+f' · fold {int(row.fold)}' for _,row in data.iterrows()]
    ax.set(yticks=y,yticklabels=names,xlim=(0,float(data.before_ms.max())*1.18),xlabel='Raw-to-score mean latency (ms)',ylim=(len(data)+.3,-.6))
    ax.legend(ncols=2,loc='lower left')
    finish(fig,'Removing redundant validation reduced latency without changing transforms',
           'Matched retained before/after measurements; values are warm diagnostic means, not full-stream timings.')


def throughput(table,ratio):
    d=table.set_index('release').loc[['A12','U01']]
    fig,ax=plt.subplots(figsize=(8.5,4.3));values=d.scored_per_second.to_numpy();sd=d.throughput_SD.to_numpy()
    container=ax.bar(['Full-UA reference','Major-only fast path\n(selected)'],values,yerr=sd,capsize=5,color=[GRAY,BLUE],width=.55)
    for rect,value,error in zip(container,values,sd):label(ax,rect.get_x()+rect.get_width()/2,value+error,value,f'{value:.3f}',offset=(0,7))
    ax.set(ylim=(0,max(values+sd)*1.3),ylabel='Scored sessions / s')
    finish(fig,f'The selected full application processed {ratio:.3f}× as many sessions per second',
           '4,430 rows, CPU 1, queue 64, unthrottled; 3 runs/release. Error bars = descriptive run SD, not CI. Startup excluded.')


def latency_comparison(data):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.7))
    for ax,boundary,title in zip(axes,['inference','end_to_end_scored'],['Core inference','End-to-end, including queueing']):
        d=data[data.boundary==boundary].set_index('release').loc[['A12','U01']]
        grouped(ax,['Full-UA\nreference','Major-only\nselected'],{'P50':d.P50_ms,'P95':d.P95_ms},kind='ms',colors=[GRAY,BLUE])
        ax.set(title=title,ylabel='Milliseconds',ylim=(0,float(d[['P50_ms','P95_ms']].to_numpy().max())*1.28));ax.legend(ncols=2,loc='upper right')
    finish(fig,'Faster scoring reduced backlog, but end-to-end latency still includes waiting',
           'Mean of exact per-run quantiles across 3 runs. The two panels use different labeled y scales; no production SLA.')


def queue_sensitivity(data):
    fig,ax=plt.subplots(figsize=(9,4.3))
    container=ax.bar(['Queue 1\nunthrottled','Queue 256\nunthrottled','Queue 64\npaced at 20/s'],data.E2E_P95_ms,color=[BLUE,ORANGE,GRAY],width=.55)
    bars(ax,container,'ms');ax.set(ylim=(0,float(data.E2E_P95_ms.max())*1.22),ylabel='End-to-end P95 latency (ms)')
    finish(fig,'A larger buffer stored more waiting work instead of increasing service capacity',
           'Retained 128-row sensitivity demonstrations, not a new default search or full-stream benchmark.')


def novelty_shifts(table):
    order=['numeric','sensor_missing','unknown_category','ua_rollout']
    fig,ax=plt.subplots(figsize=(10.6,4.6));d=table.loc[order]
    grouped(ax,['Handshake ×3\nretry +5','Truncated\nsensor JSON','Unseen transport\ncategory','Hypothetical\nUA rollout'],
            {'Robust group distance':d['robust_group_distance'],'Isolation Forest':d['isolation_forest']},colors=[BLUE,GRAY])
    ax.axhline(.5,color=ORANGE,ls='--',lw=1,label='Chance ranking (0.5)');ax.set(ylim=(0,1.24),yticks=np.linspace(0,1,6),ylabel='Mean fold shift-membership AUC');ax.legend(ncols=3,loc='upper center',fontsize=9)
    finish(fig,'Both novelty methods separated numeric shifts poorly from unchanged inputs',
           'Controlled raw-input perturbations on grouped development folds. This AUC measures shift membership, not fraud detection.')


def monitoring_warnings(monitor,heldout):
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.6))
    names={'reference_resample':'Reference resample','numeric_shift':'Numeric shift','missing_shift':'Missingness shift','unknown_category':'Unseen category'}
    container=axes[0].barh([names[v] for v in monitor.scenario],monitor.warning_checks,color=[GRAY,BLUE,BLUE,BLUE],height=.6)
    bars(axes[0],container,'count',horizontal=True,texts=[f'{int(a)} / {int(b)} checks' for a,b in zip(monitor.warning_checks,monitor.checks)])
    axes[0].set(xlim=(0,9),xlabel='Checks emitting warnings',title='Controlled reference comparisons');axes[0].invert_yaxis()
    container=axes[1].bar([f'Fold {int(v)}' for v in heldout.fold],heldout.warning_checks,color=ORANGE,width=.55)
    bars(axes[1],container,'count',texts=[f'{int(a)} / {int(b)} checks' for a,b in zip(heldout.warning_checks,heldout.checks)])
    axes[1].set(ylim=(0,6),ylabel='Checks emitting warnings',title='Legitimate unseen-account observations')
    finish(fig,'Warnings caught controlled shifts but also occurred on legitimate account changes',
           'Observed warning checks, not independent Bernoulli trials, calibrated false-alert rates or proof of concept drift.')


def exact_groups(groups):
    groups=groups.sort_values();names=[n.replace('_',' ') for n in groups.index]
    fig,ax=plt.subplots(figsize=(10,4.6));container=ax.barh(names,groups,color=[ORANGE if v<0 else BLUE for v in groups],height=.62)
    bars(ax,container,horizontal=True,texts=[f'{v:+.4f}' for v in groups]);ax.axvline(0,color=GRAY,lw=1)
    lower=min(0.,float(groups.min()));upper=max(0.,float(groups.max()))
    margin=max((upper-lower)*.2,.2)
    ax.set(xlim=(lower-margin,upper+margin),xlabel='Signed contribution to positive-class logit')
    finish(fig,'Signed source contributions explain this synthetic model score',
           'Exact source sums over all 141 transformed terms; intercept is separate. Logit contributions are not percentage-point changes or causes.')
