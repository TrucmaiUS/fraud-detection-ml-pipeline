"""Notebook EDA views from existing public summaries; historical PNGs stay untouched."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from analysis.common import NUMERIC
from analysis.tables import feature_highlights
from analysis.readability import BLUE, ORANGE, GRAY, bars, label, finish

UNITS={'handshake_ms':'Milliseconds','scan_duration_ms':'Milliseconds','session_duration_s':'Seconds',
       'retry_count':'Count','visible_network_count':'Count','process_count':'Count','hour_of_day':'Hour',
       'sensor_consistency':'Consistency (source scale)','battery_level':'Battery level (source scale)',
       'storage_free_ratio':'Ratio','ram_used_ratio':'Ratio','step_ratio':'Ratio'}


def friendly(name):
    return {'handshake_ms':'Handshake duration', 'sensor_consistency':'Sensor consistency',
            'retry_count':'Retry count', 'step_ratio':'Step ratio', 'session_duration_s':'Session duration',
            'scan_duration_ms':'Scan duration','visible_network_count':'Visible networks',
            'battery_level':'Battery level','storage_free_ratio':'Storage free ratio',
            'ram_used_ratio':'RAM used ratio','process_count':'Process count','hour_of_day':'Structured hour',
            'sensor_count':'Sensor count','permission_count':'Permission count','ua_major':'UA major',
            'utc_hour':'UTC hour'}.get(name,name.replace('_',' '))


def structured_distributions(audit):
    # Three readable pages replace one tall 15-panel report thumbnail.
    for start in range(0,len(NUMERIC),5):
        fig,axes=plt.subplots(3,2,figsize=(11,9.6));axes=axes.ravel()
        for name,ax in zip(NUMERIC[start:start+5],axes):
            h=audit['histograms'][name]
            for cls,color,kind in [(0,BLUE,'Normal'),(1,ORANGE,'Suspicious')]:
                counts=np.asarray(h[f'label{cls}']);summary=audit['train']['numeric'][name]['by_class'][str(cls)]
                assert int(counts.sum())==summary['finite']
                median=summary['quantiles']['0.5']
                ax.stairs(counts/counts.sum(),h['edges'],color=color,lw=1.5,
                          label=f'{kind}: median '+(f'{median:.2f}' if name.endswith(('_ms','_s')) else f'{median:.4g}')+f'; n={summary["finite"]:,}')
                ax.axvline(median,color=color,lw=1,ls='--' if cls else ':',alpha=.8)
            ax.set(title=friendly(name),xlabel=UNITS.get(name,'Source value; units unspecified'),ylabel='Fraction within class / bin')
            ax.legend(loc='upper right',fontsize=8.5,frameon=True,facecolor='white',edgecolor='none',framealpha=.96)
            ax.set_ylim(0,ax.get_ylim()[1]*1.30)
        axes[5].axis('off')
        axes[5].text(.02,.9,'Read each class on its own denominator.\n\nDashed/dotted lines mark exact retained medians.\nMissing values are excluded from n.\nTails are not automatically invalid.\n\nAssociation is descriptive; account grouping\nis needed before claiming generalization.',transform=axes[5].transAxes,va='top',fontsize=10,linespacing=1.6)
        finish(fig,f'Class-conditional distributions: fields {start+1}–{start+5} of {len(NUMERIC)}',
               'Observed training aggregates; common bins span the full finite training range. No raw sessions or classifier fits.')


def relationships(audit):
    names=list(NUMERIC)+['sensor_count','permission_count','ua_major','utc_hour']
    matrix=pd.DataFrame(audit['train']['spearman']).loc[names,names]
    fig,ax=plt.subplots(figsize=(11.5,10));im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r')
    for i in range(len(names)):
        for j in range(len(names)):
            value=matrix.iloc[i,j]
            if i!=j and np.isfinite(value) and abs(value)>=.30:
                ax.text(j,i,f'{value:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(value)>.65 else '#222222')
    ax.set_xticks(range(len(names)),[friendly(n) for n in names],rotation=50,ha='right',fontsize=9)
    ax.set_yticks(range(len(names)),[friendly(n) for n in names],fontsize=9)
    fig.colorbar(im,ax=ax,label='Spearman rank correlation (−1 to +1)',shrink=.75)
    finish(fig,'Correlated measurements can overlap without being interchangeable',
           'Observed training, pairwise finite values. Only off-diagonal |rho| ≥ 0.30 is printed to keep 19×19 cells readable; no significance claims.')


def raw_coverage(audit):
    fig,axes=plt.subplots(1,2,figsize=(12,7.4))
    for prefix,ax,title in [('sensor_present:',axes[0],'Recognized sensor reported'),('permission:',axes[1],'Permission present')]:
        names=sorted(n for n in audit['train']['categorical'] if n.startswith(prefix));y=np.arange(len(names))
        for cls,shift,color,kind in [(0,-.18,BLUE,'Normal'),(1,.18,ORANGE,'Suspicious')]:
            values=[]
            for name in names:
                by=audit['train']['categorical'][name]['by_class'];key='positive' if cls else 'negative'
                values.append(sum(v[key] for k,v in by.items() if float(k)==1)/sum(v[key] for v in by.values()))
            container=ax.barh(y+shift,values,height=.32,color=color,label=kind);bars(ax,container,'percent',horizontal=True,size=8.5)
        ax.set(yticks=y,yticklabels=[n.removeprefix(prefix) for n in names],xlim=(0,.86),xlabel='Share of sessions within each class',title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.invert_yaxis();ax.legend(loc='lower right')
    finish(fig,'Sensor and permission coverage differ by label, but absence is not a fraud rule',
           'Observed training; each bar divides by its own class support (14,722 normal / 646 suspicious), not all sessions.')


def cooccurrence(audit):
    for key,prefix,title in [('sensor_cooccurrence','sensor_present:','sensor pairs'),('permission_cooccurrence','permission:','permission pairs')]:
        matrix=pd.DataFrame(audit['train'][key]['jaccard']).sort_index().sort_index(axis=1)
        names=[n.removeprefix(prefix) for n in matrix.index]
        fig,ax=plt.subplots(figsize=(8.6,7.4));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                v=matrix.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if v>.55 else '#222222')
        ax.set_xticks(range(len(names)),names,rotation=45,ha='right');ax.set_yticks(range(len(names)),names)
        fig.colorbar(im,ax=ax,label='Jaccard: joint presence / presence in either',shrink=.8)
        finish(fig,f'Co-occurrence of {title} is partial, not evidence of duplicate features',
               'Observed training presence sets. Diagonal = 1 by definition; values do not measure model importance or causality.')


def temporal(audit):
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.7))
    for dataset,color,linestyle in [('train',BLUE,'-'),('stream',ORANGE,'--')]:
        data=audit[dataset]['temporal']
        for key,ax,title in [('utc_hour',axes[0],'UTC hour from event time'),('hour_of_day',axes[1],'Independent structured hour'),('offset',axes[2],'Structured minus UTC, modulo 24')]:
            counts=data['offset_modulo24_counts'] if key=='offset' else data[key]['counts']
            pairs=sorted((float(k),v) for k,v in counts.items() if k!='<missing>')
            x=np.array([k for k,v in pairs]);values=np.array([v for k,v in pairs],float);values/=values.sum()
            ax.plot(x,values,color=color,ls=linestyle,label='Training' if dataset=='train' else 'Unlabeled stream')
            i=int(np.argmax(values));ax.scatter(x[i],values[i],color=color,s=25,marker='o' if dataset=='train' else 'D')
            text=label(ax,x[i],values[i],values[i],f'{values[i]:.1%} @ {x[i]:.0f}h',
                       offset=(0,9 if dataset=='train' else -14),va='bottom' if dataset=='train' else 'top',size=8.5)
            text.set_bbox({'facecolor':'white','alpha':.9,'edgecolor':'none','pad':1})
            ax.set(title=title,xlabel='Hour / offset (hours)',ylabel='Session share',xticks=range(0,24,6));ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.margins(y=.27)
    axes[0].legend(loc='lower right',fontsize=8)
    finish(fig,'The two hour fields have different distributions, so neither overwrites the other',
           'Observed training/stream aggregates; peak labels are descriptive. No timezone correction or spoofing mechanism is inferred.')


def account_dependence(audit):
    counts=audit['accounts']['top_positive_account_counts_ranked'][:6]+[audit['accounts']['outside_top6_positives']]
    fig,axes=plt.subplots(1,2,figsize=(12,5.3));x=np.arange(7)
    container=axes[0].bar(x,counts,color=[ORANGE]*6+[BLUE],width=.65)
    bars(axes[0],container,'count',texts=[f'{v}\n{v/sum(counts):.1%}' for v in counts],size=9)
    axes[0].set(xticks=x,xticklabels=[f'Rank {i}' for i in range(1,7)]+['Other\n134 accounts'],ylim=(0,max(counts)*1.4),ylabel='Positive sessions',title='Six accounts contain 90.25% of positives')
    names=['handshake_ms','sensor_consistency','noise_a','noise_b','noise_c','ua_major']
    values=[audit['train']['dependence'][n]['between_account_variance_fraction'] for n in names]
    container=axes[1].barh([friendly(n) for n in names],values,color=BLUE,height=.62)
    bars(axes[1],container,'percent',horizontal=True);axes[1].set(xlim=(0,1.25),xlabel='Between-account share of observed variance',title='UA major is constant within every account',xticks=[0,.25,.5,.75,1]);axes[1].xaxis.set_major_formatter(PercentFormatter(1));axes[1].invert_yaxis()
    finish(fig,'Account concentration makes session count overstate the diversity of positive evidence',
           'Observed training: 646 positives across 54 positive-containing accounts; anonymous ranks only. Variance shares do not prove leakage.')


def train_stream(audit):
    fig,axes=plt.subplots(2,2,figsize=(11,7.4))
    for name,ax in zip(['noise_a','sensor_consistency','handshake_ms','process_count'],axes.ravel()):
        h=audit['histograms'][name]
        for dataset,color,kind in [('train',BLUE,'Training'),('stream',ORANGE,'Unlabeled stream')]:
            s=audit[dataset]['numeric'][name]['all'];counts=np.array(h[dataset],float);n=s['finite'];median=s['quantiles']['0.5']
            ax.stairs(counts/n,h['edges'],color=color,lw=1.5,label=f'{kind}: median '+(f'{median:.2f}' if name.endswith(('_ms','_s')) else f'{median:.4g}')+f'; n={n:,}')
            ax.axvline(median,color=color,ls='--',lw=1)
        ax.set(title=friendly(name),xlabel=UNITS.get(name,'Source units unspecified'),ylabel='Fraction per bin');ax.set_ylim(0,ax.get_ylim()[1]*1.25);ax.legend(fontsize=8.5,loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=.96)
    finish(fig,'Different account populations also have different input distributions',
           'Observed, unlabeled stream versus training; training-range bins, out-of-range tails remain in the JSON. No hidden-label accuracy or drift cause.')


def highlights(audit):
    d=feature_highlights(audit);y=np.arange(len(d));rho=d['Spearman rho (all train)'].to_numpy();share=d['Between-account variance share'].to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
    c=axes[0].barh(y,rho,color=[ORANGE if v<0 else BLUE for v in rho],height=.62);bars(axes[0],c,horizontal=True,texts=[f'{v:+.3f}' for v in rho])
    axes[0].axvline(0,color=GRAY,lw=1);axes[0].set(yticks=y,yticklabels=[friendly(n) for n in d.index],xlim=(-.46,.46),xlabel='Marginal Spearman correlation with label');axes[0].invert_yaxis()
    c=axes[1].barh(y,share,color=GRAY,height=.62);bars(axes[1],c,'percent',horizontal=True)
    axes[1].set(xlim=(0,1.24),xlabel='Between-account share of observed variance',xticks=[0,.25,.5,.75,1]);axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,'Marginal label association and account dependence answer different questions',
           'Illustrative retained feature subset. Neither panel is model importance, incremental contribution, a feature-selection rule or causality.')


def split_composition(audit,splits):
    from matplotlib.patches import FancyBboxPatch
    records=splits['candidates']
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.3))
    for ax,title,allocation in [
        (axes[0],'Split sessions independently',[['A','B','C','D'],['A','B','C','D']]),
        (axes[1],'Keep each account together',[['A','A','B','B'],['C','C','D','D']])]:
        ax.set(xlim=(-.3,4.2),ylim=(-.7,2.9));ax.axis('off');ax.set_title(title,fontsize=12)
        for y,name,tiles in [(1.7,'Training',allocation[0]),(.5,'Validation',allocation[1])]:
            ax.text(-.15,y+.48,name,fontsize=10,fontweight='bold')
            for i,account in enumerate(tiles):
                # Letters denote invented accounts, not labels or private IDs.
                ax.add_patch(FancyBboxPatch((i,y-.23),.75,.46,boxstyle='round,pad=.03',
                                           facecolor='#EDF5FA',edgecolor=BLUE))
                ax.text(i+.375,y,account,ha='center',va='center',fontsize=12)
        overlap=bool(set(allocation[0]) & set(allocation[1]))
        ax.text(1.8,-.35,'Same accounts on both sides' if overlap else 'Validation accounts are unfamiliar',
                ha='center',color=ORANGE if overlap else BLUE,fontsize=10)
    total=audit['integrity']['train']['labels']['1'];dominant=audit['accounts']['top6_positives']
    finish(fig,f'{dominant} of {total} positives come from six accounts: test transfer across accounts',
           'Count is observed. Tiles are conceptual sessions from invented accounts A–D, not measured split results. Grouping does not remove every proxy or development bias.')
    chosen=[r for r in records if r['split']=='S03'];fig,ax=plt.subplots(figsize=(9,4.4));y=np.arange(3)
    for shift,key,name,color in [(-.18,'positive_containing_accounts','Any positive session',GRAY),(.18,'positive_heavy_accounts_present','One of the six dominant accounts',BLUE)]:
        c=ax.bar(y+shift,[r['validation'][key] for r in chosen],width=.32,label=name,color=color);bars(ax,c,'count')
    maxv=max(r['validation']['positive_containing_accounts'] for r in chosen)
    ax.set(xticks=y,xticklabels=[f'Fold {r["fold"]}' for r in chosen],ylim=(0,maxv*1.35),ylabel='Validation accounts');ax.legend(loc='upper left',fontsize=9)
    finish(fig,'Positive-account support varies even though every fold holds two dominant accounts',
           'Selected account-disjoint development folds; account counts are not session counts or equal statistical information.')
