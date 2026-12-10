"""Build six readable evidence walkthroughs; optional translations stay external.

Reuse the established synthetic demonstrations and retained aggregate readers. Only
plots/narrative change; no classifier, actual-data transform or novelty reference is fit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import nbformat as nbf
from nbclient import NotebookClient

NAMES = ['01_data_audit_and_eda', '02_feature_engineering_and_preprocessing',
         '03_model_training_and_evaluation', '04_streaming_pipeline',
         '05_reliability_and_performance', '06_intelligent_monitoring_and_extensions']

IMPORTS = '''
from analysis.presentation import style, COLORS
from analysis.readability import *
from analysis.readability import label as annotate_value
style()
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11})
'''


def replace_plot(source, replacement, marker='fig,', end='plt.show()'):
    match=re.search(r'^'+re.escape(marker),source,re.M)
    if match is None:raise ValueError('Expected plotting statement was not found')
    start=match.start();stop=source.index(end,start)+len(end)
    # Some historical teaching cells close figures explicitly after show.
    suffix=source[stop:]
    suffix=re.sub(r'^;?\s*plt.close\(fig\)', '', suffix)
    return source[:start]+replacement+suffix


def feature_code(source):
    if 'plt.rcParams.update' in source:
        start=source.index('plt.rcParams.update');stop=source.index('\nassert platform',start)
        source=source[:start]+IMPORTS+source[stop:]
    if 'def flow(' in source:
        source=source.replace("'Classifier\\n(deferred)'", "'Classifier interface\\n(not executed here)'")
        source=source.replace('Implemented feature boundary and future classifier — architecture illustration',
                              'One shared feature path separates validation, extraction and fitted transforms')
        source=source.replace('figsize=(14, 2.1)','figsize=(12, 2.5)')
        start=source.index('def flow(');stop=source.index('fig, ax',start)
        source=source[:start]+'''def flow(ax, labels, colors=None):
    if len(labels)==6:
        ax.set(xlim=(0,3),ylim=(0,2));ax.axis('off')
        for i,text in enumerate(labels):
            x=i%3;y=1.17 if i<3 else .12
            ax.add_patch(FancyBboxPatch((x+.06,y),.88,.66,boxstyle='round,pad=.02',facecolor='#EDF5FA',edgecolor=GRAY))
            ax.text(x+.5,y+.33,f'{i+1}. '+text,ha='center',va='center',fontsize=10)
            if i%3<2:ax.annotate('',(x+1.04,y+.33),(x+.96,y+.33),arrowprops={'arrowstyle':'->'})
        ax.plot([2.5,2.5,.5],[1.13,1.0,1.0],color=GRAY,lw=1)
        ax.annotate('',(.5,.81),(.5,1.0),arrowprops={'arrowstyle':'->','color':GRAY})
    else:
        ax.set(xlim=(0,len(labels)),ylim=(0,1));ax.axis('off')
        for i,text in enumerate(labels):
            ax.add_patch(FancyBboxPatch((i+.04,.2),.88,.6,boxstyle='round,pad=.02',facecolor=(colors or ['#EDF5FA']*len(labels))[i],edgecolor=GRAY))
            ax.text(i+.48,.5,text,ha='center',va='center',fontsize=10)
            if i<len(labels)-1:ax.annotate('',(i+1.03,.5),(i+.93,.5),arrowprops={'arrowstyle':'->'})
'''+source[stop:]
        source=source.replace('figsize=(12, 2.5)','figsize=(10.8, 4.1)')
    if 'ax.barh(composition' in source:
        source=replace_plot(source, 'source_states(focused)',marker='fig, ax')
    if 'hours = frame_of' in source:
        source=source.replace("color='#247B8E'",'color=BLUE').replace("fontsize=8)","fontsize=10)")
        source=source.replace('Cyclic encoding — executed production extraction on synthetic timestamps',
                              'Cyclic coordinates keep midnight adjacent to 23:00')
    if 'sensor_plot.plot.bar' in source:
        start=source.index('fig, axes');source=source[:start]+'''
rates=missingness.groupby('group')[['train','stream']].sum().reindex(group_order)
for dataset in rates:
    rates[dataset]=rates[dataset]/(composition*evidence['datasets'][dataset]['input_records'])*100
sensor_plot=availability.pivot(index='sensor',columns='dataset',values='recognized present').reindex(SENSORS)[['train','stream']]
for dataset in sensor_plot:
    sensor_plot[dataset]=sensor_plot[dataset]/evidence['datasets'][dataset]['input_records']*100
fig,axes=plt.subplots(1,2,figsize=(12.5,6.2))
for ax,data,names,title in [(axes[0],rates,['Numeric','Categories','Sensor','UTC cycles','Permissions','UA version'],'Missing canonical cells'),
                          (axes[1],sensor_plot,list(sensor_plot.index),'Recognized sensor present')]:
    for i,(dataset,color) in enumerate([('train',GRAY),('stream',BLUE)]):
        y=np.arange(len(data))+(i-.5)*.34
        container=ax.barh(y,data[dataset],height=.30,color=color,label='Training' if dataset=='train' else 'Unlabeled stream')
        bars(ax,container,horizontal=True,texts=[f'{v:.2f}%' for v in data[dataset]],size=9)
    ax.set(yticks=np.arange(len(data)),yticklabels=names,title=title,xlim=(0,max(1,float(data.to_numpy().max()))*1.28),xlabel='Percent of the stated denominator')
    ax.set_ylim(len(data)+.4,-.8);ax.legend(loc='lower right',fontsize=9)
finish(fig,'Missing sensor statistics mostly reflect valid absence, not damaged records',
       'Left denominator: all slots × rows within each source group. Right denominator: all records in each dataset. Retained extraction aggregates.')
'''
    if 'quality_counts = pd.DataFrame' in source:
        start=source.index('fig, ax');source=source[:start]+'''
quality_counts=pd.DataFrame({name:{'clean':data['quality'].get('clean',0),'recovered':data['quality'].get('recovered',0),
    'ineligible':data['ineligible']} for name,data in evidence['datasets'].items()}).T.reindex(['train','stream'])
fig,ax=plt.subplots(figsize=(10.2,3.6));y=np.arange(len(quality_counts));left=np.zeros(len(y))
for key,color in [('clean',BLUE),('recovered',ORANGE),('ineligible',GRAY)]:
    ax.barh(y,quality_counts[key],left=left,color=color,label=key);left+=quality_counts[key].to_numpy()
for i,(name,row) in enumerate(quality_counts.iterrows()):
    total=row.sum();text=f"{int(row.clean):,} clean / {int(row.recovered)} recovered / {int(row.ineligible)} ineligible"
    label(ax,total,i,total,text,offset=(8,0),ha='left',va='center',size=10)
ax.set(yticks=y,yticklabels=['Training','Unlabeled stream'],xlim=(0,float(quality_counts.sum(axis=1).max())*1.55),xlabel='Records at the feature boundary')
ax.invert_yaxis();ax.legend(loc='lower right',ncols=3)
finish(fig,'All supplied records retained eligibility; eight stream records required recovery',
       'Retained feature-stage counts, not classifier outputs or a fresh scored replay. Zero ineligible values are printed explicitly.')
'''
    if 'handshake_steps = pd.DataFrame' in source:
        start=source.index('fig, axes');source=source[:start]+'''
fig,axes=plt.subplots(1,2,figsize=(11.5,4.7));x=np.arange(len(X_train))
imputed=handshake_steps['imputed (RF value block)'];scaled=handshake_steps['scaled (LR value block)']
axes[0].scatter(x,imputed,label='After imputation',s=65,color=ORANGE)
axes[0].scatter(x,handshake_steps.canonical,label='Observed',marker='x',s=80,color=BLUE)
for i,value in enumerate(imputed):
    state=' (imputed)' if np.isnan(handshake_steps.canonical.iloc[i]) else ''
    label(axes[0],i,value,value,f'{value:g}'+state,offset=(0,10))
axes[0].set(xticks=x,xticklabels=X_train.index,ylim=(0,float(imputed.max())*1.35),ylabel='Handshake duration (ms)',title='Only the missing value becomes the training median')
axes[0].legend(loc='lower right')
c=axes[1].bar(x,scaled,color=[BLUE if v>=0 else ORANGE for v in scaled],width=.55)
bars(axes[1],c,texts=[f'{v:+.3f}' for v in scaled]);axes[1].axhline(0,color=GRAY,lw=1)
axes[1].set(xticks=x,xticklabels=X_train.index,ylim=(-1.9,1.9),ylabel='Standardized value (unitless)',title='Scaling uses fitted training mean and scale')
finish(fig,'Imputation and scaling change representation while masks preserve missingness',
       f'Synthetic fixture: median {lr.statistics_[NUMERIC.index("handshake_ms")]:g} ms, fitted mean {lr.scaler_.mean_[NUMERIC.index("handshake_ms")]:g}, scale {lr.scaler_.scale_[NUMERIC.index("handshake_ms")]:.4f}; missing masks are not scaled.')
'''
    if 'One-hot block —' in source:
        source=source.replace('One-hot block — executed synthetic missing/unseen example','Missing and unseen categories activate different one-hot patterns')
    if 'actual_dims = ' in source:
        start=source.index('fig, ax');source=source[:start]+'''
fig,ax=plt.subplots(figsize=(10,4.5));names=[MODEL_NAMES[n] for n in actual_dims.index]
c=ax.bar(names,actual_dims['min'],color=[BLUE,GRAY,ORANGE,GRAY,GRAY],width=.56);bars(ax,c,'count')
ax.set(ylim=(0,float(actual_dims['min'].max())*1.25),ylabel='Transformed input columns')
finish(fig,'Missing masks and scaling policies change the matrix, not the raw source information',
       'Retained full-UA preprocessing demonstration: LR/RF/MLP 145, HGB 79, Dummy 1. The final major-only LR uses a different 141-input layout.')
'''
    if 'Future classifier\\nevaluation' in source:
        source=source.replace('Future classifier\\nevaluation','Classifier\\nevaluation')
    return source.replace('label(ax,total', 'annotate_value(ax,total').replace('label(axes[0],i,value', 'annotate_value(axes[0],i,value')


def walk_code(book,source):
    if 'def forbidden(' in source:source+='\n'+IMPORTS
    replacement=None
    if book.startswith('03'):
        if 'composition=pd.DataFrame' in source:replacement='fold_composition(composition)'
        elif 'family=pd.DataFrame' in source:replacement='family_comparison(family)'
        elif 'imbalance=pd.DataFrame' in source:replacement='class_treatments(imbalance)'
        elif 'variants=pd.DataFrame' in source:replacement='ua_comparison(variants)'
        elif 'weighted=pd.DataFrame' in source:replacement='tempered_weights(weighted)'
        elif 'stress=pd.DataFrame' in source:replacement='corruption_comparison(stress)'
    elif book.startswith('04'):
        if "labels=['Producer" in source:
            # README already draws the architecture. Use that figure budget for
            # the executed incrementality witness where the reader needs it.
            start=source.index('fig,ax=');stop=source.index('release=load_release',start)
            source=source[:start]+source[stop:]
        if "gate=threading.Event()" in source:
            source+='\nincremental_delivery(len(early), early_eof, observed[0].summary["counters"]["scored"])\n'
        source=source.replace("ax.set_title('Production responsibilities — coordinator owns lifecycle and first error')",
                              "ax.set_title('A bounded queue separates arrival from genuine score delivery')")
        source=source.replace("ha='center',va='center')", "ha='center',va='center',fontsize=11)")
        if "fig,ax" in source and "terminal" in source:
            # Counter values come from this executed synthetic production replay.
            replacement="outcomes(result.summary['counters'])"
    elif book.startswith('05'):
        if 'components=pd.DataFrame' in source:replacement='component_diagnosis(components)'
        elif 'table=pd.DataFrame' in source:replacement="throughput(table,summary['matched_throughput_ratio_U01_over_A12'])"
        elif 'latency=pd.DataFrame' in source:replacement='latency_comparison(latency)'
        elif 'sensitivity=pd.DataFrame' in source:replacement='queue_sensitivity(sensitivity)'
        elif 'before_after=read' in source:
            # Retained paired diagnostics, not a new benchmark.
            source=source[:source.index('display(Markdown')]+'''
paired=pd.DataFrame([{'fold':r['fold'],'candidate':r['candidate'],'before_ms':r['before_mean_seconds']*1000,
    'after_ms':r['after_mean_seconds']*1000} for r in before_after['rows']])
optimization(paired)
'''
    elif book.startswith('06'):
        if "table=shifts.groupby" in source:replacement='novelty_shifts(table)'
        elif 'monitor=pd.DataFrame' in source:replacement='monitoring_warnings(monitor,heldout)'
        elif "groups=pd.Series" in source:replacement='exact_groups(groups)'
        elif "micro=read" in source:
            source+='''
fig,ax=plt.subplots(figsize=(9,4.2))
names=['Default fitted transform','Experimental direct NumPy']
values=[micro['components'][k]['p50_ms'] for k in ['raw_original','raw_direct']]
c=ax.bar(names,values,color=[GRAY,BLUE],width=.55);bars(ax,c,'ms')
ax.set(ylim=(0,max(values)*1.3),ylabel='Raw-call median latency (ms)')
finish(fig,f"Direct NumPy reduced the raw-call median by {micro['matched_median_reduction_fraction']:.2%}, below its 15% gate",
       'Retained matched ABBA microbenchmark, CPU 1, 32 sessions. This is neither full application throughput nor evidence for default-path promotion.')
'''
    if replacement:
        source=replace_plot(source,replacement)
    return source


def definitions():
    from analysis.notebook import build as original_eda
    from analysis.feature_notebook import CELLS
    from analysis.walkthrough_notebooks import BOOKS
    from analysis.readability_narrative import EN
    result={}
    original=original_eda();items=[];index=0
    for c in original.cells:
        if c.cell_type=='markdown':
            key=f'01.{index}';text=EN[key];index+=1
            parts=re.split(r'\{\{chart:([a-z_]+)\}\}',text)
            for j,part in enumerate(parts):
                if j%2:items.append(('code',None,f'from analysis import eda_readability as eda\neda.{part}(audit'+(',splits)' if part=='split_composition' else ')')))
                elif part.strip():items.append(('markdown',f'{key}.{j}',part.strip()))
        else:
            source=c.source
            if 'import json' in source:
                source+='\nimport matplotlib.pyplot as plt\n'+IMPORTS
                source+='\n'+__import__('analysis.learning_notebooks',fromlist=['GUARD']).GUARD
            items.append(('code',None,source))
    result[NAMES[0]]=items
    result[NAMES[1]]=[(kind,'02.'+key if key else None,EN['02.'+key] if kind=='markdown' else feature_code(source)) for kind,key,source in CELLS]
    # Keep the short path readable in a static renderer; full dictionaries and
    # the complete canonical vector remain executable reference material below.
    reference_keys={'02.dict_numeric','02.dict_category','02.dict_sensor','02.dict_time',
                    '02.dict_permission','02.dict_ua'}
    main=[];reference=[];collect_code=False;canonical_reference=None
    for kind,key,source in result[NAMES[1]]:
        if key in reference_keys:
            reference.append((kind,key,source));collect_code=True;continue
        if collect_code and kind=='code':
            reference.append((kind,key,source));collect_code=False;continue
        if kind=='code' and "'raw value': heldout_raw" in source:
            boundary=source.index("display(ready['M03']")
            canonical_reference=source[:boundary]
            source=source[boundary:]
        main.append((kind,key,source))
        if key=='02.raw_after':
            main.extend([('markdown','02.focus',EN['02.focus']),('code',None,'''focused=[]
for case, raw, field, feature, reason in [
    ('Observed zero', synthetic(retry_count='0'), 'retry_count', 'retry_count', 'A measured zero stays observed'),
    ('Expected missing', synthetic(battery_level=''), 'battery_level', 'battery_level', 'An expected gap; other usable sources survive'),
    ('Damaged numeric', synthetic(handshake_ms='N/A'), 'handshake_ms', 'handshake_ms', 'Other usable sources survive'),
    ('Unknown-only payload', minimal(sensor_payload='{"future":{}}'), 'sensor_payload', 'sensor_count', 'Finite count alone does not establish eligibility')]:
    outcome=process_record(RawRecord(1,raw),IdentityPolicy())
    focused.append({'case':case,'source field':field,'raw input':raw[field],
        'extracted value':outcome.features.values[FEATURE_NAMES.index(feature)],
        'source state':outcome.features.states[field],'eligible':outcome.eligible,'reason':reason})
display(pd.DataFrame(focused).set_index('case'))
''')])
    main.append(('markdown','02.reference',EN['02.reference']))
    main.extend(reference)
    if canonical_reference is not None:main.append(('code',None,canonical_reference))
    result[NAMES[1]]=main
    # The feature demonstration fits only synthetic preprocessors; classifiers remain blocked.
    guard=__import__('analysis.learning_notebooks',fromlist=['GUARD']).GUARD
    for i,(kind,key,source) in enumerate(result[NAMES[1]]):
        if kind=='code':result[NAMES[1]][i]=(kind,key,guard+source);break
    for name,items in BOOKS.items():
        refined=[]
        for kind,key,source in items:
            refined.append((kind,key,EN[key] if kind=='markdown' else walk_code(name,source)))
            if kind!='code':continue
            after=None
            if name.startswith('03'):
                if 'imbalance=pd.DataFrame' in source:after='03.class_read'
                elif 'stress=pd.DataFrame' in source:after='03.corruption_read'
            elif name.startswith('05'):
                if 'components=pd.DataFrame' in source:after='05.profile_read'
                elif 'before_after=read' in source:after='05.optimization_read'
                elif 'table=pd.DataFrame' in source:after='05.benchmark_read'
                elif 'sensitivity=pd.DataFrame' in source:after='05.sensitivity_read'
            elif name.startswith('06'):
                if 'groups=pd.Series' in source:after='06.explain_read'
                elif 'micro=read' in source:after='06.performance_read'
            if after:refined.append(('markdown',after,EN[after]))
        result[name]=refined
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--book',choices=NAMES)
    parser.add_argument('--narrative',type=Path);parser.add_argument('--suffix',default='',choices=['','_VI'])
    parser.add_argument('--export-narrative',type=Path);parser.add_argument('--audit-dir',type=Path)
    args=parser.parse_args();books=definitions();root=Path(__file__).resolve().parents[1]
    if args.audit_dir and (args.audit_dir.resolve()==root or root in args.audit_dir.resolve().parents):
        parser.error('Review audits must stay outside the public repository')
    if args.export_narrative:
        args.export_narrative.write_text(json.dumps({n:{k:s for kind,k,s in items if kind=='markdown'} for n,items in books.items()},ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return
    translated=json.loads(args.narrative.read_text(encoding='utf-8')) if args.narrative else None
    if args.suffix and translated is None:parser.error('Private edition requires an external narrative')
    for name,items in books.items():
        if args.book and args.book!=name:continue
        keys={key for kind,key,_ in items if kind=='markdown'}
        if translated is not None:assert set(translated[name])==keys,'Every paragraph needs a corresponding translation'
        cells=[]
        for i,(kind,key,source) in enumerate(items):
            if kind=='markdown' and translated is not None:source=translated[name][key]
            if kind=='code':compile(source,f'{name}:cell-{i}','exec')
            c=nbf.v4.new_markdown_cell(source) if kind=='markdown' else nbf.v4.new_code_cell(source)
            c.id=hashlib.sha256(f'{name}:{i}:{kind}'.encode()).hexdigest()[:12];cells.append(c)
        book=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
        if args.audit_dir:
            book.cells.append(nbf.v4.new_code_cell("from analysis.readability import LABEL_AUDIT\nprint(json.dumps(LABEL_AUDIT, allow_nan=False))"))
        client=NotebookClient(book,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(root)}})
        client.execute()
        if args.audit_dir:
            audit=book.cells.pop();payload=''.join(''.join(o.get('text','')) for o in audit.outputs if o.output_type=='stream')
            args.audit_dir.mkdir(parents=True,exist_ok=True)
            (args.audit_dir/f'{name}{args.suffix}-annotations.json').write_text(json.dumps(json.loads(payload),indent=2)+'\n',encoding='utf-8')
        book.metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':platform.python_version()}}
        for c in book.cells:
            c.metadata={}
            for o in c.get('outputs',[]):
                if o.output_type=='error':
                    if args.audit_dir:nbf.write(book,args.audit_dir/f'{name}{args.suffix}-failed.ipynb')
                    raise RuntimeError(f"{name}: {o.get('ename')} {o.get('evalue')}")
                if 'metadata' in o:o.metadata={}
        output=root/'notebooks'/f'{name}{args.suffix}.ipynb';nbf.validate(book);nbf.write(book,output)
        print(json.dumps({'notebook':output.name,'fresh_kernel':True,'code_cells':sum(c.cell_type=='code' for c in cells),'error_outputs':0,'classifier_fits':0,'actual_novelty_fits':0}),flush=True)


if __name__=='__main__':main()
