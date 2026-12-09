"""Held-out monitoring, correlated-source diagnostics and bounded-state evidence."""
import argparse
import json
from pathlib import Path
import tracemalloc
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from fraud_pipeline.extension_monitor import WindowMonitor
from fraud_pipeline.extension_novelty import ReferenceNovelty, RecurringPatterns, SOURCE_GROUPS
from fraud_pipeline.extension_behavior import BehaviorHistory
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.schema import FEATURE_NAMES
from fraud_pipeline.validation import extract_dataset
from experiments.extension_study import partition_reference, write


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    frame,outcomes=extract_dataset(args.train,training=True);y=np.array([o.label for o in outcomes]);a=np.array([o.account_id for o in outcomes])
    frozen=json.loads(Path(args.frozen).read_text())
    accepted=json.loads((Path(__file__).resolve().parents[1]/'reports/phase5/a15a/effective_config.json').read_text())
    assert file_sha(args.registry)==accepted['retained_A14_registry_sha256']
    registry=json.loads(Path(args.registry).read_text());study=Path(args.study)
    rows=[]
    for fold in frozen['folds']:
        number=fold['fold'];indices=json.loads((study/f'fold{number}-reference-indices.json').read_text());ti=np.array(indices['proper']);vi=np.array(fold['validation'])
        assert not set(a[ti]) & set(a[vi])
        entry=next(e for e in registry if e['candidate']=='U01-I00' and e['fold']==number)
        p=Path(args.registry).parent/Path(entry['bundle']).parent.name/'candidate.joblib'
        assert file_sha(p)==entry['bundle_sha256'];bundle=joblib.load(p)
        reference=joblib.load(study/f'robust_group_distance-fold{number}.joblib');state=joblib.hash(reference)
        rt=bundle.predict_canonical(frame.iloc[ti]);nt=reference.evaluate(frame.iloc[ti])['score']
        legitimate=vi[y[vi]==0];risk=bundle.predict_canonical(frame.iloc[legitimate]);novel=reference.evaluate(frame.iloc[legitimate])
        monitor=WindowMonitor().fit(frame.iloc[ti],rt,nt);checks=[]
        for j,values in enumerate(frame.iloc[legitimate].itertuples(index=False,name=None)):
            r=monitor.observe(dict(zip(FEATURE_NAMES,values)),float(risk[j]),float(novel['score'][j]))
            if r is not None:checks.append(r)
        counts={name:sum(name in c['alerts'] for c in checks) for name in monitor.reference}
        groups=reference.evaluate(frame.iloc[vi])['groups'];correlation=np.corrcoef(groups,rowvar=False)
        # Exact duplicate of every within-source diagnostic term leaves group means unchanged;
        # duplicating a single correlated statistic can still change its relative weight.
        rows.append({'fold':number,'legitimate_rows':len(legitimate),'checks':len(checks),
            'checks_with_warnings':sum(bool(c['alerts']) for c in checks),
            'per_feature_warning_checks':{k:v for k,v in counts.items() if v},
            'source_group_correlation':np.nan_to_num(correlation).tolist(),
            'source_group_order':list(SOURCE_GROUPS),
            'interpretation':'Legitimate unseen-account variation can trigger drift warnings; not evidence of fraud or predictive failure'})
        assert joblib.hash(reference)==state
    loaded=load_release(args.model_dir);fit,cal=partition_reference(frame,a)
    # Reuse the unchanged detector; rebuild only the monitoring profile after adding
    # explicit terminal-quality monitoring. Save a new version, never repair at runtime.
    original=joblib.load(study/'trusted-reference.joblib');detector=original['novelty'];state=joblib.hash(detector)
    risk=loaded.predict_canonical(frame.iloc[fit]);novelty=detector.evaluate(frame.iloc[fit])['score']
    profile={**original,'monitor':WindowMonitor().fit(frame.iloc[fit],risk,novelty)}
    joblib.dump(profile,out/'trusted-reference-v2.joblib',compress=3)
    assert joblib.hash(detector)==state
    row=dict(zip(FEATURE_NAMES,frame.iloc[0]));monitor=WindowMonitor().fit(frame.iloc[fit],risk,novelty)
    patterns=RecurringPatterns();behavior=BehaviorHistory()
    tracemalloc.start();snapshots=[]
    for i in range(10000):
        monitor.observe(row,.01,.2,'clean');patterns.observe('sensor',str(i%40))
        behavior.observe(str(i%400),'',{'retry_count':float(i%4)})
        if i in (1999,9999):
            current,peak=tracemalloc.get_traced_memory();snapshots.append({'events':i+1,'python_current_bytes':current,'python_peak_bytes':peak,
                'monitor_rows':len(monitor.window),'recurrence_rows':len(patterns.events),'history_accounts':len(behavior.state)})
    tracemalloc.stop()
    result={'status':'PASS','heldout_monitoring':rows,'bounded_state':snapshots,
        'profile_sha256':file_sha(out/'trusted-reference-v2.joblib'),
        'profile_revision':'Quality counter added; detector/calibration unchanged; no new classifier or novelty fits',
        'risk_reference':'Training-reference classifier scores are in-sample; not an independent risk calibration',
        'memory_boundary':'Python allocations during 10,000 synthetic observations only; excludes pre-existing models/reference and native arrays. Core unique-ID state remains unbounded.',
        'limitations':['No formal false-alert guarantee across correlated features','Broad source signatures may merge unrelated patterns',
            'Group balancing reduces feature-count domination but does not remove within-group correlations or numeric-shift dilution']}
    write(out/'aggregate.json',result);print(json.dumps({'diagnostics':'PASS','heldout_folds':3,'memory_snapshots':snapshots}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen','registry','study','output','model-dir']:p.add_argument('--'+n,required=True)
    run(p.parse_args())
