"""A17 bounded unsupervised extension study; never fits a risk classifier.

All row-level evidence and learned reference profiles are private. Only aggregate results
are suitable for publication after review. No stream input is used to select a detector.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import joblib
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import roc_auc_score, adjusted_rand_score
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import ks_2samp
from threadpoolctl import threadpool_limits
from analysis.freeze import fingerprint, validate_folds
from fraud_pipeline.artifacts import file_sha, runtime
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.schema import FEATURE_NAMES, canonical_frame
from fraud_pipeline.validation import extract_dataset, read_csv, process_record, IdentityPolicy, RawRecord
from fraud_pipeline.extension_novelty import ReferenceNovelty, SOURCE_GROUPS
from fraud_pipeline.extension_monitor import WindowMonitor
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.extension_behavior import BehaviorHistory


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def account_rates(flags, accounts):
    rates = np.array([np.mean(flags[accounts == a]) for a in np.unique(accounts)])
    return {"accounts": len(rates), "alerted_accounts": int((rates>0).sum()),
            "rate_p50": float(np.median(rates)), "rate_p95": float(np.quantile(rates,.95)),
            "rate_max": float(rates.max())}


def partition_reference(frame, accounts):
    fit, calibration = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(frame, groups=accounts))
    assert not set(accounts[fit]) & set(accounts[calibration])
    if len(calibration) > 2048:
        calibration = np.sort(np.random.default_rng(42).choice(calibration,2048,replace=False))
    return fit, calibration


def shift_raw(raw, name):
    out = dict(raw); out.pop('label',None)
    if name == 'numeric':
        out['handshake_ms'] = str(float(out['handshake_ms'])*3)
        out['retry_count'] = str(int(out['retry_count'])+5)
    elif name == 'sensor_missing': out['sensor_payload'] = '{"accel":'
    elif name == 'unknown_category': out['connection_type'] = 'future_transport'
    elif name == 'ua_rollout':
        # Explicit hypothetical major rollout, preserving structured OS/channel metadata.
        from fraud_pipeline.features import extract_record
        major = dict(zip(FEATURE_NAMES,extract_record(out).values))['ua_major']
        out['client_ua'] = f"GCApp/{int(major)+100}.0.0 ({out['os_family']}; build={out['app_build_channel']})"
    else: raise ValueError('Unknown predeclared shift')
    return out


def clustering_study():
    rng = np.random.default_rng(42)
    centers = np.zeros((4,6)); centers[1,0]=5;centers[2,2]=5;centers[3,5]=5
    x = np.vstack([c+rng.normal(0,.12,(16,6)) for c in centers]); y=np.repeat(np.arange(4),16)
    results={}
    for name,model in [('DBSCAN',DBSCAN(eps=1.5,min_samples=4,n_jobs=1)),
                       ('HDBSCAN',HDBSCAN(min_cluster_size=4,min_samples=3,n_jobs=1))]:
        clock=time.perf_counter();labels=model.fit_predict(x)
        results[name]={'adjusted_rand_index':float(adjusted_rand_score(y,labels)),
            'clusters':len(set(labels)-{-1}),'noise':int((labels==-1).sum()),'seconds':time.perf_counter()-clock}
    # A density algorithm requires a refit and has no general DBSCAN predict interface.
    # Runtime uses stable advisory source-group signatures instead, with multi-account support.
    return {'controlled_four_patterns_64_sessions':results,
        'runtime_choice':'bounded top-source-group signatures, not dynamic density-model refitting',
        'limitation':'Synthetic separated clusters are easy; they do not establish real emerging fraud patterns'}


def monitor_study(reference, risks, novelties):
    rng=np.random.default_rng(42);idx=rng.choice(len(reference),2048,replace=True)
    rows=reference.iloc[idx].reset_index(drop=True);r=risks[idx];n=novelties[idx]
    answer={}
    for name in ('reference_resample','numeric_shift','missing_shift','unknown_category'):
        changed=rows.copy()
        if name=='numeric_shift':changed['handshake_ms']*=10
        elif name=='missing_shift':changed['handshake_ms']=np.nan
        elif name=='unknown_category':changed['connection_type']='future_transport'
        monitor=WindowMonitor().fit(reference,risks,novelties);checks=[]
        for i,values in enumerate(changed.itertuples(index=False,name=None)):
            result=monitor.observe(dict(zip(FEATURE_NAMES,values)),float(r[i]),float(n[i]))
            if result is not None:checks.append(result)
        answer[name]={'checks':len(checks),'checks_with_warnings':sum(bool(c['alerts']) for c in checks),
            'alert_features':sorted({a for c in checks for a in c['alerts']}),
            'first_warning_record':next((128*(j+1) for j,c in enumerate(checks) if c['alerts']),None),
            'suppressed_alerts':monitor.suppressed,'stored_rows':len(monitor.window)}
    # Exact two-sample KS is a diagnostic comparison only, not the streaming binned CDF metric.
    a=reference.handshake_ms.dropna().to_numpy();b=rows.handshake_ms.dropna().to_numpy()*10
    answer['exact_KS_numeric_shift']={'statistic':float(ks_2samp(a,b).statistic),
        'meaning':'Dependent-session descriptive diagnostic; p-value deliberately not interpreted'}
    return answer


def behavioral_audit(raw, outcomes):
    history=BehaviorHistory();counts=Counter();timestamps=[];deltas=[];support=[]
    for row,outcome in zip(raw,outcomes,strict=True):
        values=dict(zip(FEATURE_NAMES,outcome.features.values)) if outcome.features else {}
        result=history.observe(outcome.account_id,row['event_ts'],values)
        for key in ('cold_start','missing_timestamp','out_of_order','count_is_lower_bound'):
            counts[key]+=int(result[key])
        if result['time_since_previous_s'] is not None:deltas.append(result['time_since_previous_s'])
        support.append(result['prior_retry_support'])
        try:
            stamp=datetime.fromisoformat(row['event_ts'].replace('Z','+00:00'))
            if stamp.tzinfo is not None:timestamps.append(stamp.timestamp())
        except (ValueError,TypeError):pass
    return {'records':len(raw),'valid_timestamps':len(timestamps),'global_backsteps':int((np.diff(timestamps)<0).sum()),
        'arrival_order_behavior':dict(counts),'evictions':history.evictions,'retained_accounts':len(history.state),
        'prior_retry_support_p50':float(np.median(support)),
        'nonnegative_prior_interval_s_p50':float(np.median(deltas)) if deltas else None,
        'limitations':['Observed sessions are not guaranteed complete account history',
            'LRU eviction causes renewed cold starts; count truncation yields lower bounds',
            'Late/missing event time emits no time features; retry history uses arrival order',
            'Known permission mask does not describe unknown permission identity changes'],
        'model_training':'NOT_AUTHORIZED; feasibility only'}


def run(args):
    root=Path(__file__).resolve().parents[1]; out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((root/'configs/extensions.a17.v1.json').read_text())
    write(out/'before_experiments.json',{'utc':datetime.now(timezone.utc).isoformat(),'configuration':config,
        'config_sha256':file_sha(root/'configs/extensions.a17.v1.json'),'runtime':runtime(),
        'scope':'No supervised classifier fits or stream-based selection','expected_compute':'6 novelty fits, fixed synthetic clustering, bounded parity/profiling'})
    loaded=load_release(root/'artifacts/releases/ua-major-i00-v1'); protected=joblib.hash(loaded.inference)
    frozen=json.loads(Path(args.frozen).read_text());binding=frozen['binding']
    assert file_sha(args.train)==binding['source_sha256']
    assert file_sha(root/'configs/evaluation.v1.json')==binding['config_sha256']
    assert platform.python_version()==binding['python']
    assert platform.system()==binding['system'] and platform.machine()==binding['machine']
    assert all(version(k)==v for k,v in binding['libraries'].items())
    assert file_sha(args.frozen)=='54cd9ae3f528fb256b9c829183739a9717d5f8e1df1cb960dc04f515e23c57ed'
    frame,outcomes=extract_dataset(args.train,training=True);raw=[r.fields for r in read_csv(args.train,training=True)]
    identity=[[o.session_id,o.account_id] for o in outcomes]
    assert identity==frozen['row_identity_private'] and fingerprint(identity)==binding['row_order_sha256']
    assert len(frame)==15368 and all(o.eligible for o in outcomes)
    y=np.array([o.label for o in outcomes]);accounts=np.array([o.account_id for o in outcomes])
    proof=validate_folds(frozen['folds'],accounts,y)
    accepted=json.loads((root/'reports/phase5/a15a/effective_config.json').read_text())
    assert file_sha(args.registry)==accepted['retained_A14_registry_sha256']
    registry=json.loads(Path(args.registry).read_text());rows=[];global_explanations=[];parity=[]
    method_order=config['novelty']['methods']; started=time.perf_counter()
    for fold in frozen['folds']:
        number=fold['fold'];ti=np.array(fold['train']);vi=np.array(fold['validation'])
        entry=next(e for e in registry if e['candidate']=='U01-I00' and e['fold']==number)
        bundle_path=Path(args.registry).parent/Path(entry['bundle']).parent.name/'candidate.joblib'
        assert file_sha(bundle_path)==entry['bundle_sha256']
        bundle=joblib.load(bundle_path);state=joblib.hash(bundle)
        direct=DirectInference(type('Loaded',(),{'inference':bundle,'manifest':{}})())
        expected=bundle.preprocessor.transform(frame.iloc[vi]);actual=direct.transform(frame.iloc[vi])
        np.testing.assert_array_equal(actual,expected)
        reference_scores=bundle.predict_canonical(frame.iloc[vi]);scores=direct.predict_canonical(frame.iloc[vi])
        np.testing.assert_allclose(scores,reference_scores,rtol=1e-12,atol=1e-12)
        explanation=explain(bundle,actual)
        np.testing.assert_allclose(explanation['score'],scores,rtol=1e-12,atol=1e-12)
        global_explanations.append({'fold':number,'rows':len(vi),
            'mean_absolute_group_logit':{g:float(np.abs(v).mean()) for g,v in explanation['groups'].items()},
            'largest_mean_absolute_transformed_contributions':sorted([
                {'feature':n,'mean_absolute_logit':float(np.abs(explanation['contributions'][:,j]).mean())}
                for j,n in enumerate(explanation['names'])],key=lambda v:-v['mean_absolute_logit'])[:12],
            'max_additive_score_difference':float(np.max(np.abs(explanation['score']-scores)))})
        fit_rel,cal_rel=partition_reference(frame.iloc[ti],accounts[ti]);fit_idx=ti[fit_rel];cal_idx=ti[cal_rel]
        write(out/f'fold{number}-reference-indices.json',{'proper':fit_idx.tolist(),'calibration':cal_idx.tolist(),'outer_validation':vi.tolist()})
        shifted={}
        for name in config['novelty']['shifts']:
            identity_policy=IdentityPolicy()
            affected=[process_record(RawRecord(int(i)+1,shift_raw(raw[i],name)),identity_policy) for i in vi]
            assert all(o.eligible for o in affected)
            shifted[name]=canonical_frame([o.features for o in affected])
        risk_median=float(np.median(bundle.predict_canonical(frame.iloc[fit_idx])))
        for method in method_order:
            clock=time.perf_counter();model=ReferenceNovelty(method).fit(frame.iloc[fit_idx],frame.iloc[cal_idx]);fit_seconds=time.perf_counter()-clock
            state_before=joblib.hash(model);clock=time.perf_counter();result=model.evaluate(frame.iloc[vi]);eval_seconds=time.perf_counter()-clock
            high=result['high_novelty'];legit=y[vi]==0;positive=~legit
            row={'fold':number,'method':method,'proper_rows':len(fit_idx),'proper_accounts':len(set(accounts[fit_idx])),
                'calibration_rows':len(cal_idx),'calibration_accounts':len(set(accounts[cal_idx])),
                'validation_rows':len(vi),'validation_accounts':len(set(accounts[vi])),
                'legitimate_support':int(legit.sum()),'positive_support':int(positive.sum()),
                'legitimate_alert_rate':float(high[legit].mean()),'positive_alert_rate':float(high[positive].mean()),
                'legitimate_account_burden':account_rates(high[legit],accounts[vi][legit]),
                'low_risk_high_novelty':int((high & (scores<=risk_median)).sum()),
                'fit_seconds':fit_seconds,'batch_eval_seconds':eval_seconds,'shifts':{}}
            for name,changed in shifted.items():
                sr=model.evaluate(changed)
                row['shifts'][name]={'alert_rate':float(sr['high_novelty'].mean()),
                    'shift_membership_auc':float(roc_auc_score(np.r_[np.zeros(len(vi)),np.ones(len(vi))],np.r_[result['score'],sr['score']])),
                    'mean_score_difference':float((sr['score']-result['score']).mean()),'eligibility_preserved':True}
            if method=='robust_group_distance':
                groups=result['groups'];mask=high
                selected=groups[mask][:256]
                if len(selected)>=4:
                    cl=DBSCAN(eps=1.5,min_samples=4,n_jobs=1).fit_predict(selected)
                    row['actual_alert_cluster_diagnostic']={'bounded_rows':len(selected),'clusters':len(set(cl)-{-1}),'noise':int((cl==-1).sum()),
                        'meaning':'Density structure, not confirmed emerging fraud'}
            assert joblib.hash(model)==state_before
            joblib.dump(model,out/f'{method}-fold{number}.joblib',compress=3)
            np.savez_compressed(out/f'{method}-fold{number}-private.npz',source_indices=vi,novelty=result['score'],high=high,risk=scores)
            rows.append(row);write(out/'progress.json',rows)
        assert joblib.hash(bundle)==state
        parity.append({'fold':number,'rows':len(vi),'transform':'EXACT','prediction_max_difference':float(np.max(np.abs(scores-reference_scores))),
            'fitted_state_unchanged':True,'account_disjointness':True})
    # No detector passes by default: evaluate the preregistered criteria explicitly.
    recommendations={}
    for method in method_order:
        rr=[r for r in rows if r['method']==method]
        mean=float(np.mean([r['legitimate_alert_rate'] for r in rr]));maximum=max(r['legitimate_alert_rate'] for r in rr)
        strong=all(r['shifts']['numeric']['alert_rate']>=.8 and r['shifts']['numeric']['shift_membership_auc']>=.8 for r in rr)
        recommendations[method]={'legitimate_alert_mean':mean,'legitimate_alert_max':maximum,
            'legitimate_burden_gate':mean<=.05 and maximum<=.1,'strong_numeric_shift_gate':strong,
            'promotion':'NOT_AUTHORIZED; requires review, including missingness/rollout trade-offs'}
    # Construct an isolated private robust reference for integration-cost measurement only.
    fit_idx,cal_idx=partition_reference(frame,accounts)
    detector=ReferenceNovelty().fit(frame.iloc[fit_idx],frame.iloc[cal_idx])
    risk=loaded.predict_canonical(frame.iloc[fit_idx]);novelty=detector.evaluate(frame.iloc[fit_idx])['score']
    monitor=WindowMonitor().fit(frame.iloc[fit_idx],risk,novelty)
    profile={'novelty':detector,'monitor':monitor,'risk_median':float(np.median(risk)),
        'semantics':'Private experimental reference; no automatic promotion; no stream learning',
        'source_sha256':file_sha(args.train),'config_sha256':file_sha(root/'configs/extensions.a17.v1.json')}
    joblib.dump(profile,out/'trusted-reference.joblib',compress=3)
    write(out/'trusted-reference.json',{'sha256':file_sha(out/'trusted-reference.joblib'),'fit_rows':len(fit_idx),'calibration_rows':len(cal_idx),
        'selection':'Simple robust reference for overhead demonstration; not a selected fraud detector'})
    monitoring=monitor_study(frame.iloc[cal_idx],loaded.predict_canonical(frame.iloc[cal_idx]),detector.evaluate(frame.iloc[cal_idx])['score'])
    behavior={'training':behavioral_audit(raw,outcomes)}
    if args.stream:
        sf,so=extract_dataset(args.stream);sr=[r.fields for r in read_csv(args.stream)]
        behavior['stream']=behavioral_audit(sr,so)
        # Full canonical/transform parity including eight actual anomalies, no stream selection.
        direct=DirectInference(loaded);np.testing.assert_array_equal(direct.transform(sf),loaded.inference.preprocessor.transform(sf))
        np.testing.assert_allclose(direct.predict_canonical(sf),loaded.predict_canonical(sf),rtol=1e-12,atol=1e-12)
        parity.append({'stream_rows':len(sf),'recovered':sum(o.quality=='recovered' for o in so),'transform':'EXACT','prediction':'PASS'})
    assert joblib.hash(loaded.inference)==protected
    result={'status':'EXECUTED','runtime':runtime(),'protocol_sha256':file_sha(root/'configs/extensions.a17.v1.json'),
        'frozen_proof':proof,'new_supervised_fits':0,'fold_results':rows,'recommendations':recommendations,
        'global_explanations':global_explanations,'parity':parity,'monitoring':monitoring,
        'clustering':clustering_study(),'behavioral_feasibility':behavior,'elapsed_seconds':time.perf_counter()-started,
        'limitations':config['limitations']}
    write(out/'aggregate.json',result)
    print(json.dumps({'status':'study executed','fold_method_evaluations':len(rows),'new_supervised_fits':0,'seconds':result['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen','registry','output']:p.add_argument('--'+n,required=True)
    p.add_argument('--stream');args=p.parse_args()
    with threadpool_limits(limits=1):run(args)
