"""Independent retained-row/weight/metric and post-optimization parity checks."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
from threadpoolctl import threadpool_limits
from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.validation import extract_dataset,read_csv
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame,STREAM_COLUMNS


def independent_metrics(labels,scores):
    positive=int(labels.sum());negative=len(labels)-positive
    fpr,tpr,threshold=roc_curve(labels,scores,drop_intermediate=False)
    fp=np.rint(fpr*negative).astype(int)
    recall=float(tpr[100*fp<=negative].max()) if positive and negative>=100 else None
    return float(average_precision_score(labels,scores)),float(roc_auc_score(labels,scores)),recall


def verify(train, frozen_path, registry_path,results_path,account_table):
    registry=json.loads(registry_path.read_text());private=registry_path.parent
    snapshot=json.loads((private/'effective_config.json').read_text());result=json.loads(results_path.read_text())
    assert file_sha(train)==snapshot['source_sha256'] and file_sha(frozen_path)==snapshot['frozen_sha256']
    frozen=json.loads(frozen_path.read_text());frame,outcomes=extract_dataset(train,training=True)
    assert [[o.session_id,o.account_id] for o in outcomes]==frozen['row_identity_private']
    assert all(o.eligible for o in outcomes)
    labels=np.asarray([o.label for o in outcomes]);accounts=np.asarray([o.account_id for o in outcomes])
    with account_table.open(newline='') as handle:account_rows=list(csv.DictReader(handle))
    account_rows.sort(key=lambda r:int(r['positives']),reverse=True)
    heavy={r['account_id'] for r in account_rows[:6]}
    by_key={(r['candidate'],r['fold']):r for r in result['rows']};checks=[];bundles={}
    for entry in registry:
        candidate,number=entry['candidate'],entry['fold'];key=(candidate,number)
        fold=next(f for f in frozen['folds'] if f['fold']==number);ti,vi=fold['train'],fold['validation']
        assert not set(accounts[ti])&set(accounts[vi]) and not set(ti)&set(vi)
        assert len(ti)+len(vi)==len(frame)
        path=Path(entry['bundle']);bundle=joblib.load(path);bundles[key]=bundle
        with (path.parent/'heldout_predictions.csv').open(newline='') as h:rows=list(csv.DictReader(h))
        # Reused predictions are byte-identical private copies of accepted
        # evidence. No baseline classifier was retrained to create them.
        assert [int(r['source_index_zero_based']) for r in rows]==vi
        assert all(r['session_id']==outcomes[i].session_id and r['account_id']==accounts[i] and int(r['label'])==labels[i] for r,i in zip(rows,vi,strict=True))
        saved=np.array([float(r['positive_score']) for r in rows]);state=joblib.hash(bundle)
        now=bundle.predict_canonical(frame.iloc[vi]);np.testing.assert_allclose(now,saved,rtol=1e-12,atol=1e-12)
        assert joblib.hash(bundle)==state
        ap,auc,recall=independent_metrics(labels[vi],saved);reported=by_key[key]['metrics']
        np.testing.assert_allclose([ap,auc,recall],[reported['average_precision'],reported['roc_auc'],reported['recall_at_fpr_le_0.01']['recall']],rtol=1e-12,atol=1e-12)
        for subgroup in [r for r in result['subgroups'] if r['candidate']==candidate and r['fold']==number]:
            # Fixed subgroup membership is supplied independently by original
            # Phase1 account table, never inferred from candidate predictions.
            dominant=np.isin(accounts[vi],list(heavy))
            mask=np.ones(len(vi),dtype=bool) if subgroup['group']=='all' else dominant if subgroup['group']=='dominant_six' else ~dominant
            y=labels[vi][mask];s=saved[mask]
            ap_g,auc_g,recall_g=independent_metrics(y,s)
            measured=subgroup['metrics']
            assert subgroup['composition']['positive']==int(y.sum()) and subgroup['composition']['rows']==len(y)
            np.testing.assert_allclose([ap_g,auc_g],[measured['average_precision'],measured['roc_auc']],rtol=1e-12,atol=1e-12)
            if recall_g is None:
                assert measured['recall_at_fpr_le_0.01']['status']=='NOT_REPORTED'
                assert measured['recall_at_fpr_le_0.01']['recall'] is None
            else:
                np.testing.assert_allclose(recall_g,measured['recall_at_fpr_le_0.01']['recall'],rtol=1e-12,atol=1e-12)
        if candidate.startswith('F01-W05'):
            counts=Counter(accounts[ti]);power=.5 if candidate.endswith('S') else 1.
            expected=np.array([1/(counts[a]**power) for a in accounts[ti]]);expected/=expected.mean()
            weights=np.load(path.parent/'sample_weights.npy');np.testing.assert_allclose(weights,expected,rtol=1e-14)
        checks.append({'candidate':candidate,'fold':number,'status':'PASS','validation_rows':len(vi),
            'metric_recomputation':'AP/ROC-AUC sklearn functions; low-FPR independent ROC points/integer FP feasibility',
            'max_post_optimization_score_difference':float(np.max(np.abs(now-saved)))})
    raw=[r.fields for r in read_csv(train,training=True)];stress_checks=0;max_change=0.
    for scenario in ['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']:
        records=[]
        for record in raw:
            r={n:record[n] for n in STREAM_COLUMNS}
            if scenario=='blank_timestamp':r['event_ts']=''
            elif scenario=='truncated_sensor':r['sensor_payload']=r['sensor_payload'][:-1]
            elif scenario=='invalid_handshake':r['handshake_ms']='N/A'
            else:r['retry_count']='-'
            records.append(extract_record(r))
        damaged=canonical_frame(records)
        for entry in registry:
            key=(entry['candidate'],entry['fold']);bundle=bundles[key];path=Path(entry['bundle']).parent
            saved=np.load(path/f'{scenario}.npz');idx=saved['indices'];eligible=saved['eligible']
            expected_eligible=np.array([outcomes[i].eligible and bool(set(records[i].substantive_sources)-({'client_ua'} if bundle.representation=='F05' else set())) for i in idx])
            np.testing.assert_array_equal(eligible,expected_eligible)
            state=joblib.hash(bundle);scores=bundle.predict_canonical(damaged.iloc[idx].loc[eligible])
            np.testing.assert_allclose(scores,saved['scores'][eligible],rtol=1e-12,atol=1e-12)
            assert joblib.hash(bundle)==state
            max_change=max(max_change,float(np.max(np.abs(scores-saved['scores'][eligible]))));stress_checks+=1
    return {'status':'PASS','original_prediction_rows_checked':sum(c['validation_rows'] for c in checks),'fold_checks':checks,
        'stress_checks':stress_checks,'max_post_optimization_stress_score_difference':max_change,
        'training_weights_independently_recomputed':True,'fixed_subgroup_metrics_independently_recomputed':True,
        'fixed_phase1_account_table_sha256':file_sha(account_table),'frozen_indices_identity_labels_account_separation':'PASS',
        'post_optimization_fitted_state_and_prediction_parity':'PASS','classifier_fits':0}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['train','frozen','registry','results','account-table','report']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=1):r=verify(args.train,args.frozen,args.registry,args.results,args.account_table)
    args.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
