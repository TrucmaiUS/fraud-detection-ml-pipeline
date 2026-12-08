"""Independent A11 contracts; synthetic data only, no predictive estimator fitting."""
from types import SimpleNamespace
import joblib
import numpy as np
import pytest
from experiments.protocols import (balanced_weights, training_treatment, account_support,
    retained_eligibility, validate_provenance, supported_metrics, paired_differences,
    corrupt_record, paired_coverage)
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame, feature_names_for, SENSOR_FEATURES
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.inference import FittedInference, ScoreInvariantError
from test_features import valid, blank


def test_original_fold_balanced_formula_and_mean_one():
    w=balanced_weights([1,0,0,0,1,0,0,0])
    np.testing.assert_allclose(w,[2,2/3,2/3,2/3,2,2/3,2/3,2/3])
    assert w.mean()==pytest.approx(1)


@pytest.mark.parametrize('labels', [[],[0,0],[1,1],[0,2],[[0,1]]])
def test_balanced_weights_require_both_binary_classes(labels):
    with pytest.raises(ValueError):balanced_weights(labels)


@pytest.mark.parametrize('strategy,negative,positive,unique', [('I00',100,10,110),('I01',100,10,110),('I02',100,25,110),('I03',40,10,50)])
def test_sample_indices_counts_ratio_replacement_and_alignment(strategy,negative,positive,unique):
    x=np.arange(220,dtype=float).reshape(110,2);y=np.array([0]*100+[1]*10)
    before=x.copy();a,b,idx,w,meta=training_treatment(x,y,strategy)
    np.testing.assert_array_equal(a,x[idx]);np.testing.assert_array_equal(b,y[idx]);np.testing.assert_equal(x,before)
    assert ((b==0).sum(),(b==1).sum(),len(set(idx)))==(negative,positive,unique)
    if strategy=='I01':assert w.mean()==pytest.approx(1)
    else:assert w is None
    repeat=training_treatment(x,y,strategy)
    np.testing.assert_equal(idx,repeat[2])
    if strategy in ('I02','I03'):assert meta['requested_ratio']==.25


def test_no_conditional_sampler_execution():
    with pytest.raises(ValueError):training_treatment(np.zeros((11,1)),[0]*10+[1],'I04')


def test_account_concentration_does_not_call_duplicates_independent():
    result=account_support([0,1,1,1],['outside','heavy','heavy','other'],{'heavy'},[0,1,1,2])
    assert result['unique_original_sessions']==3 and result['duplicated_session_rows']==1
    assert result['unique_accounts']==3 and result['positive_containing_accounts']==2
    assert result['dominant_six_positive_share']==pytest.approx(2/3)
    assert result['dominant_six_objective_weight_share']==.5


@pytest.mark.parametrize('variant,expected',[('F00',[False,True,False]),('F01',[True,True,False]),('F02',[False,True,False]),('F03',[True,True,False])])
def test_retained_source_eligibility_independent_of_imputation(variant,expected):
    features=[extract_record(blank(sensor_payload='{}')),extract_record(blank(handshake_ms='0')),extract_record(blank(sensor_payload='{"unknown":{}}'))]
    rows=[SimpleNamespace(eligible=bool(f.substantive_sources),features=f) for f in features]
    assert retained_eligibility(rows,variant).tolist()==expected


@pytest.mark.parametrize('model',['M02','M04'])
@pytest.mark.parametrize('variant',['F00','F01','F02','F03','F04','F05'])
def test_all_dependent_values_masks_encodings_removed_with_provenance(model,variant):
    frame=canonical_frame([extract_record(valid())]).loc[:,feature_names_for(variant)]
    pre=ModelPreprocessor(model,variant).fit(frame)
    assert validate_provenance(pre,variant)
    represented={p['base_feature'] for p in pre.manifest()['provenance']}
    assert represented==set(feature_names_for(variant))
    if variant=='F02':
        assert not represented.intersection(SENSOR_FEATURES)
        assert 'sensor_consistency' in represented  # Approved structured field remains.
    pre.output_provenance_[0]['source']=['synthetic_wrong_source']
    with pytest.raises(RuntimeError):validate_provenance(pre,variant)


def test_preprocessing_is_fitted_before_sampling_and_heldout_values_cannot_learn():
    frame=canonical_frame([extract_record(valid(handshake_ms=str(i))) for i in range(11)])
    y=np.array([0]*10+[1]);pre=ModelPreprocessor('M02').fit(frame);state=joblib.hash(pre)
    assert pre.statistics_[0]==5
    x=pre.transform(frame);training_treatment(x,y,'I02')
    held=canonical_frame([extract_record(valid(handshake_ms='999999',connection_type='new_network'))])
    pre.transform(held)
    assert joblib.hash(pre)==state and pre.statistics_[0]==5
    assert 'new_network' not in pre.encoder_.categories_[0]


@pytest.mark.parametrize('labels',[[0]*100,[1]*4,[]])
def test_subgroup_one_class_metrics_explicitly_not_reported(labels):
    result=supported_metrics(labels,np.full(len(labels),.2))
    assert result['status']=='NOT_REPORTED' and result['average_precision'] is None and result['roc_auc'] is None


def test_small_subgroup_reports_ap_roc_but_not_low_fpr():
    result=supported_metrics([0,1],np.array([.8,.9]))
    assert result['average_precision']==1 and result['roc_auc']==1
    assert result['recall_at_fpr_le_0.01']['status']=='NOT_REPORTED'


@pytest.mark.parametrize('scenario,field,value',[('blank_timestamp','event_ts',''),('truncated_sensor','sensor_payload','{"a":1'),('invalid_handshake','handshake_ms','N/A'),('invalid_retry','retry_count','-')])
def test_corruption_changes_exactly_one_raw_field_without_mutation(scenario,field,value):
    raw=valid(sensor_payload='{"a":1}');original=raw.copy();changed=corrupt_record(raw,scenario)
    assert raw==original and changed[field]==value
    assert {k for k in raw if raw[k]!=changed[k]}=={field}
    assert corrupt_record(raw,scenario)==changed


def test_matched_coverage_does_not_compare_different_populations():
    result=paired_coverage([0,1,1],np.array([.1,.9,.8]),np.array([.2,np.nan,.7]),np.array([True,False,True]))
    assert result['matched_rows']==2 and not result['full_coverage']
    assert result['matched_original']['average_precision']==1 and result['corrupted']['average_precision']==1
    assert result['score_changes']['mean_signed']==pytest.approx(0)
    assert result['score_changes']['mean_absolute']==pytest.approx(.1)


def test_invalid_eligible_score_is_invariant_failure():
    with pytest.raises(ScoreInvariantError):paired_coverage([0,1],np.array([.2,.8]),np.array([np.nan,.8]),np.array([True,True]))
    with pytest.raises(ValueError):paired_coverage([0,1],np.array([.2,.8]),np.array([.2,.8]),np.array([1,1]))


def test_failed_fold_is_not_omitted_from_paired_aggregation():
    base=[{'fold':f,'status':'REUSED','metrics':{'average_precision':.5}} for f in [1,2,3]]
    rows=[{'fold':f,'status':'PASS','metrics':{'average_precision':.6}} for f in [1,2]]+[{'fold':3,'status':'FAIL','metrics':None}]
    result=paired_differences(rows,base)
    assert result['aggregate']['average_precision']['status']=='NOT_REPORTED'


class NoFitScore:
    classes_=np.array([0,1])
    def predict_proba(self,x):
        score=np.full(len(x),.375);return np.column_stack((1-score,score))


def test_same_fitted_inference_batch_single_serialization_parity(tmp_path):
    frame=canonical_frame([extract_record(valid()),extract_record(valid(handshake_ms='N/A'))])
    bundle=FittedInference(ModelPreprocessor('M02').fit(frame),NoFitScore());state=joblib.hash(bundle)
    batch=bundle.predict_canonical(frame);single=np.array([bundle.predict_canonical(frame.iloc[[i]])[0] for i in range(2)])
    np.testing.assert_equal(batch,[.375,.375]);np.testing.assert_equal(batch,single)
    path=tmp_path/'synthetic.joblib';joblib.dump(bundle,path)
    np.testing.assert_equal(joblib.load(path).predict_canonical(frame),batch)
    assert joblib.hash(bundle)==state
