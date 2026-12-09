"""Independent A14 analytic fixtures; no original data, frozen assignments or classifier fit."""
import joblib
import numpy as np
import pytest
from fraud_pipeline.candidate_ua import MajorPreprocessor,CandidateInference
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.schema import SchemaInvariantError
from fraud_pipeline.validation import process_record,RawRecord,IdentityPolicy
from experiments.targeted_protocols import account_weights,objective_mass,account_diagnostics
from test_features import valid,blank


def frame(*majors):
    return canonical_frame([extract_record(valid(client_ua='' if m is None else f'GCApp/{m}.2.3 (os_a; build=stable)')) for m in majors])


def test_training_account_weights_analytic():
    accounts=np.array(['a','a','a','a','b'])
    np.testing.assert_allclose(account_weights(accounts,'inverse'),[.625]*4+[2.5])
    np.testing.assert_allclose(account_weights(accounts,'inverse_sqrt'),[5/6]*4+[5/3])
    assert account_weights(accounts,'inverse').sum()==pytest.approx(5)
    mass=objective_mass([1,1,1,1,0],accounts,account_weights(accounts,'inverse'),{'a'})
    assert mass['positive_weight_fraction']==pytest.approx(.5)
    assert mass['largest_account_weight_share']==pytest.approx(.5)
    # The API cannot receive validation labels/account statistics.
    np.testing.assert_array_equal(account_weights(accounts,'inverse'),account_weights(accounts.copy(),'inverse'))


@pytest.mark.parametrize('kind',['bad','balanced_class'])
def test_unauthorized_weight_formula_rejected(kind):
    with pytest.raises(ValueError):account_weights(['a'],kind)


def test_major_numeric_independent_values_and_mask():
    train=frame(2,4);test=frame(None,6)
    pre=MajorPreprocessor('major_numeric').fit(train);state=joblib.hash(pre)
    # Median3, population std1; missing imputed3=>0, observed6=>3.
    np.testing.assert_allclose(pre.transform(test)[:,-2:],[[0,1],[3,0]])
    assert joblib.hash(pre)==state
    manifest=pre.manifest();assert manifest['encoded_dimension']==len(pre.get_feature_names_out())
    assert all(p['base_feature'] not in ('ua_minor','ua_patch') for p in manifest['provenance'])


def test_major_onehot_missing_unseen_and_train_only_state():
    pre=MajorPreprocessor('major_onehot').fit(frame(2,4));before=joblib.hash(pre)
    assert pre.encoder_.categories_[0].tolist()==['__MISSING__','major_2','major_4']
    np.testing.assert_array_equal(pre.transform(frame(None,8,2))[:,-3:],[[1,0,0],[0,0,0],[0,1,0]])
    assert joblib.hash(pre)==before
    other=MajorPreprocessor('major_onehot').fit(frame(2,4))
    other.transform(frame(999,None))
    assert joblib.hash(other)==before,'Validation-only changes must not alter training state'


def test_all_missing_major_fallback_preserves_observed_serving():
    pre=MajorPreprocessor('major_numeric').fit(frame(None,None))
    np.testing.assert_allclose(pre.transform(frame(None,6))[:,-2:],[[0,1],[6,0]])


@pytest.mark.parametrize('representation',['major_numeric','major_onehot'])
def test_three_formats_same_projection_and_ignored_minor_patch(representation):
    raw=[valid(client_ua=u) for u in ['gcapp/4.2.3 (os_a; build=stable)','gcapp-4.2.3-stable os_a','os_a gcapp v4.2.3 [stable]','gcapp/4.9.8 (os_a; build=stable)']]
    test=canonical_frame([extract_record(r) for r in raw]);pre=MajorPreprocessor(representation).fit(test.iloc[:2])
    values=pre.transform(test)
    for i in range(1,4):np.testing.assert_array_equal(values[0],values[i])


def test_account_diagnostics_excludes_one_class_AP_and_reports_support():
    aggregate,rows=account_diagnostics(np.array([1,0,0,0]),np.array([.9,.2,.3,.1]),np.array(['a','a','b','b']))
    assert aggregate['accounts']==2 and aggregate['mixed_class_accounts']==1
    assert aggregate['mixed_account_AP']['mean']==1
    assert aggregate['low_fpr_account_support']==0
    assert rows[1]['metrics']['status']=='NOT_REPORTED'
    assert aggregate['positive_account_recall_at_global_fold_diagnostic']['status']=='NOT_REPORTED'


def test_f05_cannot_use_removed_ua_to_create_eligibility():
    outcome=process_record(RawRecord(1,blank(session_id='synthetic',client_ua='gcapp/4.2.3 (os_a; build=stable)')),IdentityPolicy())
    assert outcome.eligible
    bundle=CandidateInference(None,None,'F05')
    assert not bundle.eligible(outcome)
    with pytest.raises(ValueError):bundle.score_outcome(outcome)


@pytest.mark.parametrize('name,value',[('ua_major',-1.),('ua_minor',.5),('ua_patch',np.inf),
    ('handshake_ms',-1.),('sensor_accel_var',-1.),('sensor_count',7.),('permission_count',0.)])
def test_localized_validation_preserves_all_constraints(name,value):
    pre=MajorPreprocessor('major_numeric').fit(frame(2,4));bad=frame(2)
    bad.loc[0,name]=value
    with pytest.raises(SchemaInvariantError):pre.transform(bad)


def test_localized_validation_preserves_schema_order_dtype():
    pre=MajorPreprocessor('major_numeric').fit(frame(2,4));bad=frame(2)
    with pytest.raises(SchemaInvariantError):pre.transform(bad.iloc[:,::-1])
    with pytest.raises(SchemaInvariantError):pre.transform(bad.drop(columns=['ua_patch']))
    with pytest.raises(SchemaInvariantError):pre.transform(bad.assign(ua_major=bad.ua_major.astype('int64')))


def test_independent_metric_recomputation_retains_insufficient_support():
    from verification.targeted_results import independent_metrics
    assert independent_metrics(np.array([1,0]),np.array([.9,.1]))==(1.,1.,None)
    labels=np.r_[1,np.zeros(100,dtype=int)]
    assert independent_metrics(labels,np.ones(101))==pytest.approx((1/101,.5,0.))
