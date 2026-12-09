"""Independent extension semantics, negative cases and failure isolation; no private data."""
from dataclasses import replace
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from fraud_pipeline.candidate_fast import FastCandidateInference, _typed_single_frame
from fraud_pipeline.candidate_ua import MajorPreprocessor
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.extension_novelty import ReferenceNovelty, RecurringPatterns
from fraud_pipeline.extension_monitor import WindowMonitor, distances
from fraud_pipeline.extension_behavior import BehaviorHistory
from fraud_pipeline.extension_replay import Advisory, AdvisorySink, replay
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame, FEATURE_NAMES, SchemaInvariantError
from fraud_pipeline.streaming import Config
from fraud_pipeline.validation import RawRecord, process_record, IdentityPolicy
from verification.streaming_smoke import write_csv, read_rows
from verification.baseline_artifact import synthetic_cases
from test_features import valid, blank


@pytest.fixture
def loaded():
    frame = canonical_frame([extract_record(valid(handshake_ms=str(v), client_ua=f'GCApp/{v}.2.3 (os_a; build=stable)')) for v in (2, 4)])
    pre = MajorPreprocessor('major_numeric').fit(frame)
    # Independent fitted-state fixture, never calls classifier.fit.
    est = LogisticRegression(); est.classes_ = np.array([0, 1]); est.n_features_in_ = len(pre.output_names_)
    est.coef_ = np.full((1, est.n_features_in_), .02); est.intercept_ = np.array([-.3]); est.n_iter_ = np.array([1])
    inference = FastCandidateInference(pre, est)
    return SimpleNamespace(inference=inference, manifest={'release_id': 'synthetic'})


@pytest.mark.parametrize('changes', [{}, {'handshake_ms':'0','retry_count':'0'}, {'event_ts':''},
    {'sensor_payload':'{"accel":'}, {'sensor_payload':'{}'}, {'sensor_payload':'{"future":{}}'},
    {'client_ua':'future-client'}, {'client_ua':''}, {'connection_type':'future'},
    {'handshake_ms':'N/A','retry_count':'-'}, {'granted_permissions':'camera;future.token;camera'},
    {'sensor_payload':'{"accel":{"mean":0,"var":2,"n":3},"gyro":{"mean":4,"var":"bad","n":2}}'}])
def test_direct_parity_and_immutability(loaded, changes):
    outcome = process_record(RawRecord(1, valid(**changes)), IdentityPolicy())
    frame = canonical_frame([outcome.features]); direct = DirectInference(loaded); before = joblib.hash(loaded)
    np.testing.assert_array_equal(direct.transform(frame), loaded.inference.preprocessor.transform(frame))
    np.testing.assert_allclose(direct.score_outcome(outcome), loaded.inference.score_outcome(outcome), rtol=1e-12, atol=1e-12)
    assert joblib.hash(loaded) == before


@pytest.mark.parametrize('mutation', ['dtype','order','extra','negative','fractional','inf','sensor_joint','permission_joint','category','cycle','unsafe'])
def test_direct_rejects_exactly_as_authority(loaded, mutation):
    frame = canonical_frame([extract_record(valid())])
    if mutation == 'dtype': frame['noise_a'] = frame.noise_a.astype('float32')
    elif mutation == 'order': frame = frame.iloc[:, ::-1]
    elif mutation == 'extra': frame['account_id'] = 'forbidden'
    elif mutation == 'negative': frame['retry_count'] = -1.
    elif mutation == 'fractional': frame['retry_count'] = .5
    elif mutation == 'inf': frame['noise_a'] = np.inf
    elif mutation == 'sensor_joint': frame['sensor_count'] = 0.
    elif mutation == 'permission_joint': frame['permission_count'] = 1.
    elif mutation == 'category': frame['connection_type'] = pd.array(['BAD'],dtype='string')
    elif mutation == 'cycle': frame['event_utc_hour_cos'] = 2.
    elif mutation == 'unsafe': frame['ua_minor'] = float(2**53)
    with pytest.raises(SchemaInvariantError): loaded.inference.preprocessor.transform(frame)
    with pytest.raises(SchemaInvariantError): DirectInference(loaded).transform(frame)


def test_direct_imputation_masks_scaling_and_unseen_analytic(loaded):
    frame = canonical_frame([extract_record(valid(handshake_ms='N/A', connection_type='future'))])
    direct = DirectInference(loaded); x = direct.transform(frame); names = direct.names
    assert x[0, names.index('value__handshake_ms')] == 0. # train median3, mean3
    assert x[0, names.index('missing__handshake_ms')] == 1.
    assert x[0, names.index('value__ua_major')] == 1. # train UA2,4 -> (4-3)/1
    assert all(x[0,i] == 0 for i,n in enumerate(names) if n.startswith('category__connection_type__'))
    # All-missing fit battery column: validation observation must survive fallback0.
    frame['battery_level'] = 7.
    assert direct.transform(frame)[0,names.index('value__battery_level')] == 7.


def test_ineligible_never_classified(loaded):
    outcome = process_record(RawRecord(1, blank()), IdentityPolicy())
    with patch.object(loaded.inference.estimator, 'predict_proba', side_effect=AssertionError('entered')) as spy:
        with pytest.raises(ValueError): DirectInference(loaded).score_outcome(outcome)
        spy.assert_not_called()


def test_direct_matches_authority_on_post_scaling_overflow(loaded):
    frame=canonical_frame([extract_record(valid())]);frame['noise_a']=1e308
    index=loaded.inference.preprocessor.base_.numeric_names_.index('noise_a')
    loaded.inference.preprocessor.base_.scaler_.scale_[index]=1e-308
    with np.errstate(over='ignore'):
        with pytest.raises(SchemaInvariantError):loaded.inference.preprocessor.transform(frame)
        with pytest.raises(SchemaInvariantError):DirectInference(loaded).transform(frame)


def test_exact_additive_explanation_analytic(loaded):
    width = loaded.inference.estimator.n_features_in_; x = np.ones((2,width)); x[1] *= -2
    result = explain(loaded.inference, x)
    np.testing.assert_array_equal(result['contributions'], x*.02)
    np.testing.assert_allclose(result['logit'], [width*.02-.3, -2*width*.02-.3])
    np.testing.assert_allclose(sum(result['groups'].values())+result['intercept'],result['logit'])
    np.testing.assert_allclose(result['score'], expit(result['logit']))


@pytest.mark.parametrize('method',['robust_group_distance','isolation_forest'])
def test_novelty_heldout_negative_and_shift(method):
    train = canonical_frame([extract_record(valid(handshake_ms=str(i))) for i in range(1,65)])
    calibration = train.iloc[::2].copy(); reference = ReferenceNovelty(method).fit(train.iloc[1::2], calibration)
    before = joblib.hash(reference); original = reference.evaluate(calibration)
    shifted = calibration.copy(); shifted['handshake_ms'] = 1e6
    result = reference.evaluate(shifted)
    assert np.mean(result['score']) > np.mean(original['score'])
    assert joblib.hash(reference) == before
    assert np.isfinite(result['score']).all()
    np.testing.assert_array_equal(reference.evaluate(calibration)['percentile'], original['percentile'])


def test_empirical_tail_ties_includes_equal_and_not_fraud_probability():
    frame = canonical_frame([extract_record(valid())]*200)
    reference = ReferenceNovelty().fit(frame,frame)
    result = reference.evaluate(frame.iloc[:1])
    assert result['tail_probability'][0] == 1. and not result['high_novelty'][0]
    assert result['percentile'][0] == 0.


def test_robust_groups_independent_expected_values():
    from fraud_pipeline.extension_novelty import SOURCE_GROUPS
    frame=canonical_frame([extract_record(valid(handshake_ms=str(v))) for v in (1,3)])
    reference=ReferenceNovelty().fit(frame,frame)
    changed=frame.iloc[:1].copy();changed['handshake_ms']=4.
    groups=reference.evaluate(changed)['groups']
    # Median2, IQR1; log1p(abs((4-2)/1))=log3. Other nonmissing numeric
    # columns are unchanged; two always-missing columns contribute -log(3/4).
    expected=(np.log(3)-2*np.log(.75))/15
    assert groups[0,SOURCE_GROUPS.index('structured_numeric')]==pytest.approx(expected)
    # All three categorical values observed twice: smoothed probability3/4.
    assert groups[0,SOURCE_GROUPS.index('structured_categorical')]==pytest.approx(-np.log(.75))


@pytest.mark.parametrize('variant',['empty','reorder','metadata'])
def test_novelty_public_validation_cannot_be_bypassed(variant):
    frame=canonical_frame([extract_record(valid())]*10)
    model=ReferenceNovelty().fit(frame,frame)
    invalid=frame.copy()
    if variant=='empty': invalid=invalid.drop(columns=['ua_minor'])
    elif variant=='reorder':invalid=invalid.iloc[:,::-1]
    else:invalid['label']=1
    with pytest.raises(SchemaInvariantError):model.evaluate(invalid)


def test_monitor_never_changes_training_reference():
    frame=canonical_frame([extract_record(valid())]*128)
    m=WindowMonitor().fit(frame,np.zeros(128),np.zeros(128));before=joblib.hash(m.reference)
    row=dict(zip(FEATURE_NAMES,frame.iloc[0]));row['handshake_ms']=1e9
    for _ in range(2048):m.observe(row,1.,10.,'recovered')
    assert joblib.hash(m.reference)==before and len(m.window)==512


def test_monitor_missing_is_not_unseen_category_without_train_missing():
    frame=canonical_frame([extract_record(valid())]*128)
    monitor=WindowMonitor(128,64,32).fit(frame,np.zeros(128),np.zeros(128))
    row=dict(zip(FEATURE_NAMES,frame.iloc[0]));row['connection_type']=None
    report=None
    for _ in range(128):report=monitor.observe(row,.1,.1)
    assert report['metrics']['connection_type']['unknown_rate']==0.
    assert report['metrics']['connection_type']['missing_delta']==1.


def test_novelty_calibration_does_not_change_learned_proper_state():
    frame = canonical_frame([extract_record(valid())]*200)
    shifted = frame.copy(); shifted['noise_a'] = 1e5
    a = ReferenceNovelty().fit(frame,frame); b = ReferenceNovelty().fit(frame,shifted)
    assert a.numeric_reference == b.numeric_reference and a.category_reference == b.category_reference
    np.testing.assert_array_equal(a._groups(frame), b._groups(frame))


def test_recurrence_requires_accounts_and_bounds():
    p = RecurringPatterns(3,3,2)
    for _ in range(4): assert not p.observe('sensor','a')['recurring']
    assert p.observe('sensor','b')['recurring']
    for i in range(20): p.observe('other',str(i))
    assert len(p.events) == 3 and not p.observe('sensor','a')['recurring']


def test_distribution_metrics_analytic():
    assert distances([10,20],[10,20]) == {'js':0.,'psi':0.,'binned_ks':0.}
    d = distances([100,0],[0,100]); assert d['js'] > .5 and d['psi'] > 5 and d['binned_ks'] > .9


def test_monitor_support_cooldown_bounds_unknown_and_quality():
    frame = canonical_frame([extract_record(valid())]*128)
    m = WindowMonitor(128,64,32,2,4).fit(frame,np.zeros(128),np.zeros(128))
    row = dict(zip(FEATURE_NAMES, frame.iloc[0])); row['connection_type'] = 'future'; row['handshake_ms'] = 1e9
    alerts=[]
    for _ in range(640):
        r=m.observe(row, .5, 3., 'recovered')
        if r is not None: alerts.append(r)
    assert len(m.window)==128 and m.suppressed>0
    assert 'connection_type' in alerts[1]['alerts'] and alerts[1]['metrics']['connection_type']['unknown_rate']==1.
    assert not alerts[0]['alerts'] # two consecutive checks required
    assert alerts[-1]['quality']=={'recovered':128}
    for _ in range(128): m.observe(None,None,None,'failed')
    assert m.observe(None,None,None,'failed') is None


def test_behavior_prior_only_cold_late_missing_and_bounded():
    h=BehaviorHistory(max_accounts=2,events=2,retries=2)
    a=h.observe('a','2026-01-01T00:00:00Z',{'retry_count':2.})
    assert a['cold_start'] and a['time_since_previous_s'] is None and a['prior_retry_mean'] is None
    b=h.observe('a','2026-01-01T00:00:10Z',{'retry_count':4.})
    assert b['time_since_previous_s']==10 and b['prior_retry_mean']==2 and b['observed_sessions_5min']==1
    c=h.observe('a','2026-01-01T00:00:05Z',{'retry_count':6.})
    assert c['out_of_order'] and c['time_since_previous_s'] is None
    d=h.observe('a','',{}); assert d['missing_timestamp'] and d['prior_retry_mean']==5.
    for sec in [20,30,40]: last=h.observe('a',f'2026-01-01T00:00:{sec}Z',{})
    assert last['count_is_lower_bound'] and last['observed_sessions_5min']==2
    h.observe('b','',{});h.observe('c','',{});assert len(h.state)==2 and h.evictions==1
    assert h.observe('a','',{})['cold_start']
    assert all('account' not in key for key in a)


def test_behavior_future_input_cannot_rewrite_prefix():
    rows=[('2026-01-01T00:00:00Z',1.),('2026-01-01T00:01:00Z',3.)]
    def emit(extra):
        h=BehaviorHistory();return [h.observe('a',ts,{'retry_count':v}) for ts,v in rows+extra]
    assert emit([])==emit([('2026-01-01T00:02:00Z',999.)])[:2]


@pytest.mark.parametrize('timestamp,missing',[
    ('2026-01-01T01:00:00+01:00',False),('2026-01-01t00:00:00z',False),
    (' 2026-01-01T00:00:00Z ',False),('2026-01-01 00:00:00+00:00',True),
    ('2026-01-01T00:00:00',True),('2026-02-30T00:00:00Z',True),('',True)])
def test_behavior_reuses_exact_production_timestamp_acceptance(timestamp,missing):
    result=BehaviorHistory().observe('a',timestamp,{})
    assert result['missing_timestamp'] is missing


def test_optional_failure_isolated_and_primary_flush_still_occurs(loaded,tmp_path):
    outcome=process_record(RawRecord(1,valid()),IdentityPolicy()); advisory=Advisory(DirectInference(loaded))
    sink=AdvisorySink(tmp_path/'scores.csv',advisory)
    with patch('fraud_pipeline.extension_replay.explain',side_effect=RuntimeError('optional')):
        sink.emit(outcome,.25)
    assert read_rows(tmp_path/'scores.csv')[0]['risk_score']=='.25' or read_rows(tmp_path/'scores.csv')[0]['risk_score']=='0.25'
    assert advisory.failures=={'explanation':1} and advisory.count==1
    sink.emit(replace(outcome,record_index=2),.25);sink.close()
    assert len(read_rows(tmp_path/'scores.csv'))==2 and advisory.failures=={'explanation':1}


def test_primary_sink_failure_is_not_swallowed(loaded,tmp_path):
    a=Advisory(loaded);s=AdvisorySink(tmp_path/'scores.csv',a);s.handle.close()
    with pytest.raises(ValueError):s.emit(process_record(RawRecord(1,valid()),IdentityPolicy()),.25)
    assert a.count==1 # Advisory observation explicitly does not assert terminal delivery.
    s.close()


def test_advisory_precedes_primary_flush_for_unchanged_c6(loaded,tmp_path):
    advisory=Advisory(loaded);sink=AdvisorySink(tmp_path/'scores.csv',advisory)
    outcome=process_record(RawRecord(1,valid()),IdentityPolicy());observed=[]
    original=advisory.observe
    def inspect(*args):
        assert read_rows(tmp_path/'scores.csv')==[]
        original(*args);observed.append('advisory')
    with patch.object(advisory,'observe',side_effect=inspect):sink.emit(outcome,.25)
    assert observed==['advisory'] and len(read_rows(tmp_path/'scores.csv'))==1
    assert json.loads((tmp_path/'extensions.jsonl').read_text())['terminal_delivery']=='not_asserted'
    sink.close()


def test_optional_open_failure_core_csv_still_works(loaded,tmp_path):
    (tmp_path/'extensions.jsonl').mkdir()
    a=Advisory(loaded);s=AdvisorySink(tmp_path/'scores.csv',a)
    s.emit(process_record(RawRecord(1,valid()),IdentityPolicy()),.25);s.close()
    assert len(read_rows(tmp_path/'scores.csv'))==1 and a.failures=={'sidecar':1}


@pytest.mark.parametrize('direct,sidecars',[(False,False),(True,False),(True,True)])
def test_actual_release_experimental_replay_parity(tmp_path,direct,sidecars):
    source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    config=Config(input_path=source,run_dir=tmp_path/'run',queue_capacity=2,expected_record_count=9)
    result=replay(config,direct=direct,sidecars=sidecars)
    assert result.exit_code==3 and result.summary['counters']['scored']==5
    assert result.summary['counters']['failed']==4 and result.summary['artifact']['fitted_state_unchanged']
    assert all(result.summary['invariants'].values())
    if sidecars: assert len((tmp_path/'run/extensions.jsonl').read_text().splitlines())==9


def test_no_fitting_in_extension_replay(tmp_path):
    from contextlib import ExitStack
    from sklearn.preprocessing import StandardScaler,OneHotEncoder
    from fraud_pipeline.preprocessing import ModelPreprocessor
    source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    def forbidden(*a,**kw):raise AssertionError('Fit during serving')
    with ExitStack() as stack:
        for cls in (LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor,MajorPreprocessor,ReferenceNovelty,WindowMonitor):
            for name in ('fit','fit_transform','partial_fit'):
                if hasattr(cls,name):stack.enter_context(patch.object(cls,name,forbidden))
        result=replay(Config(input_path=source,run_dir=tmp_path/'run'),direct=True,sidecars=True)
    assert result.exit_code==3 and result.summary['artifact']['fitted_state_unchanged']


def test_quality_warning_uses_all_terminal_rows_and_no_scores():
    frame=canonical_frame([extract_record(valid())]*128)
    monitor=WindowMonitor(128,64,32).fit(frame,np.zeros(128),np.zeros(128))
    checks=[]
    for _ in range(128):
        result=monitor.observe(None,None,None,'failed')
        if result is not None:checks.append(result)
    assert checks[-1]['eligible_support']==0 and checks[-1]['quality']=={'failed':128}
    assert 'data_quality' in checks[1]['alerts']


def test_context_reuse_requires_identical_validated_outcome(loaded,tmp_path):
    direct=DirectInference(loaded);outcome=process_record(RawRecord(1,valid()),IdentityPolicy())
    score=direct.score_outcome(outcome);state=joblib.hash(loaded.inference)
    ref=canonical_frame([outcome.features]*128);profile={'novelty':ReferenceNovelty().fit(ref,ref),'risk_median':.5,
        'monitor':WindowMonitor().fit(ref,np.zeros(128),np.zeros(128))}
    advisory=Advisory(direct,profile);advisory.open(tmp_path/'extensions.jsonl')
    # Same-record witness means no repeated public validation/transform; core already
    # validated all69 slots. A distinct outcome must take the public validating path.
    with (patch.object(direct,'transform',side_effect=AssertionError('repeat transform')),
          patch.object(profile['novelty'],'evaluate',side_effect=AssertionError('repeat validation'))):
        advisory.observe(outcome,score)
    assert advisory.failures=={} and state==joblib.hash(loaded.inference)
    other=replace(outcome,record_index=2)
    with patch.object(profile['novelty'],'evaluate',wraps=profile['novelty'].evaluate) as spy:
        advisory.observe(other,score);spy.assert_called_once()
    advisory.close()
    bad=process_record(RawRecord(3,blank()),IdentityPolicy())
    with pytest.raises(ValueError):direct.score_outcome(bad)
    assert direct._last_validated is None


def test_optional_unexpected_dispatch_failure_is_contained(loaded,tmp_path):
    advisory=Advisory(loaded);sink=AdvisorySink(tmp_path/'scores.csv',advisory)
    outcome=process_record(RawRecord(1,valid()),IdentityPolicy())
    with patch.object(advisory,'observe',side_effect=RuntimeError('unexpected optional bug')) as spy:
        sink.emit(outcome,.25);sink.emit(replace(outcome,record_index=2),.25)
        spy.assert_called_once()
    sink.close();assert len(read_rows(tmp_path/'scores.csv'))==2 and advisory.failures=={'advisory':1}


def test_concurrent_primary_and_optional_close_preserves_root(loaded,tmp_path):
    from fraud_pipeline.stream_output import CsvSink
    advisory=Advisory(loaded);sink=AdvisorySink(tmp_path/'scores.csv',advisory)
    with (patch.object(CsvSink,'close',side_effect=OSError('primary')),
          patch.object(advisory,'close',side_effect=RuntimeError('secondary'))):
        with pytest.raises(OSError,match='primary'):sink.close()
    assert advisory.failures=={'optional_close':1}
    sink.handle.close();advisory.close()


def test_optional_diagnostic_failure_cannot_escape(loaded):
    advisory=Advisory(loaded)
    with patch('fraud_pipeline.extension_replay.sys.stderr',new=SimpleNamespace(write=lambda *a: (_ for _ in ()).throw(OSError('log')))):
        advisory.failure('novelty',RuntimeError())
    assert advisory.failures=={'novelty':1,'optional_diagnostic_write':1}


def test_optional_replay_graceful_stop_before_acceptance(tmp_path):
    source=tmp_path/'input.csv';write_csv(source,synthetic_cases())
    result=replay(Config(input_path=source,run_dir=tmp_path/'run'),direct=True,sidecars=True,stop_requested=lambda:True)
    assert result.exit_code==130 and not result.summary['completion']['eof']
    assert result.summary['counters']['accepted']==result.summary['counters']['finalized']==0
    assert all(result.summary['invariants'].values())
