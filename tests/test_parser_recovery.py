"""Input-origin parsing failures stay local; fitted inference and fatal errors do not change."""
from dataclasses import replace
import math

import numpy as np
import pytest

from fraud_pipeline.features import extract_record, numeric_value
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.schema import FEATURE_NAMES
from fraud_pipeline.validation import IdentityPolicy, RawRecord, process_record
from test_features import blank, valid
from test_streaming import assert_counts, config, csv_rows, execute, write_csv


EXTREME = '{"accel":{"mean":1e9999999999999999999,"var":2,"n":3},"gyro":{"mean":7,"var":1,"n":4}}'
DEEP = '{"accel":' + '[' * 10000 + '0' + ']' * 10000 + '}'


def test_unrepresentable_number_preserves_nested_and_sensor_siblings():
    outcome = process_record(RawRecord(1, blank(sensor_payload=EXTREME)), IdentityPolicy())
    values = dict(zip(FEATURE_NAMES, outcome.features.values))
    assert math.isnan(values['sensor_accel_mean'])
    assert values['sensor_accel_var'] == 2 and values['sensor_accel_n'] == 3
    assert values['sensor_gyro_mean'] == 7 and values['sensor_count'] == 2
    assert outcome.features.states['sensor_accel_mean'] == 'MALFORMED'
    assert 'malformed:sensor_payload.accel.mean' in outcome.issue_codes
    assert outcome.eligible and outcome.quality == 'recovered'


@pytest.mark.parametrize('payload', [DEEP, '{"accel":'])
@pytest.mark.parametrize('other_source', [False, True])
def test_structural_failure_respects_other_sources_and_pre_imputation_eligibility(payload, other_source):
    row = blank(sensor_payload=payload, handshake_ms='0' if other_source else '')
    outcome = process_record(RawRecord(1, row), IdentityPolicy())
    assert outcome.features.states['sensor_payload'] == 'INVALID'
    assert 'malformed:sensor_payload' in outcome.issue_codes
    assert outcome.eligible is other_source
    assert outcome.quality == ('recovered' if other_source else 'failed')
    assert ('no_substantive_information' in outcome.issue_codes) is not other_source


@pytest.mark.parametrize('token,expected', [('9007199254740991', 9007199254740991.0),
    ('9007199254740992', None), ('1e9999999', None), ('-1e9999999', None),
    ('1e-9999999', None), ('1.0000000000000000001', None), ('2e1', 20.0)])
def test_count_bounds_do_not_depend_on_decimal_arithmetic_context(token, expected):
    value, state = numeric_value(token, integer=True)
    assert state == ('MALFORMED' if expected is None else 'OBSERVED_VALID')
    assert math.isnan(value) if expected is None else value == expected


def test_representable_numeric_boundaries_and_sensor_count_overflow():
    result = extract_record(valid(sensor_payload='{"accel":{"mean":0,"var":1.7976931348623157e308,"n":1e9999999}}'))
    values = dict(zip(FEATURE_NAMES, result.values))
    assert values['sensor_accel_mean'] == 0 and np.isfinite(values['sensor_accel_var'])
    assert math.isnan(values['sensor_accel_n'])
    assert 'malformed:sensor_payload.accel.n' in result.issue_codes
    ordinary = extract_record(valid())
    assert ordinary.issue_codes == ()


@pytest.mark.parametrize('error', [RuntimeError, AssertionError, TypeError])
def test_programming_errors_are_not_reclassified_as_bad_data(monkeypatch, error):
    def broken_decoder(*args, **kwargs):
        raise error('synthetic programming failure')
    monkeypatch.setattr('fraud_pipeline.features.json.loads', broken_decoder)
    with pytest.raises(error):
        extract_record(valid())


@pytest.mark.parametrize('model_relative', ['artifacts', 'artifacts/releases/ua-major-i00-v1'])
def test_damaged_record_continues_with_real_scores_and_exact_accounting(config, model_relative, monkeypatch):
    from fraud_pipeline.artifacts import ROOT
    from sklearn.linear_model import LogisticRegression
    from fraud_pipeline.preprocessing import ModelPreprocessor
    def forbidden(*args, **kwargs):
        raise AssertionError('No fitting during recovery regression')
    monkeypatch.setattr(LogisticRegression, 'fit', forbidden)
    monkeypatch.setattr(ModelPreprocessor, 'fit', forbidden)
    rows = [blank(session_id='synthetic-partial', sensor_payload=EXTREME),
            valid(session_id='synthetic-other-source', sensor_payload=DEEP),
            blank(session_id='synthetic-no-information', sensor_payload=DEEP),
            valid(session_id='synthetic-after-damage')]
    write_csv(config.input_path, rows)
    result = execute(replace(config, model_dir=ROOT/model_relative, expected_record_count=4))
    output = csv_rows(result)
    assert result.exit_code == 3 and result.summary['completion']['eof']
    assert result.summary['completion']['complete'] and result.summary['root_error'] is None
    assert [row['status'] for row in output] == ['recovered', 'recovered', 'failed', 'clean']
    assert output[2]['risk_score'] == ''
    assert all(0 <= float(output[i]['risk_score']) <= 1 for i in [0, 1, 3])
    loaded = load_release(ROOT/model_relative)
    expected = loaded.score_outcome(process_record(RawRecord(4, rows[3]), IdentityPolicy()))
    np.testing.assert_allclose(float(output[3]['risk_score']), expected, rtol=1e-12, atol=1e-12)
    counters = result.summary['counters']
    assert (counters['received'], counters['accepted'], counters['scored'], counters['failed'],
            counters['finalized'], counters['unfinalized']) == (4, 4, 3, 1, 4, 0)
    assert counters['scores_computed'] == 3 and counters['clean'] == 1 and counters['recovered'] == 2
    assert result.summary['queue']['pending'] == 0 and result.summary['artifact']['fitted_state_unchanged']
    assert_counts(result.summary)
