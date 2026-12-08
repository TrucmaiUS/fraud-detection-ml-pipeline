"""Independent synthetic acceptance cases for production T03-T07/E05/E12."""

import csv
import math

import numpy as np
import pandas as pd
import pytest

from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import (
    CATEGORICAL, FEATURE_NAMES, NUMERIC, SENSOR_FEATURES, STREAM_COLUMNS, TIME_FEATURES,
    SchemaInvariantError, canonical_frame, feature_names_for, load_contract, validate_frame,
)
from fraud_pipeline.validation import (
    IdentityPolicy, InputSystemError, RawRecord, TrainingMetadataError,
    extract_dataset, process_record, read_csv, validate_header,
)


def blank(**changes):
    record = dict.fromkeys(STREAM_COLUMNS, "")
    record.update(session_id="synthetic-session", account_id="synthetic-account")
    record.update(changes)
    return record


def valid(**changes):
    record = {
        "session_id": "synthetic-session", "account_id": "synthetic-account",
        "event_ts": "2026-12-07T06:30:00Z", "sensor_payload": '{"accel":{"mean":0,"var":2,"n":3}}',
        "granted_permissions": "camera;loc.fine", "client_ua": "GCApp/4.6.6 (os_a; build=stable)",
        "handshake_ms": "5", "retry_count": "0", "sensor_consistency": "",
        "session_duration_s": "12", "scan_duration_ms": "4", "visible_network_count": "2",
        "battery_level": "", "storage_free_ratio": "0.5", "ram_used_ratio": "0.7",
        "process_count": "8", "step_ratio": "0.2", "hour_of_day": "23",
        "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
        "noise_a": "-2", "noise_b": "0", "noise_c": "3",
    }
    record.update(changes)
    return record


def values(result):
    return dict(zip(FEATURE_NAMES, result.values))


def write_csv(tmp_path, rows, header=STREAM_COLUMNS):
    path = tmp_path / "synthetic.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_explicit_schema_order_types_and_provenance():
    expected = (
        "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s", "scan_duration_ms",
        "visible_network_count", "battery_level", "storage_free_ratio", "ram_used_ratio", "process_count",
        "step_ratio", "hour_of_day", "noise_a", "noise_b", "noise_c", "connection_type", "os_family",
        "app_build_channel", "sensor_count", "sensor_present_accel", "sensor_present_gyro", "sensor_present_grav",
        "sensor_present_rot", "sensor_present_mag", "sensor_present_prox", "sensor_present_baro", "sensor_present_light",
        "sensor_accel_mean", "sensor_accel_var", "sensor_accel_n", "sensor_gyro_mean", "sensor_gyro_var", "sensor_gyro_n",
        "sensor_grav_mean", "sensor_grav_var", "sensor_grav_n", "sensor_rot_mean", "sensor_rot_var", "sensor_rot_n",
        "sensor_mag_mean", "sensor_mag_var", "sensor_mag_n", "sensor_prox_mean", "sensor_prox_var", "sensor_prox_n",
        "sensor_baro_mean", "sensor_baro_var", "sensor_baro_n", "sensor_light_mean", "sensor_light_var", "sensor_light_n",
        "event_utc_hour_sin", "event_utc_hour_cos", "event_utc_weekday_sin", "event_utc_weekday_cos",
        "permission_accounts", "permission_camera", "permission_contacts", "permission_loc_coarse", "permission_loc_fine",
        "permission_net_state", "permission_phone_state", "permission_sms", "permission_storage_read", "permission_wifi_state",
        "permission_count", "ua_major", "ua_minor", "ua_patch",
    )
    assert FEATURE_NAMES == expected
    schema = load_contract()
    assert schema["schema_version"] == "1.0.0"
    assert len(NUMERIC) == 66 and len(CATEGORICAL) == 3
    frame = canonical_frame([extract_record(valid())])
    assert tuple(frame.columns) == expected
    assert set(str(frame[n].dtype) for n in NUMERIC) == {"float64"}
    assert all(isinstance(frame[n].dtype, pd.StringDtype) for n in CATEGORICAL)
    assert all(f["source"] not in {"label", "session_id", "account_id", "issue_codes"} for f in schema["features"])
    for polluted in (frame.assign(label=1), frame.iloc[:, ::-1], frame.assign(handshake_ms=frame.handshake_ms.astype("float32"))):
        with pytest.raises(SchemaInvariantError):
            validate_frame(polluted)


@pytest.mark.parametrize("change", [lambda h: h[:-1], lambda h: h + ["label"], lambda h: h[:-1] + [h[0]], lambda h: h + ["extra"]])
def test_dataset_header_rejected(change):
    with pytest.raises(InputSystemError):
        validate_header(change(list(STREAM_COLUMNS)))


def test_reorder_boundary_failure_and_original_order(tmp_path):
    header = tuple(reversed(STREAM_COLUMNS))
    rows = [[valid()[n] for n in header], ["wrong", "width"], [valid(session_id="next")[n] for n in header]]
    path = write_csv(tmp_path, rows, header)
    frame, ledger = extract_dataset(path)
    assert [r.record_index for r in ledger] == [1, 2, 3]
    assert [r.quality for r in ledger] == ["clean", "failed", "clean"]
    assert ledger[1].issue_codes == ("record_width",) and ledger[1].session_id is None
    assert frame.index.tolist() == [0, 1, 2] and frame.iloc[1].isna().all()
    pd.testing.assert_frame_equal(frame.iloc[[0]].reset_index(drop=True), canonical_frame([extract_record(valid())]))


def test_lost_csv_boundary_is_fatal(tmp_path):
    path = write_csv(tmp_path, [])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('"unterminated\n')
    with pytest.raises(InputSystemError, match="boundaries"):
        list(read_csv(path))


def test_original_identity_first_failure_reserves_exact_string():
    policy = IdentityPolicy()
    failed_first = process_record(RawRecord(1, blank(session_id="  SAME  ")), policy)
    duplicate = process_record(RawRecord(2, valid(session_id="  SAME  ")), policy)
    trimmed_other = process_record(RawRecord(3, valid(session_id="SAME")), policy)
    assert failed_first.quality == "failed" and failed_first.session_id == "  SAME  "
    assert duplicate.quality == "failed" and "duplicate_identity" in duplicate.issue_codes
    assert trimmed_other.eligible
    assert process_record(RawRecord(4, valid(session_id=" \t")), policy).eligible is False
    assert process_record(RawRecord(5, valid(session_id=None)), policy).eligible is False


@pytest.mark.parametrize("target", ["", "2", "0.0", "True"])
def test_invalid_training_metadata_never_changes_partition(target):
    with pytest.raises(TrainingMetadataError):
        process_record(RawRecord(1, {**valid(), "label": target}), IdentityPolicy(), True)
    with pytest.raises(TrainingMetadataError):
        process_record(RawRecord(1, {**valid(account_id=""), "label": "1"}), IdentityPolicy(), True)


@pytest.mark.parametrize("raw,expected,state", [("0", 0.0, "OBSERVED_VALID"), (" \t", None, "MISSING"),
    ("N/A", None, "MALFORMED"), ("-", None, "MALFORMED"), ("NaN", None, "MALFORMED"),
    ("Infinity", None, "MALFORMED"), ("1e999", None, "MALFORMED"), ("1_000", None, "MALFORMED"),
    ("True", None, "MALFORMED"), ("-0.1", None, "MALFORMED"), ("2e2", 200.0, "OBSERVED_VALID")])
def test_numeric_missing_malformed_and_zero(raw, expected, state):
    result = extract_record(blank(handshake_ms=raw))
    assert result.states["handshake_ms"] == state
    actual = values(result)["handshake_ms"]
    assert math.isnan(actual) if expected is None else actual == expected


@pytest.mark.parametrize("raw,expected", [("2.0", 2.0), ("2e1", 20.0), ("9007199254740991", 9007199254740991.0),
    ("9007199254740992", None), ("9007199254740990.5", None), ("1.0000000000000000001", None),
    ("2.5", None), ("-1", None)])
def test_exact_count_guard_precedes_float_conversion(raw, expected):
    for field in ("retry_count", "visible_network_count", "process_count"):
        result = extract_record(blank(**{field: raw}))
        actual = values(result)[field]
        assert math.isnan(actual) if expected is None else actual == expected


def test_expected_missing_and_no_unsupported_business_limits():
    outcome = process_record(RawRecord(1, valid()), IdentityPolicy())
    assert outcome.quality == "clean"
    assert outcome.features.states["battery_level"] == "MISSING"
    result = extract_record(valid(battery_level="-5", storage_free_ratio="9", sensor_consistency="-4", noise_c="-9"))
    assert values(result)["battery_level"] == -5 and values(result)["storage_free_ratio"] == 9
    assert "malformed:sensor_consistency" not in result.issue_codes
    assert process_record(RawRecord(1, valid(handshake_ms="")), IdentityPolicy()).quality == "recovered"


@pytest.mark.parametrize("raw", ["24", "-1", "2.5", "0.00000000000000000001"])
def test_structured_hour_constraint(raw):
    assert math.isnan(values(extract_record(blank(hour_of_day=raw)))["hour_of_day"])


@pytest.mark.parametrize("raw,state", [("", "MISSING"), ('{"accel":', "INVALID"), ("[]", "INVALID"),
    ("null", "INVALID"), ("42", "INVALID"), ('{"accel":{"mean":NaN}}', "INVALID"),
    ('{"mystery":Infinity}', "INVALID"), ('{"mystery":-Infinity}', "INVALID")])
def test_invalid_sensor_has_no_invented_coverage(raw, state):
    result = extract_record(blank(sensor_payload=raw))
    assert result.states["sensor_payload"] == state
    assert all(math.isnan(values(result)[n]) for n in SENSOR_FEATURES)
    assert not result.has_substantive_information


def test_empty_unknown_only_and_absent_are_distinct():
    empty = extract_record(blank(sensor_payload="{}"))
    unknown = extract_record(blank(sensor_payload='{"future":{}}'))
    np.testing.assert_equal(empty.values, unknown.values)
    assert empty.states["sensor_payload"] == "VALID_EMPTY" and empty.has_substantive_information
    assert unknown.states["sensor_payload"] == "UNKNOWN_ONLY" and not unknown.has_substantive_information
    assert values(empty)["sensor_count"] == 0 and values(empty)["sensor_present_accel"] == 0
    assert empty.states["sensor_accel_mean"] == "ABSENT"
    present = extract_record(blank(sensor_payload='{"accel":{}}'))
    assert present.has_substantive_information and values(present)["sensor_count"] == 1
    assert values(present)["sensor_present_accel"] == 1 and present.states["sensor_accel_mean"] == "MISSING"


@pytest.mark.parametrize("nested", ["null", "[]", '"value"', "4", "true"])
def test_wrong_nested_type_retains_recognized_presence(nested):
    result = extract_record(blank(sensor_payload='{"accel":'+nested+',"gyro":{"mean":5,"var":0,"n":0}}'))
    got = values(result)
    assert got["sensor_count"] == 2 and got["sensor_present_accel"] == 1
    assert math.isnan(got["sensor_accel_mean"]) and got["sensor_gyro_mean"] == 5
    assert got["sensor_gyro_var"] == got["sensor_gyro_n"] == 0


def test_independent_partial_recovery_and_overflow():
    result = extract_record(blank(sensor_payload='{"accel":{"mean":0,"var":-1,"n":3.5},"gyro":{"mean":1e999,"var":2,"n":4},"future":{}}'))
    got = values(result)
    assert got["sensor_count"] == 2 and got["sensor_accel_mean"] == 0
    assert math.isnan(got["sensor_accel_var"]) and math.isnan(got["sensor_accel_n"])
    assert math.isnan(got["sensor_gyro_mean"]) and got["sensor_gyro_var"] == 2 and got["sensor_gyro_n"] == 4
    assert got["sensor_count"] == sum(got[f"sensor_present_{s}"] for s in ("accel", "gyro", "grav", "rot", "mag", "prox", "baro", "light"))


@pytest.mark.parametrize("stat,raw", [("mean", "true"), ("var", '"2"'), ("n", "9007199254740990.5"),
    ("n", "9007199254740992"), ("mean", "null"), ("mean", "[]"), ("n", "-1")])
def test_sensor_strict_measurement_types(stat, raw):
    payload = '{"accel":{"mean":1,"var":2,"n":3}}'
    # Replace one literal, independently of the extractor's numeric implementation.
    target = {"mean": '"mean":1', "var": '"var":2', "n": '"n":3'}[stat]
    payload = payload.replace(target, f'"{stat}":{raw}')
    assert math.isnan(values(extract_record(blank(sensor_payload=payload)))[f"sensor_accel_{stat}"])


def test_duplicate_key_ambiguity_never_selects_first_or_last():
    outer = extract_record(blank(sensor_payload='{"accel":{"mean":1},"accel":{"mean":9},"gyro":{"mean":7,"var":1,"n":2}}'))
    assert values(outer)["sensor_count"] == 2
    assert all(math.isnan(values(outer)[f"sensor_accel_{s}"]) for s in ("mean", "var", "n"))
    assert values(outer)["sensor_gyro_mean"] == 7
    nested = extract_record(blank(sensor_payload='{"accel":{"mean":1,"mean":9,"var":2,"n":3,"extra":4}}'))
    assert math.isnan(values(nested)["sensor_accel_mean"])
    assert values(nested)["sensor_accel_var"] == 2 and values(nested)["sensor_accel_n"] == 3
    assert nested.states["sensor_accel_mean"] == "AMBIGUOUS"


@pytest.mark.parametrize("raw", ["2026-12-07T06:30:00Z", "2026-12-07t06:59:59z", "2026-12-07T08:30:00+02:00"])
def test_utc_hour_monday_and_source_independence(raw):
    got = values(extract_record(blank(event_ts=raw, hour_of_day="23")))
    assert got["event_utc_hour_sin"] == pytest.approx(1)
    assert got["event_utc_hour_cos"] == pytest.approx(0, abs=1e-15)
    assert got["event_utc_weekday_sin"] == 0 and got["event_utc_weekday_cos"] == 1
    assert got["hour_of_day"] == 23


def test_utc_day_boundary_sunday_period():
    got = values(extract_record(blank(event_ts="2026-12-07T00:30:00+01:00")))
    assert got["event_utc_hour_sin"] == pytest.approx(-0.2588190451025207)
    assert got["event_utc_hour_cos"] == pytest.approx(0.9659258262890683)
    assert got["event_utc_weekday_sin"] == pytest.approx(-0.7818314824680299)
    assert got["event_utc_weekday_cos"] == pytest.approx(0.6234898018587334)


@pytest.mark.parametrize("raw", ["", "2026-12-07T06:30:00", "2026-02-30T00:00:00Z", "2026-12-07 00:00:00Z",
    "2026-12-07T24:00:00Z", "2026-12-07T00:00:00+00:60", "2026-12-07T00:00:00+24:00", "garbage"])
def test_invalid_time_does_not_fill_from_structured_hour(raw):
    result = extract_record(blank(event_ts=raw, hour_of_day="6"))
    assert all(math.isnan(values(result)[n]) for n in TIME_FEATURES)
    assert values(result)["hour_of_day"] == 6


def test_permission_order_dedup_unknown_count_and_grammar():
    a = extract_record(blank(granted_permissions="Camera; loc.fine;CAMERA;future.token_2"))
    b = extract_record(blank(granted_permissions="future.token_2;camera;loc.fine"))
    np.testing.assert_equal(a.values, b.values)
    got = values(a)
    assert got["permission_count"] == 3 and got["permission_camera"] == got["permission_loc_fine"] == 1
    assert got["permission_accounts"] == 0 and a.has_substantive_information
    mixed = extract_record(blank(granted_permissions="camera;bad..token;;some token;bad!"))
    assert values(mixed)["permission_count"] == 1 and mixed.has_substantive_information
    assert "malformed:granted_permissions.tokens" in mixed.issue_codes


@pytest.mark.parametrize("raw,state", [("", "MISSING"), ("  \t", "MISSING"), (";;", "NO_VALID_TOKENS"),
    (".bad;bad.;bad__name;bad\nname", "NO_VALID_TOKENS")])
def test_no_valid_permission_is_not_zero_set(raw, state):
    result = extract_record(blank(granted_permissions=raw))
    assert result.states["granted_permissions"] == state
    assert math.isnan(values(result)["permission_count"]) and not result.has_substantive_information


def test_unknown_only_permission_not_substantive_even_with_positive_count():
    result = extract_record(blank(granted_permissions="future.one;future.two"))
    assert values(result)["permission_count"] == 2 and not result.has_substantive_information
    assert result.states["granted_permissions"] == "UNKNOWN_ONLY"


@pytest.mark.parametrize("ua", ["GCApp/4.6.6 (os_a; build=stable)", "gcapp-4.6.6-STABLE os_a", "OS_A GCApp v4.6.6 [stable]",
    "\t OS_A\t GCApp   v4.6.6 [STABLE] \t"])
def test_ua_three_formats_versions_only(ua):
    result = extract_record(valid(client_ua=ua))
    assert [values(result)[n] for n in ("ua_major", "ua_minor", "ua_patch")] == [4, 6, 6]
    assert result.ua_metadata == {"os": "os_a", "channel": "stable"}
    assert not result.issue_codes


@pytest.mark.parametrize("ua", ["", "GCApp/4.6 (os_a; build=stable)", "GCApp/-1.2.3 (os_a; build=stable)",
    "GCApp/4.2.3.9 (os_a; build=stable)", "GCApp/9007199254740992.2.3 (os_a; build=stable)", "something"])
def test_ua_no_heuristic_version_guess(ua):
    result = extract_record(blank(client_ua=ua))
    assert all(math.isnan(values(result)[n]) for n in ("ua_major", "ua_minor", "ua_patch"))
    assert not result.has_substantive_information


def test_ua_conflicts_unknown_and_no_cross_source_fill():
    result = extract_record(valid(client_ua="GCApp/1.2.3 (future_os; build=nightly)"))
    assert values(result)["os_family"] == "os_a" and values(result)["app_build_channel"] == "stable"
    assert values(result)["ua_major"] == 1
    assert "conflict:client_ua.os" in result.issue_codes and "unknown:client_ua.channel" in result.issue_codes
    missing = extract_record(blank(client_ua="GCApp/1.2.3 (os_a; build=stable)"))
    assert values(missing)["os_family"] is None and values(missing)["app_build_channel"] is None
    assert missing.has_substantive_information
    structured = extract_record(blank(os_family="OS_B", client_ua="unrecognized"))
    assert values(structured)["os_family"] == "os_b" and math.isnan(values(structured)["ua_major"])


@pytest.mark.parametrize("changes,eligible", [({}, False), ({"handshake_ms": "0"}, True), ({"os_family": "os_b"}, True),
    ({"connection_type": "unknown"}, False), ({"os_family": "future_os"}, False), ({"sensor_payload": "{}"}, True),
    ({"sensor_payload": '{"new":{}}'}, False), ({"sensor_payload": '{"accel":null}'}, True),
    ({"granted_permissions": "new.token"}, False), ({"granted_permissions": "camera;;"}, True),
    ({"event_ts": "2026-12-07T00:00:00Z"}, True), ({"handshake_ms": "N/A", "retry_count": "-"}, False)])
def test_pre_imputation_eligibility_counterexamples(changes, eligible):
    result = process_record(RawRecord(1, blank(**changes)), IdentityPolicy())
    assert result.eligible is eligible
    if not eligible:
        assert result.quality == "failed"


def test_metadata_label_identity_and_repeated_calls_cannot_change_features():
    row = valid()
    a = extract_record(row)
    b = extract_record(valid(session_id="different", account_id="another"))
    pd.testing.assert_frame_equal(canonical_frame([a]), canonical_frame([b]))
    pd.testing.assert_frame_equal(canonical_frame([a]), canonical_frame([extract_record(row)]))
    training = process_record(RawRecord(1, {**row, "label": "1"}), IdentityPolicy(), True)
    serving = process_record(RawRecord(1, row), IdentityPolicy())
    assert training.features.states == serving.features.states
    assert training.eligible == serving.eligible
    pd.testing.assert_frame_equal(canonical_frame([training.features]), canonical_frame([serving.features]))
    assert row == valid()  # Extraction did not mutate the raw record.


def test_batch_and_single_training_serving_path_with_reorder(tmp_path):
    rows = [valid(session_id="one"), valid(session_id="two", sensor_payload="bad", event_ts="", retry_count="-")]
    header = tuple(reversed(STREAM_COLUMNS + ("label",)))
    path = write_csv(tmp_path, [[{**r, "label": str(i)}[n] for n in header] for i, r in enumerate(rows)], header)
    batch, outcomes = extract_dataset(path, True)
    for i, row in enumerate(rows):
        single = process_record(RawRecord(i+1, row), IdentityPolicy())
        pd.testing.assert_frame_equal(batch.iloc[[i]], canonical_frame([single.features], index=[i]))
        assert outcomes[i].features.states == single.features.states and outcomes[i].eligible == single.eligible


def test_invariants_are_not_caught_as_recoverable_record_errors(monkeypatch):
    import fraud_pipeline.validation as validation
    def bug(record):
        raise RuntimeError("synthetic implementation bug")
    monkeypatch.setattr(validation, "extract_record", bug)
    with pytest.raises(RuntimeError, match="implementation bug"):
        process_record(RawRecord(1, valid()), IdentityPolicy())


def test_only_approved_static_ablation_mappings():
    assert [len(feature_names_for(f"F0{i}")) for i in range(6)] == [18, 69, 36, 65, 58, 66]
    assert "sensor_consistency" in feature_names_for("F02")
    assert "hour_of_day" in feature_names_for("F03")
    assert "os_family" in feature_names_for("F05")
    with pytest.raises(ValueError):
        feature_names_for("F06")


@pytest.mark.parametrize("raw,canonical,state", [(" WIFI ", "wifi", "OBSERVED_VALID"), ("new_network", "new_network", "UNKNOWN"),
    ("unknown", "unknown", "UNINFORMATIVE_UNKNOWN"), ("bad-token", None, "MALFORMED"),
    ("wıfi", None, "MALFORMED"), ("", None, "MISSING")])
def test_structured_category_exact_ascii_policy(raw, canonical, state):
    result = extract_record(blank(connection_type=raw))
    assert values(result)["connection_type"] == canonical and result.states["connection_type"] == state


def test_all_eight_sensor_measurement_paths_independently_specified():
    result = extract_record(blank(sensor_payload='{"accel":{"mean":1,"var":11,"n":21},"gyro":{"mean":2,"var":12,"n":22},"grav":{"mean":3,"var":13,"n":23},"rot":{"mean":4,"var":14,"n":24},"mag":{"mean":5,"var":15,"n":25},"prox":{"mean":6,"var":16,"n":26},"baro":{"mean":7,"var":17,"n":27},"light":{"mean":8,"var":18,"n":28}}'))
    got = values(result)
    assert got["sensor_count"] == 8
    expected = {"accel": [1, 11, 21], "gyro": [2, 12, 22], "grav": [3, 13, 23], "rot": [4, 14, 24],
                "mag": [5, 15, 25], "prox": [6, 16, 26], "baro": [7, 17, 27], "light": [8, 18, 28]}
    for sensor, measurements in expected.items():
        assert got[f"sensor_present_{sensor}"] == 1
        assert [got[f"sensor_{sensor}_{stat}"] for stat in ("mean", "var", "n")] == measurements


def test_canonical_invariant_failure_is_fatal_and_no_metadata_fallback():
    frame = canonical_frame([extract_record(valid())])
    corrupted = frame.copy()
    corrupted["sensor_count"] = 2.0
    with pytest.raises(SchemaInvariantError, match="coverage/count"):
        validate_frame(corrupted)
    corrupted = frame.copy()
    corrupted["retry_count"] = 1.5
    with pytest.raises(SchemaInvariantError, match="constraint"):
        validate_frame(corrupted)
    corrupted = frame.copy()
    corrupted["os_family"] = pd.array(["__MISSING__"], dtype=pd.StringDtype(storage="python"))
    with pytest.raises(SchemaInvariantError, match="category token"):
        validate_frame(corrupted)


def test_missing_inference_account_is_recoverable_metadata_only():
    result = process_record(RawRecord(1, valid(account_id="")), IdentityPolicy())
    assert result.eligible and result.quality == "recovered"
    assert result.issue_codes == ("unexpected_missing:account_id",)
    pd.testing.assert_frame_equal(canonical_frame([result.features]), canonical_frame([extract_record(valid())]))
