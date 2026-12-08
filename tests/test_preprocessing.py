"""Independent fold isolation, all-missing stability and transformed provenance tests."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from fraud_pipeline.features import extract_record
from fraud_pipeline.preprocessing import MISSING_CATEGORY, POLICIES, ModelPreprocessor
from fraud_pipeline.schema import CATEGORICAL, NUMERIC, canonical_frame, feature_names_for
from test_features import blank, valid


def train_frame():
    return canonical_frame([extract_record(valid(handshake_ms="2", sensor_payload="bad")),
                            extract_record(valid(handshake_ms="6", sensor_payload="bad", connection_type="cellular"))], index=[3, 9])


def test_versioned_policy_and_estimator_default_audit_without_fitting():
    config = json.loads(Path("configs/preprocessing.v1.json").read_text())
    assert config["models"] == POLICIES and config["canonical_schema_version"] == "1.0.0"
    # Instantiation/get_params only: no classifier fit or predictive output.
    assert HistGradientBoostingClassifier().get_params()["early_stopping"] == "auto"
    assert MLPClassifier().get_params()["early_stopping"] is False
    assert RandomForestClassifier().get_params()["oob_score"] is False
    assert "early_stopping" not in LogisticRegression().get_params()
    assert "early_stopping" not in DummyClassifier().get_params()


@pytest.mark.parametrize("model", ["M02", "M03", "M08"])
def test_fixed_66_unscaled_masks_and_independent_numeric_expectations(model):
    X = train_frame()
    pre = ModelPreprocessor(model).fit(X)
    names = pre.get_feature_names_out().tolist()
    assert names[66:132] == [f"missing__{n}" for n in NUMERIC]
    assert pre.statistics_[0] == 4
    held = canonical_frame([extract_record(valid(handshake_ms="", sensor_payload='{"accel":{"mean":17,"var":0,"n":2}}'))])
    result = pre.transform(held)[0]
    assert result[names.index("value__handshake_ms")] == (0 if model != "M03" else 4)
    assert result[names.index("missing__handshake_ms")] == 1
    assert result[names.index("missing__noise_b")] == 0
    assert result[names.index("missing__sensor_accel_mean")] == 0
    assert result[names.index("value__sensor_accel_mean")] == 17
    assert pre.statistics_[NUMERIC.index("sensor_accel_mean")] == 0
    assert set(result[66:132]) <= {0, 1}
    assert pre.scaler_ is None if model == "M03" else pre.scaler_.mean_[0] == 4


@pytest.mark.parametrize("model", ["M02", "M03", "M04", "M08"])
def test_missing_unseen_have_distinct_stable_category_representation(model):
    pre = ModelPreprocessor(model).fit(train_frame())
    held = canonical_frame([extract_record(valid(connection_type="")), extract_record(valid(connection_type="future_network"))])
    names = pre.get_feature_names_out().tolist()
    block = [i for i, n in enumerate(names) if n.startswith("category__connection_type__")]
    result = pre.transform(held)
    assert result[0, names.index(f"category__connection_type__{MISSING_CATEGORY}")] == 1
    assert result[0, block].sum() == 1 and result[1, block].sum() == 0
    assert set(pre.encoder_.categories_[0]) == {MISSING_CATEGORY, "wifi", "cellular"}
    assert result.shape[1] == len(names)


@pytest.mark.parametrize("model", ["M02", "M03", "M04", "M08"])
def test_all_missing_numeric_and_categorical_train_columns_keep_observed_heldout_values(model):
    X = canonical_frame([extract_record(blank(handshake_ms="0")), extract_record(blank(handshake_ms="2"))])
    pre = ModelPreprocessor(model).fit(X)
    held = canonical_frame([extract_record(valid(sensor_payload='{"accel":{"mean":9,"var":0,"n":4}}'))])
    names = pre.get_feature_names_out().tolist()
    result = pre.transform(held)
    assert result[0, names.index("value__sensor_accel_mean")] == 9
    assert result[0, names.index("value__sensor_accel_n")] == 4
    assert result.shape[1] == len(names)
    assert all(v.tolist() == [MISSING_CATEGORY] for v in pre.encoder_.categories_)
    assert result[0, names.index(f"category__connection_type__{MISSING_CATEGORY}")] == 0
    if model == "M04":
        assert pre.statistics_ is None and pre.scaler_ is None
        assert len([n for n in names if n.startswith("missing__")]) == 0
        absent = pre.transform(X)
        assert np.isnan(absent[:, names.index("value__sensor_accel_mean")]).all()
    else:
        assert pre.statistics_[NUMERIC.index("sensor_accel_mean")] == 0


@pytest.mark.parametrize("model", ["M01", "M02", "M03", "M04", "M08"])
def test_validation_only_perturbation_cannot_change_learned_state(model):
    training = train_frame()
    saved_train = training.copy(deep=True)
    validation = canonical_frame([extract_record(valid(handshake_ms="900", connection_type="future_network"))])
    changed_validation = canonical_frame([extract_record(valid(handshake_ms="9999", connection_type="another_future"))])
    # Independent negative control: two train fits separated by different held-out data.
    first = ModelPreprocessor(model).fit(training)
    state_before = pickle.dumps(first, protocol=5)
    first.transform(validation)
    first.transform(changed_validation)
    assert pickle.dumps(first, protocol=5) == state_before
    second = ModelPreprocessor(model).fit(saved_train)
    assert json.dumps(first.manifest(), sort_keys=True) == json.dumps(second.manifest(), sort_keys=True)
    pd.testing.assert_frame_equal(training, saved_train)
    assert training.index.tolist() == [3, 9]
    if model != "M01":
        assert first.statistics_ is None or first.statistics_[0] == 4
        assert "future_network" not in first.encoder_.categories_[0]


@pytest.mark.parametrize("model", ["M01", "M02", "M03", "M04", "M08"])
def test_batch_single_and_repeated_transform_parity_without_refit(model):
    pre = ModelPreprocessor(model).fit(train_frame())
    held = canonical_frame([extract_record(valid()), extract_record(valid(handshake_ms="N/A", event_ts=""))])
    np.testing.assert_equal(pre.transform(held), np.vstack([pre.transform(held.iloc[[i]]) for i in range(2)]))
    np.testing.assert_equal(pre.transform(held), pre.transform(held))
    assert pre.transform(held.iloc[:0]).shape == (0, len(pre.get_feature_names_out()))


@pytest.mark.parametrize("variant,dimension", [("F00", 18), ("F01", 69), ("F02", 36), ("F03", 65), ("F04", 58), ("F05", 66)])
def test_static_ablation_removes_all_transformed_dependencies(variant, dimension):
    names = feature_names_for(variant)
    assert len(names) == dimension
    # Synthetic preprocessing only, no predictive ablation experiment.
    pre = ModelPreprocessor("M02", variant).fit(train_frame().loc[:, names])
    manifest = pre.manifest()
    assert set(p["base_feature"] for p in manifest["provenance"]) == set(names)
    assert all(p["base_feature"] in names and p["source"] for p in manifest["provenance"])
    assert all("issue_codes" not in p["source"] for p in manifest["provenance"])


def test_dummy_minimal_compatible_input():
    pre = ModelPreprocessor("M01").fit(train_frame())
    assert pre.encoder_ is None and pre.scaler_ is None and pre.statistics_ is None
    np.testing.assert_equal(pre.transform(train_frame()), [[0.0], [0.0]])
    assert pre.get_feature_names_out().tolist() == ["dummy_input"]
