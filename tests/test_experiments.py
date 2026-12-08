"""Independent A10 metric/score/orchestration tests; no original data or classifier fitting."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.config import effective_parameters, estimator_for, load_config
from experiments.metrics import aggregate_folds, evaluate, recall_at_fpr_one_percent
from experiments.stage_a import ExperimentIntegrityError, fit_partition
from fraud_pipeline.inference import FittedInference, ScoreInvariantError, positive_class_scores, validate_scores


class FixedProbabilities:
    def __init__(self, probabilities, classes=(0, 1)):
        self.classes_ = np.asarray(classes)
        self.probabilities = probabilities

    def predict_proba(self, X):
        return self.probabilities


def test_reversed_positive_class_mapping_uses_fitted_classes():
    estimator = FixedProbabilities(np.array([[0.8, 0.2], [0.1, 0.9]]), classes=(1, 0))
    np.testing.assert_array_equal(positive_class_scores(estimator, np.zeros((2, 1))), [0.8, 0.1])


@pytest.mark.parametrize("classes", [(0,), (1,), (0, 2), (1, 1), ("0", "1"), (False, True)])
def test_invalid_class_mapping_is_system_failure(classes):
    with pytest.raises(ScoreInvariantError):
        positive_class_scores(FixedProbabilities(np.array([[0.2, 0.8]]), classes), np.zeros((1, 1)))


@pytest.mark.parametrize("probabilities", [np.array([0.2, 0.8]), np.array([[0.2, 0.8], [0.3, 0.7]]),
    np.array([[0.2, np.nan]]), np.array([[np.inf, 0.8]]), np.array([[0.2, 1.01]]),
    np.array([[-0.01, 0.8]]), np.array([[0, 1]]), np.array([["0.2", "0.8"]])])
def test_invalid_probability_output_is_never_coerced_or_clipped(probabilities):
    with pytest.raises(ScoreInvariantError):
        positive_class_scores(FixedProbabilities(probabilities), np.zeros((1, 1)))


def test_missing_fitted_state_or_probability_api_fails():
    with pytest.raises(ScoreInvariantError):
        positive_class_scores(SimpleNamespace(), np.zeros((1, 1)))
    with pytest.raises(ScoreInvariantError):
        positive_class_scores(SimpleNamespace(classes_=np.array([0, 1])), np.zeros((1, 1)))


def test_scores_require_float_vector_exact_length_and_allow_genuine_boundaries():
    np.testing.assert_array_equal(validate_scores(np.array([0., 1.]), 2), [0., 1.])
    for scores in (np.array([0, 1]), np.array([[0., 1.]]), np.array([0.]), np.array([0., np.inf])):
        with pytest.raises(ScoreInvariantError):
            validate_scores(scores, 2)


def test_ap_is_not_roc_auc_or_trapezoidal_pr_area():
    # Ranked labels 0,1,0,1: positive precisions 1/2 and 2/4 -> AP=1/2.
    # Only one of four positive-negative pairs is correctly ordered -> ROC-AUC=1/4.
    result = evaluate([0, 1, 0, 1], np.array([.9, .8, .7, .6]))
    assert result["average_precision"] == 0.5
    assert result["roc_auc"] == 0.25
    assert result["recall_at_fpr_le_0.01"]["status"] == "NOT_REPORTED"


def test_constant_prior_dummy_sanity():
    labels = np.array([1]*5 + [0]*100)
    scores = np.full(105, 0.2)  # A training prior can differ from validation prevalence.
    result = evaluate(labels, scores)
    assert result["average_precision"] == pytest.approx(5/105)
    assert result["roc_auc"] == 0.5
    diagnostic = result["recall_at_fpr_le_0.01"]
    assert diagnostic["recall"] == 0 and diagnostic["threshold"] == "+infinity"
    assert diagnostic["predict_none"] and diagnostic["threshold_candidates"] == 2


@pytest.mark.parametrize("negatives,allowed", [(100, True), (199, False), (200, True)])
def test_exact_integer_fpr_boundary_and_whole_ties(negatives, allowed):
    false_positives_in_tie = 1 if negatives == 100 else 2
    labels = np.array([1] + [0]*negatives)
    scores = np.array([.9] + [.9]*false_positives_in_tie + [.1]*(negatives-false_positives_in_tie))
    result = recall_at_fpr_one_percent(labels, scores)
    assert result["recall"] == (1 if allowed else 0)
    assert result["false_positives"] == (false_positives_in_tie if allowed else 0)
    assert result["fpr_resolution"] == 1/negatives
    assert result["threshold"] == (.9 if allowed else "+infinity")


def test_equal_scores_cannot_be_split_to_manufacture_feasible_recall():
    result = recall_at_fpr_one_percent([1]+[0]*100, np.array([.8]*3+[.1]*98))
    assert result["recall"] == 0 and result["false_positives"] == 0


def test_threshold_tiebreak_prefers_lower_fpr_and_then_higher_threshold():
    labels = np.array([1, 0]+[0]*99)
    scores = np.array([.9, .8]+[.1]*99)
    result = recall_at_fpr_one_percent(labels, scores)
    assert result["recall"] == 1 and result["false_positives"] == 0 and result["threshold"] == .9
    # At recall zero and FP zero, predict-none beats any lower threshold.
    result = recall_at_fpr_one_percent([0]*100+[1], np.array([.9]*100+[.1]))
    assert result["predict_none"]


@pytest.mark.parametrize("labels", [[1]+[0]*99, [0]*100, [1]*100, []])
def test_diagnostic_insufficient_support_is_explicit(labels):
    result = recall_at_fpr_one_percent(labels, np.full(len(labels), .5))
    assert result["status"] == "NOT_REPORTED" and result["recall"] is None and result["reason"]


def test_diagnostic_matches_independently_enumerated_candidates_on_tied_scores():
    labels = np.array([1, 0, 1, 0, 1]+[0]*200)
    scores = np.array([.9, .9, .8, .7, .6]+[.1]*200)
    # .9: TP1/FP1; .8: TP2/FP1; .7: TP2/FP2; .6: TP3/FP2 -> max recall1.
    result = recall_at_fpr_one_percent(labels, scores)
    assert result["threshold"] == .6 and result["true_positives"] == 3 and result["false_positives"] == 2
    assert result["threshold_candidates"] == 6


def rows():
    return [{"fold": i, "status": "PASS", "metrics": {"average_precision": value}} for i,value in [(1,.1),(2,.2),(3,.3)]]


def test_aggregate_unweighted_mean_sample_sd_not_ci():
    result = aggregate_folds(rows(), "average_precision")
    assert result["mean"] == pytest.approx(.2) and result["sample_sd_ddof1"] == pytest.approx(.1)


@pytest.mark.parametrize("problem", ["missing", "failed", "not_run", "nan", "missing_metric"])
def test_no_silent_omission_of_unavailable_fold(problem):
    items = rows()
    if problem == "missing": items.pop()
    if problem == "failed": items[2]["status"] = "FAIL"
    if problem == "not_run": items[2]["status"] = "NOT_RUN"
    if problem == "nan": items[2]["metrics"]["average_precision"] = float("nan")
    if problem == "missing_metric": items[2]["metrics"] = {}
    result = aggregate_folds(items, "average_precision")
    assert result["status"] == "NOT_REPORTED" and result["mean"] is None and result["sample_sd_ddof1"] is None


def test_duplicate_or_unexpected_fold_is_rejected():
    with pytest.raises(ValueError): aggregate_folds(rows()+[rows()[0]], "average_precision")
    bad = rows(); bad[0]["fold"] = 4
    with pytest.raises(ValueError): aggregate_folds(bad, "average_precision")


class SpyPreprocessor:
    def fit(self, frame):
        self.fit_indices = frame.index.tolist()
        self.mean = float(frame.signal.mean())
        return self

    def transform(self, frame):
        return frame[["signal"]].to_numpy(copy=True)


class SpyEstimator:
    def fit(self, matrix, labels):
        self.training_values = matrix.copy()
        self.training_labels = labels.copy()
        self.classes_ = np.array([1, 0])
        return self

    def predict_proba(self, matrix):
        return np.tile([.2, .8], (len(matrix), 1))


def test_exact_frozen_order_and_training_only_fit_with_heldout_negative_control():
    frame = pd.DataFrame({"signal": [10., 20., 30., 40.]})
    fold = {"train": [2, 0], "validation": [3, 1]}
    pre, est = SpyPreprocessor(), SpyEstimator()
    scores, integrity = fit_partition(frame, np.array([0, 1, 1, 0]), fold, pre, est)
    assert pre.fit_indices == [2, 0] and pre.mean == 20
    np.testing.assert_equal(est.training_values, [[30.], [10.]])
    np.testing.assert_equal(est.training_labels, [1, 0])
    np.testing.assert_equal(scores, [.2, .2])
    assert integrity["original_indices_preserved"]
    changed = frame.copy(); changed.loc[[1, 3], "signal"] = [999., -999.]
    other = SpyPreprocessor()
    fit_partition(changed, np.array([0, 1, 1, 0]), fold, other, SpyEstimator())
    assert other.mean == pre.mean and other.fit_indices == pre.fit_indices
    np.testing.assert_equal(frame.signal.to_numpy(), [10., 20., 30., 40.])


def test_orchestration_rejects_reindexed_or_overlapping_partitions():
    frame = pd.DataFrame({"signal": [1., 2.]}, index=[3, 4])
    with pytest.raises(ExperimentIntegrityError):
        fit_partition(frame, [0, 1], {"train":[0],"validation":[1]}, SpyPreprocessor(), SpyEstimator())
    with pytest.raises(ExperimentIntegrityError):
        fit_partition(frame.reset_index(drop=True), [0,1], {"train":[0],"validation":[0]}, SpyPreprocessor(), SpyEstimator())


def test_unexpected_estimator_failure_propagates_as_experiment_failure():
    class Broken(SpyEstimator):
        def fit(self, matrix, labels): raise RuntimeError("synthetic system failure")
    with pytest.raises(RuntimeError, match="system failure"):
        fit_partition(pd.DataFrame({"signal":[1.,2.]}), [0,1], {"train":[0],"validation":[1]}, SpyPreprocessor(), Broken())


def test_inference_interface_reuses_fitted_state_and_refuses_ineligible_outcomes():
    pre = SpyPreprocessor().fit(pd.DataFrame({"signal":[1.,3.]}))
    est = FixedProbabilities(np.array([[.8,.2]]))
    bundle = FittedInference(pre, est)
    np.testing.assert_equal(bundle.predict_canonical(pd.DataFrame({"signal":[100.]})), [.2])
    assert pre.mean == 2 and pre.fit_indices == [0,1]
    with pytest.raises(ValueError, match="Ineligible"):
        bundle.score_outcome(SimpleNamespace(eligible=False, features=None))


def test_fixed_a10_estimators_and_complete_effective_parameters_without_fit():
    config = load_config("configs/experiments.stage_a.v1.json")
    effective = effective_parameters(config)
    assert config["expected_classifier_fits"] == 15
    assert effective["M01"]["parameters"]["strategy"] == "prior"
    assert effective["M02"]["parameters"]["l1_ratio"] == 0 and effective["M02"]["parameters"]["max_iter"] == 1000
    assert "penalty" not in config["estimators"]["M02"]["parameters"]
    assert effective["M03"]["parameters"]["n_estimators"] == 100 and effective["M03"]["parameters"]["n_jobs"] == 1
    assert effective["M03"]["parameters"]["criterion"] == "gini"
    assert effective["M04"]["parameters"]["categorical_features"] is None and effective["M04"]["parameters"]["early_stopping"] is False
    assert effective["M08"]["parameters"]["hidden_layer_sizes"] == (64,32)
    assert effective["M08"]["parameters"]["batch_size"] == "auto" and effective["M08"]["parameters"]["early_stopping"] is False
    assert all(item["parameters"]["random_state"] == 42 for item in effective.values())
