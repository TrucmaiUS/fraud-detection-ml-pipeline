"""Instantiate only the fixed A10 Stage A candidates and record complete defaults."""

from pathlib import Path
import json

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

CLASSES = {"M01": DummyClassifier, "M02": LogisticRegression, "M03": RandomForestClassifier,
           "M04": HistGradientBoostingClassifier, "M08": MLPClassifier}


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config["approval"] != "A10" or config["stage"] != "A" or config["imbalance"] != "I00"
            or config["features"] != "F01" or config["folds"] != [1, 2, 3]
            or config["model_order"] != list(CLASSES) or config["expected_classifier_fits"] != 15):
        raise ValueError("Only the authorized Stage A I00/F01 registry is executable")
    return config


def estimator_for(config, model_id):
    declaration = config["estimators"][model_id]
    if declaration["class"] != CLASSES[model_id].__name__:
        raise ValueError("Candidate class differs from the approved registry")
    parameters = declaration["parameters"].copy()
    if model_id == "M08":
        parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
    estimator = CLASSES[model_id](**parameters)
    effective = estimator.get_params(deep=True)
    if model_id in ("M04", "M08") and effective["early_stopping"] is not False:
        raise ValueError("Hidden internal validation/early stopping is forbidden")
    if model_id == "M04" and effective["categorical_features"] is not None:
        raise ValueError("HGB requires dense numeric input without categorical indices")
    return estimator


def effective_parameters(config):
    return {model: {"class": CLASSES[model].__name__, "parameters": estimator_for(config, model).get_params(deep=True)}
            for model in config["model_order"]}
