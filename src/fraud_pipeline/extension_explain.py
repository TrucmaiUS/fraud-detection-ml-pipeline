"""Exact additive positive-class LR logit contributions; no causal interpretation."""
import numpy as np
from scipy.special import expit
from fraud_pipeline.schema import GROUPS


def explain(inference, matrix):
    estimator = inference.estimator
    if not np.array_equal(estimator.classes_, [0, 1]) or estimator.coef_.shape != (1, matrix.shape[1]):
        raise ValueError("Expected verified binary U01 Logistic Regression")
    contributions = matrix * estimator.coef_[0]
    intercept = float(estimator.intercept_[0])
    logits = contributions.sum(axis=1) + intercept
    np.testing.assert_allclose(logits, estimator.decision_function(matrix), rtol=1e-12, atol=1e-12)
    provenance = inference.preprocessor.manifest()["provenance"]
    groups = {}
    for i, entry in enumerate(provenance):
        name = GROUPS[entry["base_feature"]]
        groups.setdefault(name, np.zeros(len(matrix)))
        groups[name] += contributions[:, i]
    return {"intercept": intercept, "contributions": contributions,
            "groups": groups, "logit": logits, "score": expit(logits),
            "names": inference.preprocessor.get_feature_names_out().tolist(),
            "semantics": "Exact fitted classifier logit attribution, not causality or novelty attribution"}
