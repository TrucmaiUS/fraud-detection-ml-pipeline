"""Inference-only positive-class adapter and reusable fitted feature/model interface."""

from dataclasses import dataclass

import numpy as np

from fraud_pipeline.schema import canonical_frame


class ScoreInvariantError(RuntimeError):
    """Invalid estimator state/output: a system invariant, never a recoverable row issue."""


def validate_scores(scores, expected_rows):
    scores = np.asarray(scores)
    if scores.shape != (expected_rows,) or not np.issubdtype(scores.dtype, np.floating):
        raise ScoreInvariantError("Scores must be a floating vector with exactly one value per input row")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ScoreInvariantError("Positive-class scores must be finite and in [0,1]; clipping is forbidden")
    return scores


def positive_class_scores(estimator, transformed):
    classes = np.asarray(getattr(estimator, "classes_", None))
    if classes.shape != (2,) or classes.dtype.kind == "b" or set(classes.tolist()) != {0, 1}:
        raise ScoreInvariantError("Fitted estimator must expose the original binary classes 0 and 1")
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ScoreInvariantError("Fitted estimator requires a predict_proba interface")
    probabilities = np.asarray(estimator.predict_proba(transformed))
    if probabilities.shape != (len(transformed), 2) or not np.issubdtype(probabilities.dtype, np.floating):
        raise ScoreInvariantError("predict_proba must return a floating (rows,2) matrix")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ScoreInvariantError("Invalid predict_proba output; no replacement or clipping")
    positive_index = int(np.flatnonzero(classes == 1)[0])
    return validate_scores(probabilities[:, positive_index], len(transformed))


@dataclass
class FittedInference:
    """No fitting or training imports. Callers preserve eligibility and original row mapping."""

    preprocessor: object
    estimator: object

    def predict_canonical(self, frame):
        return positive_class_scores(self.estimator, self.preprocessor.transform(frame))

    def score_outcome(self, outcome):
        if not outcome.eligible or outcome.features is None:
            raise ValueError("Ineligible records cannot enter fitted inference")
        frame = canonical_frame([outcome.features])
        return float(self.predict_canonical(frame)[0])
