"""Experimental NumPy U01 transform. The existing schema validator remains authoritative."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_pipeline.candidate_fast import _typed_single_frame
from fraud_pipeline.inference import positive_class_scores
from fraud_pipeline.preprocessing import MISSING_CATEGORY
from fraud_pipeline.schema import validate_frame, SchemaInvariantError


class DirectInference:
    """Construct only after the strict versioned artifact loader has succeeded.

    No artifact loading, training, clipping, alternative eligibility or validation.
    Numeric operations deliberately follow StandardScaler's subtract-then-divide order.
    """

    def __init__(self, loaded):
        self.inference = loaded.inference
        self.manifest = loaded.manifest
        pre = self.inference.preprocessor
        if pre.representation != "major_numeric" or pre.base_.model_id != "M02" or pre.base_.variant != "F05":
            raise ValueError("Direct path supports the verified U01 LR contract only")
        self.numeric = tuple(pre.base_.numeric_names_)
        self.categories = tuple(pre.base_.categorical_names_)
        self.lookups = tuple({str(v): i for i, v in enumerate(vocab)}
                             for vocab in pre.base_.encoder_.categories_)
        self.widths = tuple(len(vocab) for vocab in pre.base_.encoder_.categories_)
        self.names = tuple(pre.get_feature_names_out())
        self._last_validated = None  # One-record operational context, never learned state.

    def transform(self, frame):
        validate_frame(frame)  # All 69 slots, dtypes, metadata exclusion and joint rules.
        pre = self.inference.preprocessor
        values = frame.loc[:, self.numeric].to_numpy(dtype=np.float64, copy=True)
        missing = np.isnan(values)
        values = np.where(missing, pre.base_.statistics_, values)
        values -= pre.base_.scaler_.mean_
        values /= pre.base_.scaler_.scale_
        # Match the A9 base's post-transform invariant as well as raw validation.
        if not np.isfinite(values).all():
            raise SchemaInvariantError("Invalid transformed dimensions/nonfinite values")
        onehot = np.zeros((len(frame), sum(self.widths)), dtype=np.float64)
        offset = 0
        for name, lookup, width in zip(self.categories, self.lookups, self.widths):
            for row, value in enumerate(frame[name].array):
                key = MISSING_CATEGORY if pd.isna(value) else str(value)
                index = lookup.get(key)
                if index is not None:
                    onehot[row, offset + index] = 1.0
            offset += width
        ua = frame[["ua_major"]].to_numpy(dtype=np.float64, copy=True)
        ua_missing = np.isnan(ua)
        ua = np.where(ua_missing, pre.statistics_, ua)
        ua -= pre.scaler_.mean_
        ua /= pre.scaler_.scale_
        result = np.c_[values, missing.astype(np.float64), onehot, ua, ua_missing.astype(np.float64)]
        if result.shape[1] != len(self.names):
            raise RuntimeError("Direct transform layout mismatch")
        return result

    def predict_canonical(self, frame):
        return positive_class_scores(self.inference.estimator, self.transform(frame))

    def score_outcome(self, outcome):
        self._last_validated = None
        if not self.inference.eligible(outcome):
            raise ValueError("Ineligible input cannot enter classifier")
        frame = _typed_single_frame(outcome.features)
        matrix = self.transform(frame)  # Full authoritative validation precedes witness.
        score = float(positive_class_scores(self.inference.estimator, matrix)[0])
        self._last_validated = (outcome, frame, matrix)
        return score
