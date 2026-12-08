"""A9 fitted preprocessing only; this module never creates or fits a classifier."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from fraud_pipeline.schema import (
    CATEGORICAL, NUMERIC, SCHEMA_VERSION,
    SchemaInvariantError, feature_names_for, load_contract, validate_frame,
)

PREPROCESSING_VERSION = "1.0.0"
MISSING_CATEGORY = "__MISSING__"  # Outside the canonical category grammar; no collision.
POLICIES = {
    "M01": {"numeric": "constant_dummy_input", "scale": False, "masks": False},
    "M02": {"numeric": "median_fallback_zero", "scale": True, "masks": True},
    "M03": {"numeric": "median_fallback_zero", "scale": False, "masks": True},
    "M04": {"numeric": "native_nan", "scale": False, "masks": False},
    "M08": {"numeric": "median_fallback_zero", "scale": True, "masks": True},
}


class ModelPreprocessor(TransformerMixin, BaseEstimator):
    """Dense float64 values, unscaled fixed masks, then train-fitted categorical one-hot.

    Missing has a reserved one-hot column even when absent in training. Unseen nonmissing
    values use an all-zero categorical block. No fit or vocabulary mutation in transform.
    """

    def __init__(self, model_id="M02", variant="F01"):
        self.model_id = model_id
        self.variant = variant

    def fit(self, X, y=None):
        if self.model_id not in POLICIES:
            raise ValueError("Only M01/M02/M03/M04/M08 preprocessing is approved")
        names = feature_names_for(self.variant)
        validate_frame(X, names)
        if len(X) == 0:
            raise ValueError("Cannot fit preprocessing on an empty training partition")
        self.feature_names_in_ = np.asarray(names, dtype=object)
        self.n_features_in_ = len(names)
        self.numeric_names_ = tuple(n for n in names if n in NUMERIC)
        self.categorical_names_ = tuple(n for n in names if n in CATEGORICAL)
        self.policy_ = POLICIES[self.model_id].copy()
        self.schema_version_ = SCHEMA_VERSION
        self.preprocessing_version_ = PREPROCESSING_VERSION
        schema = load_contract()
        self.base_provenance_ = {f["name"]: f for f in schema["features"] if f["name"] in names}
        self.output_provenance_ = []
        self.statistics_ = None
        self.all_missing_ = None
        self.scaler_ = None
        self.encoder_ = None
        if self.model_id == "M01":
            self.output_provenance_ = [{"name": "dummy_input", "base_feature": None,
                                        "source": [], "ablation_dependencies": [], "operation": "constant"}]
        else:
            numeric = X.loc[:, self.numeric_names_].to_numpy(dtype=np.float64, copy=True)
            if self.policy_["numeric"] != "native_nan":
                self.all_missing_ = np.isnan(numeric).all(axis=0)
                # Empty columns retain their slots. This fallback is used only at missing
                # positions, including during inference; observed values are never replaced.
                self.statistics_ = np.asarray([
                    0.0 if empty else np.median(numeric[~np.isnan(numeric[:, i]), i])
                    for i, empty in enumerate(self.all_missing_)
                ], dtype=np.float64)
                numeric = np.where(np.isnan(numeric), self.statistics_, numeric)
            if self.policy_["scale"]:
                self.scaler_ = StandardScaler(copy=True, with_mean=True, with_std=True).fit(numeric)
            for name in self.numeric_names_:
                self.add_provenance(f"value__{name}", name, "scaled_value" if self.policy_["scale"] else "value")
            if self.policy_["masks"]:
                for name in self.numeric_names_:
                    self.add_provenance(f"missing__{name}", name, "pre_imputation_missing_mask")
            categories = [sorted(set(X[name].dropna().tolist()) | {MISSING_CATEGORY})
                          for name in self.categorical_names_]
            self.encoder_ = OneHotEncoder(categories=categories, handle_unknown="ignore", drop=None,
                                          sparse_output=False, dtype=np.float64)
            self.encoder_.fit(self.category_values(X))
            for name, vocabulary in zip(self.categorical_names_, self.encoder_.categories_):
                for category in vocabulary:
                    self.add_provenance(f"category__{name}__{category}", name, "one_hot")
        self.output_names_ = np.asarray([p["name"] for p in self.output_provenance_], dtype=object)
        if len(set(self.output_names_)) != len(self.output_names_):
            raise SchemaInvariantError("Transformed feature name collision")
        return self

    def add_provenance(self, output_name, base_name, operation):
        source = self.base_provenance_[base_name]
        self.output_provenance_.append({"name": output_name, "base_feature": base_name,
                                       "source": source["provenance"].copy(),
                                       "ablation_dependencies": source["ablation_dependencies"].copy(),
                                       "operation": operation})

    def category_values(self, X):
        return X.loc[:, self.categorical_names_].fillna(MISSING_CATEGORY).to_numpy(dtype=object, copy=True)

    def transform(self, X):
        check_is_fitted(self, "output_names_")
        validate_frame(X, tuple(self.feature_names_in_))
        if self.model_id == "M01":
            return np.zeros((len(X), 1), dtype=np.float64)
        if len(X) == 0:
            return np.empty((0, len(self.output_names_)), dtype=np.float64)
        numeric = X.loc[:, self.numeric_names_].to_numpy(dtype=np.float64, copy=True)
        masks = np.isnan(numeric).astype(np.float64)
        if self.statistics_ is not None:
            numeric = np.where(np.isnan(numeric), self.statistics_, numeric)
        if self.scaler_ is not None:
            numeric = self.scaler_.transform(numeric)
        pieces = [numeric]
        if self.policy_["masks"]:
            pieces.append(masks)
        pieces.append(self.encoder_.transform(self.category_values(X)))
        result = np.concatenate(pieces, axis=1)
        if result.shape != (len(X), len(self.output_names_)) or np.isinf(result).any():
            raise SchemaInvariantError("Invalid transformed dimensions/nonfinite values")
        if self.model_id != "M04" and np.isnan(result).any():
            raise SchemaInvariantError("Imputed preprocessing produced missing values")
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_names_")
        if input_features is not None and tuple(input_features) != tuple(self.feature_names_in_):
            raise ValueError("Input feature names mismatch")
        return self.output_names_.copy()

    def manifest(self):
        """Serializable fitted settings/provenance; no IDs, targets or training samples."""
        check_is_fitted(self, "output_names_")
        return {
            "schema_version": self.schema_version_, "preprocessing_version": self.preprocessing_version_,
            "model_id": self.model_id, "variant": self.variant, "policy": self.policy_.copy(),
            "base_names": self.feature_names_in_.tolist(), "output_names": self.output_names_.tolist(),
            "output_dimension": len(self.output_names_), "output_dtype": "float64_dense",
            "numeric_order": list(self.numeric_names_), "fixed_mask_order": list(self.numeric_names_) if self.policy_["masks"] else [],
            "numeric_statistics": self.statistics_.tolist() if self.statistics_ is not None else None,
            "all_missing_train_columns": [n for n, empty in zip(self.numeric_names_, self.all_missing_) if empty]
            if self.all_missing_ is not None else [],
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True,
                       "mean": self.scaler_.mean_.tolist(), "scale": self.scaler_.scale_.tolist()}
            if self.scaler_ is not None else None,
            "categories": {n: v.tolist() for n, v in zip(self.categorical_names_, self.encoder_.categories_)}
            if self.encoder_ is not None else {},
            "missing_category": MISSING_CATEGORY, "unseen_category": "all_zero_block_no_refit",
            "provenance": deepcopy(self.output_provenance_),
        }
