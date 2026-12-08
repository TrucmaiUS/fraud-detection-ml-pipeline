"""Approved AP/ROC-AUC and exact empirical recall diagnostic, without threshold deployment."""

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_pipeline.inference import validate_scores


def validated_inputs(labels, scores):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Original binary labels are required")
    scores = validate_scores(scores, len(labels))
    return labels, scores


def recall_at_fpr_one_percent(labels, scores):
    labels, scores = validated_inputs(labels, scores)
    positive, negative = int((labels == 1).sum()), int((labels == 0).sum())
    result = {"positive": positive, "negative": negative, "fpr_resolution": 1/negative if negative else None}
    if positive == 0 or negative < 100:
        return {**result, "status": "NOT_REPORTED", "recall": None,
                "reason": "Requires both classes and at least 100 negatives"}
    # Evaluate every complete score tie once, plus the explicit predict-none candidate.
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    tp = np.cumsum(ordered_labels == 1)[ends]
    fp = np.cumsum(ordered_labels == 0)[ends]
    candidates = [(0, 0, math.inf)] + [(int(t), int(f), float(ordered_scores[i]))
                                    for i, t, f in zip(ends, tp, fp) if 100*int(f) <= negative]
    best_tp, best_fp, threshold = max(candidates, key=lambda item: (item[0], -item[1], item[2]))
    return {**result, "status": "REPORTED", "recall": best_tp/positive,
            "false_positive_rate": best_fp/negative, "true_positives": best_tp,
            "false_positives": best_fp, "threshold": "+infinity" if math.isinf(threshold) else threshold,
            "predict_none": math.isinf(threshold), "threshold_candidates": len(ends)+1,
            "interpretation": "Descriptive held-out diagnostic only; no serving threshold selected"}


def evaluate(labels, scores):
    labels, scores = validated_inputs(labels, scores)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Stage A evaluation requires both-class support")
    return {"average_precision": float(average_precision_score(labels, scores)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "recall_at_fpr_le_0.01": recall_at_fpr_one_percent(labels, scores)}


def aggregate_folds(rows, metric, expected=(1, 2, 3)):
    found = [row["fold"] for row in rows]
    if len(set(found)) != len(found) or any(f not in expected for f in found):
        raise ValueError("Duplicate or unexpected folds cannot be aggregated")
    by_fold = {row["fold"]: row for row in rows}
    values = []
    for fold in expected:
        row = by_fold.get(fold)
        value = None if row is None or row["status"] != "PASS" else row.get("metrics", {}).get(metric)
        if metric == "recall_at_fpr_le_0.01" and isinstance(value, dict):
            value = value.get("recall") if value.get("status") == "REPORTED" else None
        values.append(value)
    complete = all(isinstance(v, (float, int)) and math.isfinite(v) for v in values)
    if not complete:
        return {"status": "NOT_REPORTED", "mean": None, "sample_sd_ddof1": None,
                "fold_values": values, "reason": "All three PASS folds with finite metric values are required"}
    return {"status": "REPORTED", "mean": float(np.mean(values)), "sample_sd_ddof1": float(np.std(values, ddof=1)),
            "fold_values": values, "interpretation": "Unweighted fold mean; descriptive sample SD, not a confidence interval"}
