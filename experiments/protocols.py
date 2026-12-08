"""A11 bounded treatments, retained-source coverage and paired diagnostic helpers."""
from collections import Counter
from copy import deepcopy

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from experiments.metrics import evaluate, recall_at_fpr_one_percent, aggregate_folds
from fraud_pipeline.inference import validate_scores
from fraud_pipeline.schema import load_contract, feature_names_for

METRICS = ("average_precision", "roc_auc", "recall_at_fpr_le_0.01")


def balanced_weights(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or set(labels.tolist()) != {0, 1}:
        raise ValueError("Balanced weights require both original binary training classes")
    return np.asarray([len(labels)/(2*np.count_nonzero(labels == value)) for value in labels], dtype=float)


def training_treatment(matrix, labels, strategy, ratio=.25, seed=42):
    labels = np.asarray(labels)
    if strategy == "I01":
        return matrix, labels, np.arange(len(labels)), balanced_weights(labels), {"strategy": strategy, "sampler": None, "requested_ratio": None}
    if strategy == "I00":
        return matrix, labels, np.arange(len(labels)), None, {"strategy": strategy, "sampler": None, "requested_ratio": None}
    samplers = {"I02": RandomOverSampler(sampling_strategy=ratio, random_state=seed, shrinkage=None),
                "I03": RandomUnderSampler(sampling_strategy=ratio, random_state=seed, replacement=False)}
    if strategy not in samplers:
        raise ValueError("Only approved I00-I03 treatments are implemented")
    sampler = samplers[strategy]
    transformed, resampled_labels = sampler.fit_resample(matrix, labels)
    indices = sampler.sample_indices_.copy()
    if not np.array_equal(resampled_labels, labels[indices]):
        raise RuntimeError("Sampler source-row/label alignment failed")
    return transformed, resampled_labels, indices, None, {"strategy": strategy, "sampler": type(sampler).__name__, "parameters": sampler.get_params(), "requested_ratio": ratio}


def account_support(labels, accounts, heavy, source_indices, weights=None):
    labels, accounts, source_indices = np.asarray(labels), np.asarray(accounts), np.asarray(source_indices)
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights)
    positive_accounts = Counter(accounts[labels == 1])
    all_accounts = Counter(accounts)
    positive = int((labels == 1).sum()); negative = len(labels)-positive
    return {"rows": len(labels), "positive": positive, "negative": negative,
        "minority_majority_ratio": min(positive, negative)/max(positive, negative),
        "unique_original_sessions": len(set(source_indices.tolist())), "unique_accounts": len(all_accounts),
        "positive_containing_accounts": len(positive_accounts),
        "duplicated_session_rows": len(labels)-len(set(source_indices.tolist())),
        "dominant_six_positive_share": float(np.isin(accounts[labels == 1], list(heavy)).mean()) if positive else None,
        "max_account_session_share": max(all_accounts.values())/len(labels),
        "max_account_positive_share": max(positive_accounts.values())/positive if positive else None,
        "dominant_six_objective_weight_share": float(weights[np.isin(accounts, list(heavy))].sum()/weights.sum()),
        "weight_mean": float(weights.mean()), "weight_min": float(weights.min()), "weight_max": float(weights.max())}


def retained_eligibility(outcomes, variant):
    names = set(feature_names_for(variant))
    sources = {f["source"] for f in load_contract()["features"] if f["name"] in names}
    return np.asarray([o.eligible and bool(sources.intersection(o.features.substantive_sources)) for o in outcomes], dtype=bool)


def validate_provenance(preprocessor, variant):
    manifest = preprocessor.manifest()
    retained = set(feature_names_for(variant))
    entries = {f["name"]: f for f in load_contract()["features"]}
    if set(p["base_feature"] for p in manifest["provenance"]) != retained:
        raise RuntimeError("Incomplete retained-feature representation/provenance")
    for p in manifest["provenance"]:
        original = entries[p["base_feature"]]
        if p["source"] != original["provenance"] or p["ablation_dependencies"] != original["ablation_dependencies"]:
            raise RuntimeError("Transformed provenance differs from its retained base feature")
    return True


def supported_metrics(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    validate_scores(scores, len(labels))
    if set(labels.tolist()) != {0, 1}:
        return {"status": "NOT_REPORTED", "reason": "Both positive and negative support required for meaningful AP/ROC-AUC comparison",
                "average_precision": None, "roc_auc": None, "recall_at_fpr_le_0.01": recall_at_fpr_one_percent(labels, scores)}
    return {"status": "REPORTED", **evaluate(labels, scores)}


def metric_value(metrics, key):
    value = metrics.get(key)
    return value.get("recall") if key == "recall_at_fpr_le_0.01" and isinstance(value, dict) else value


def aggregates(rows):
    normalized = [{**r, "status": "PASS" if r["status"] in ("PASS", "REUSED") else r["status"]} for r in rows]
    return {key: aggregate_folds(normalized, key) for key in METRICS}


def paired_differences(rows, baseline):
    by_fold = {r["fold"]: r for r in baseline}
    differences=[]
    for row in rows:
        reference=by_fold[row["fold"]]
        metrics={}
        for key in METRICS:
            a,b=metric_value(row.get("metrics") or {},key),metric_value(reference.get("metrics") or {},key)
            value=None if a is None or b is None else a-b
            metrics[key] = {"status":"REPORTED","recall":value} if key=="recall_at_fpr_le_0.01" and value is not None else value
        differences.append({"fold":row["fold"],"status":"PASS" if row["status"] in ("PASS","REUSED") and reference["status"] in ("PASS","REUSED") else "FAIL","metrics":metrics})
    return {"per_fold":differences,"aggregate":aggregates(differences)}


def corrupt_record(raw, scenario):
    result=deepcopy(raw)
    if scenario=="blank_timestamp": result["event_ts"]=""
    elif scenario=="truncated_sensor": result["sensor_payload"]=result["sensor_payload"][:-1]
    elif scenario=="invalid_handshake": result["handshake_ms"]="N/A"
    elif scenario=="invalid_retry": result["retry_count"]="-"
    else: raise ValueError("Unknown corruption scenario")
    return result


def paired_coverage(labels, original, corrupted, eligible):
    labels,original,corrupted,eligible=map(np.asarray,(labels,original,corrupted,eligible))
    if labels.ndim!=1 or original.shape!=labels.shape or corrupted.shape!=labels.shape or eligible.shape!=labels.shape:
        raise ValueError("Paired coverage must preserve original row positions")
    if eligible.dtype != np.dtype(bool):
        raise ValueError("Eligibility must be an explicit boolean source-state mask")
    validate_scores(original,len(labels)); validate_scores(corrupted[eligible],int(eligible.sum()))
    source=supported_metrics(labels[eligible],original[eligible]); damaged=supported_metrics(labels[eligible],corrupted[eligible])
    delta={key: None if metric_value(source,key) is None or metric_value(damaged,key) is None else metric_value(damaged,key)-metric_value(source,key) for key in METRICS}
    difference=corrupted[eligible]-original[eligible]
    summary={"mean_signed":float(difference.mean()),"mean_absolute":float(np.abs(difference).mean()),
        "median_absolute":float(np.median(np.abs(difference))),"p95_absolute":float(np.quantile(np.abs(difference),.95)),
        "max_absolute":float(np.abs(difference).max())} if len(difference) else None
    return {"original_rows":len(labels),"eligible_rows":int(eligible.sum()),"genuine_score_rows":int(eligible.sum()),
        "matched_rows":int(eligible.sum()),"full_coverage":bool(eligible.all()),"original_all":supported_metrics(labels,original),
        "matched_original":source,"corrupted":damaged,"metric_changes":delta,"score_changes":summary}
