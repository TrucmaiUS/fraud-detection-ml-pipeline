"""S01-S08 composition-only split feasibility; candidate assignments are not frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from analysis.common import analytical_frame, private_directory, read_raw, write_json

# Declared before any predictive experiment. This module never trains a model.
POLICY = {
    "seed": 42, "holdout_fraction": .2, "sgkf_shuffle": True,
    "sgkf_folds": [3, 4, 5, 6],
    "temporal": "80th percentile order statistic of all valid train timestamps; validation >= cutoff; ties stay together",
    "grouped": "GroupShuffleSplit n_splits=1, test_size=0.2, random_state=42",
    "S08_all_future": "All timestamp>=cutoff validation rows; purge every validation account from pre-cutoff training",
    "S08_group_first": "Reuse S02 groups; retain pre-cutoff rows in training groups and post-cutoff rows in validation groups; discard other rows",
    "positive_heavy": "Top six accounts ranked by total train positive count; diagnostic only, not used to construct partitions",
    "approval": "Study policies only. No selected evaluation configuration or frozen assignments.",
}


def composition(frame, indices, heavy):
    part = frame.iloc[indices]
    grouped = part.groupby("account_id").label.agg(["size", "sum"])
    times = part.timestamp.dropna()
    heavy_counts = part.loc[part.account_id.isin(heavy)].groupby("account_id").label.sum()
    return {"sessions": len(part), "accounts": len(grouped), "positive": int(part.label.sum()),
            "negative": int(len(part)-part.label.sum()),
            "prevalence": part.label.mean() if len(part) else None,
            "positive_containing_accounts": int(grouped["sum"].gt(0).sum()),
            "negative_containing_accounts": int((grouped["size"]-grouped["sum"]).gt(0).sum()),
            "both_classes": bool(part.label.nunique()==2),
            "positive_heavy_accounts_present": len(heavy_counts),
            "positive_heavy_positives": int(heavy_counts.sum()),
            "positives_outside_heavy": int(part.label.sum()-heavy_counts.sum()),
            "time_min_utc": times.min() if len(times) else None,
            "time_max_utc": times.max() if len(times) else None}


def describe(frame, train_idx, valid_idx, heavy, split_id, fold, limitations):
    train_idx, valid_idx = np.asarray(train_idx, dtype=int), np.asarray(valid_idx, dtype=int)
    assert not np.intersect1d(train_idx, valid_idx).size
    a, b = frame.iloc[train_idx], frame.iloc[valid_idx]
    overlap = len(set(a.account_id) & set(b.account_id))
    chronological = bool(len(a) and len(b) and a.timestamp.max() < b.timestamp.min())
    identity = hashlib.sha256(json.dumps({"train": train_idx.tolist(), "validation": valid_idx.tolist()},
                                         separators=(",", ":")).encode()).hexdigest()
    ac, bc = composition(frame, train_idx, heavy), composition(frame, valid_idx, heavy)
    return {"split": split_id, "fold": fold, "train": ac, "validation": bc,
            "account_overlap": overlap, "strict_temporal_separation": chronological,
            "time_ranges_overlap": bool(len(a) and len(b) and max(a.timestamp.min(),b.timestamp.min()) <= min(a.timestamp.max(),b.timestamp.max())),
            "row_overlap": 0, "used_sessions": len(train_idx)+len(valid_idx),
            "discarded_sessions": len(frame)-len(train_idx)-len(valid_idx),
            "utilization_fraction": (len(train_idx)+len(valid_idx))/len(frame),
            "unseen_account_class_feasible": bool(overlap==0 and ac["both_classes"] and bc["both_classes"]),
            "group_and_time_class_feasible": bool(overlap==0 and chronological and ac["both_classes"] and bc["both_classes"]),
            "candidate_assignment_sha256": identity, "limitations": limitations}


def study(frame):
    if frame.timestamp.isna().any():
        raise ValueError("Temporal policy requires explicit review for missing training timestamps")
    n = len(frame)
    idx = np.arange(n)
    heavy = frame.groupby("account_id").label.sum().sort_values(ascending=False).head(6).index
    candidates = []
    assignments = []

    def add(split_id, fold, a, b, limitation):
        candidates.append(describe(frame, a, b, heavy, split_id, fold, limitation))
        assignments.append({"split": split_id, "fold": fold, "train_indices_zero_based": np.asarray(a).tolist(),
                            "validation_indices_zero_based": np.asarray(b).tolist()})

    a, b = train_test_split(idx, test_size=POLICY["holdout_fraction"], stratify=frame.label,
                            random_state=POLICY["seed"])
    add("S01", 1, a, b, "Row-stratified overlap diagnostic; not unseen-account evaluation.")
    ga, gb = next(GroupShuffleSplit(n_splits=1, test_size=POLICY["holdout_fraction"],
                                    random_state=POLICY["seed"]).split(idx, frame.label, frame.account_id))
    add("S02", 1, ga, gb, "One unstratified group draw; prevalence may differ and many heavy accounts may stay in training.")
    for split_id, folds in zip(("S03", "S04", "S05", "S06"), POLICY["sgkf_folds"]):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=POLICY["seed"])
        coverage = np.zeros(n, dtype=int)
        for fold, (a,b) in enumerate(splitter.split(idx, frame.label, frame.account_id), 1):
            coverage[b] += 1
            add(split_id, fold, a, b, "Disjoint accounts; heuristic stratification cannot guarantee equal positive-heavy account allocation. Development CV, not an untouched test.")
        assert np.all(coverage==1)
    cutoff = frame.timestamp.sort_values().iloc[int(np.floor((1-POLICY["holdout_fraction"])*n))]
    before = frame.timestamp < cutoff
    after = ~before
    a, b = idx[before], idx[after]
    add("S07", 1, a, b, "Future-session target; recurring accounts can cross the temporal boundary.")
    future_groups = set(frame.loc[after, "account_id"])
    a = idx[before & ~frame.account_id.isin(future_groups)]
    add("S08", "all_future", a, b, "All-future holdout plus account purge may remove all training data when every account spans the cutoff.")
    a = np.intersect1d(ga, idx[before])
    b = np.intersect1d(gb, idx[after])
    add("S08", "group_first", a, b, "Joint group/time restriction loses data and evaluates only future rows of preselected held-out accounts; differs from retaining all future arrivals.")
    return candidates, assignments, cutoff


def run(train_path, out, private_dir):
    rows, info = read_raw(train_path, True)
    frame = analytical_frame(rows)
    candidates, assignments, cutoff = study(frame)
    result = {"policy": POLICY, "python": platform.python_version(), "sklearn": sklearn.__version__,
              "source_sha256": info["sha256"], "cutoff_utc": cutoff,
              "candidates": candidates, "frozen": False,
              "recommendation_status": "PROPOSED; independent review and user approval required before freeze"}
    write_json(Path(out)/"splits.json", result)
    private_dir = private_directory(private_dir)
    write_json(private_dir/"candidate_split_assignments.json", {"source_sha256": info["sha256"],
               "policy": POLICY, "frozen": False, "assignments": assignments})
    write_json(private_dir/"row_identity.json", [{"row_zero_based": i, "session_id": row["session_id"],
               "account_id": row["account_id"]} for i,row in enumerate(rows)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/sessions_train.csv")
    parser.add_argument("--out", default="reports/phase1")
    parser.add_argument("--private-dir", required=True)
    args = parser.parse_args()
    result = run(args.train, args.out, args.private_dir)
    print("Candidate compositions:", len(result["candidates"]), "frozen:", result["frozen"], "cutoff:", result["cutoff_utc"])


if __name__ == "__main__":
    main()
