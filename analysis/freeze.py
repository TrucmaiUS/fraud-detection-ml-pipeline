"""Freeze/verify the A8-approved S03 partitions; no predictive fitting or EDA rerun."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from analysis.common import clean_json, private_directory, read_raw, sha256, timestamp, write_json
from analysis.splits import describe


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_folds(folds, groups, labels):
    """Check the saved indices themselves, without reconstructing a splitter."""
    groups, labels = np.asarray(groups), np.asarray(labels)
    n = len(labels)
    coverage = np.zeros(n, dtype=int)
    universe = np.arange(n)
    for fold in folds:
        indices = []
        for side in ("train", "validation"):
            raw = fold[side]
            if not raw or any(type(i) is not int or i < 0 or i >= n for i in raw):
                raise ValueError("Empty, noninteger or out-of-range partition")
            array = np.asarray(raw, dtype=int)
            if len(np.unique(array)) != len(array):
                raise ValueError("Duplicate row index within partition")
            if set(np.unique(labels[array])) != {0, 1}:
                raise ValueError("Partition lacks both-class support")
            indices.append(array)
        train, validation = indices
        if np.intersect1d(train, validation).size:
            raise ValueError("Training/validation row overlap")
        if not np.array_equal(np.sort(np.concatenate(indices)), universe):
            raise ValueError("Fold does not partition every source row")
        if set(groups[train]) & set(groups[validation]):
            raise ValueError("Training/validation account overlap")
        coverage[validation] += 1
    if not np.all(coverage == 1):
        raise ValueError("Validation coverage must be exactly once per source row")
    return {"row_disjointness": True, "account_disjointness": True,
            "both_classes_each_partition": True, "complete_partition_each_fold": True,
            "validation_exactly_once": True, "covered_validation_rows": n}


def exclusive_json(path, document):
    serialized = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


def run(train_path, private_dir, config_path, report_path, study_path, verify_only=False):
    config_path, report_path = Path(config_path), Path(report_path)
    config = json.loads(config_path.read_text())
    if config["status"] != "APPROVED_A8" or config["protocol"] != "S03":
        raise ValueError("An approved S03 configuration is required")
    if platform.python_version() != config["python_version"] or version("scikit-learn") != config["sklearn_version"]:
        raise ValueError("Use the approved pinned runtime for freeze/verification")
    rows, info = read_raw(train_path, True)
    if info["sha256"] != config["source_sha256"]:
        raise ValueError("Original training-data fingerprint mismatch")
    frame = pd.DataFrame({"account_id": [r["account_id"] for r in rows],
                          "label": [int(r["label"]) for r in rows],
                          "timestamp": pd.to_datetime([timestamp(r["event_ts"])[0] for r in rows], utc=True)})
    if frame.account_id.eq("").any() or frame.timestamp.isna().any() or frame.label.nunique() != 2:
        raise ValueError("Unexpected training metadata; stop for review")
    identity = [[r["session_id"], r["account_id"]] for r in rows]
    if len({r[0] for r in identity}) != len(identity):
        raise ValueError("Training session identity is not unique")
    private_dir = private_directory(private_dir)
    destination = private_dir / "frozen/s03.v1.json"
    versions = {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "pandas")}
    binding = {"config_sha256": sha256(config_path), "source_sha256": info["sha256"],
               "row_order_sha256": fingerprint(identity), "index_convention": config["assignment_index"],
               "python": platform.python_version(), "libraries": versions,
               "system": platform.system(), "machine": platform.machine()}
    study = json.loads(Path(study_path).read_text())
    if study["source_sha256"] != info["sha256"]:
        raise ValueError("Retained study source mismatch")
    retained = [r for r in study["candidates"] if r["split"] == "S03"]
    if len(retained) != config["n_splits"]:
        raise ValueError("Retained S03 study is incomplete")
    if not destination.exists():
        if verify_only:
            raise FileNotFoundError("Frozen assignments are required; verification never regenerates them")
        candidate_path = private_dir / "candidate_split_assignments.json"
        saved = None
        if candidate_path.exists():
            candidates = json.loads(candidate_path.read_text())
            if candidates["source_sha256"] != info["sha256"]:
                raise ValueError("Private candidate source mismatch")
            saved = [r for r in candidates["assignments"] if r["split"] == "S03"]
        splitter = StratifiedGroupKFold(n_splits=config["n_splits"], shuffle=config["shuffle"],
                                        random_state=config["random_state"])
        folds = []
        for number, (train, valid) in enumerate(splitter.split(np.arange(len(rows)), frame.label, frame.account_id), 1):
            if fingerprint({"train": train.tolist(), "validation": valid.tolist()}) != retained[number-1]["candidate_assignment_sha256"]:
                raise ValueError("Approved S03 reconstruction differs from public study fingerprints")
            if saved is not None:
                candidate = next(r for r in saved if r["fold"] == number)
                if train.tolist() != candidate["train_indices_zero_based"] or valid.tolist() != candidate["validation_indices_zero_based"]:
                    raise ValueError("Approved S03 reconstruction differs from retained candidates; stop for review")
            folds.append({"fold": number, "train": train.tolist(), "validation": valid.tolist()})
        validate_folds(folds, frame.account_id, frame.label)
        document = {"version": "1.0.0", "frozen": True, "approval": "A8", "binding": binding,
                    "row_identity_private": identity, "folds": folds}
        exclusive_json(destination, document)
    document = json.loads(destination.read_text())
    if document["binding"] != binding or document["row_identity_private"] != identity:
        raise ValueError("Frozen source/order/configuration/runtime binding mismatch; never overwrite")
    folds = document["folds"]
    if len(folds) != config["n_splits"] or [r["fold"] for r in folds] != [1, 2, 3] or document["frozen"] is not True:
        raise ValueError("Invalid frozen fold registry")
    checks = validate_folds(folds, frame.account_id, frame.label)
    heavy = frame.groupby("account_id").label.sum().sort_values(ascending=False).head(6).index
    compositions = []
    for fold, previous in zip(folds, retained):
        item = clean_json(describe(frame, fold["train"], fold["validation"], heavy, "S03", fold["fold"], previous["limitations"]))
        for key in ("candidate_assignment_sha256", "train", "validation", "account_overlap", "row_overlap"):
            if item[key] != previous[key]:
                raise ValueError(f"Retained fold evidence differs: {key}")
        for key, expected in (("sessions", config["expected_validation_sessions"]),
                              ("positive", config["expected_validation_positives"]),
                              ("accounts", config["expected_validation_accounts"]),
                              ("positive_containing_accounts", config["expected_validation_positive_accounts"])):
            if item["validation"][key] != expected[fold["fold"]-1]:
                raise ValueError("Approved expected partition counts mismatch")
        for side in ("train", "validation"):
            part = frame.iloc[fold[side]]
            outside = part.loc[~part.account_id.isin(heavy)]
            item[side]["outside_heavy_support"] = {
                "sessions": len(outside), "accounts": outside.account_id.nunique(),
                "positive": int(outside.label.sum()), "negative": int(len(outside)-outside.label.sum()),
                "positive_containing_accounts": outside.groupby("account_id").label.sum().gt(0).sum(),
                "both_classes": outside.label.nunique() == 2}
        compositions.append(item)
    result = {"version": "1.0.0", "approval": "A8", "status": "VERIFIED", "protocol": "S03",
              "frozen": True, "binding": binding, "source_order": config["source_order"],
              "partition_set_sha256": fingerprint(folds), "private_document_sha256": sha256(destination),
              "verification": checks, "folds": compositions,
              "scope": "Partition integrity only; no production feature/model/stream tests or predictive metrics"}
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        result["created_utc"] = previous["created_utc"]
        if result != previous:
            # Normalize numpy scalars before comparison with the JSON reference.
            if clean_json(result) != previous:
                raise ValueError("Public frozen-manifest reference differs; no automatic replacement")
    else:
        result["created_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(report_path, result)
    if sha256(train_path) != info["sha256"]:
        raise ValueError("Training source changed during verification")
    print("S03 frozen/verified:", len(rows), "rows; positive accounts per validation fold:",
          [r["validation"]["positive_containing_accounts"] for r in compositions],
          "partition fingerprint:", result["partition_set_sha256"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/sessions_train.csv")
    parser.add_argument("--private-dir", required=True)
    parser.add_argument("--config", default="configs/evaluation.v1.json")
    parser.add_argument("--report", default="reports/phase1/evaluation_freeze.json")
    parser.add_argument("--study", default="reports/phase1/splits.json")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.train, args.private_dir, args.config, args.report, args.study, args.verify_only)


if __name__ == "__main__":
    main()
