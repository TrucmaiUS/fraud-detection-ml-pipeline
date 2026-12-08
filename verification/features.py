"""Read-only production extraction and saved-fold preprocessing verification (no classifiers)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import pickle
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd

from analysis.common import private_directory, sha256, write_json
from analysis.freeze import run as verify_frozen
from fraud_pipeline.features import extract_record
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.schema import (
    CATEGORICAL, EXPECTED_MISSING, FEATURE_NAMES, NUMERIC, STREAM_COLUMNS,
    canonical_frame, load_contract, validate_frame,
)
from fraud_pipeline.validation import IdentityPolicy, extract_dataset, process_record, read_csv


def state_hash(preprocessor):
    return hashlib.sha256(pickle.dumps(preprocessor, protocol=5)).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def aggregate(frame, outcomes):
    states, issues, issue_records = defaultdict(Counter), Counter(), Counter()
    expected_missing = Counter()
    damaged_rows = 0
    sensor_partial = 0
    for outcome in outcomes:
        issues.update(outcome.issue_codes)
        issue_records.update({code.split(":", 1)[0] for code in outcome.issue_codes})
        if outcome.issue_codes:
            damaged_rows += 1
        if outcome.features is not None:
            features = outcome.features
            for name, state in features.states.items():
                states[name][state] += 1
            expected_missing.update(n for n in EXPECTED_MISSING if features.states[n] == "MISSING")
            if ("sensor_payload" in features.substantive_sources
                    and any(code.startswith(("malformed:sensor_payload", "unexpected_missing:sensor_payload", "duplicate_key:sensor_payload"))
                            for code in features.issue_codes)):
                sensor_partial += 1
    quality = Counter(o.quality for o in outcomes)
    return {
        "input_records": len(outcomes), "output_rows": len(frame),
        "eligible": sum(o.eligible for o in outcomes), "ineligible": sum(not o.eligible for o in outcomes),
        "quality": dict(quality), "records_with_recovery_issues": damaged_rows,
        "expected_missing_cells": dict(expected_missing), "issue_counts": dict(sorted(issues.items())),
        "issue_record_categories": dict(sorted(issue_records.items())),
        "sensor_partial_recovery_records": sensor_partial,
        "canonical_shape": list(frame.shape), "numeric_slots": len(NUMERIC), "categorical_slots": len(CATEGORICAL),
        "dtypes": {n: "nullable_string" if n in CATEGORICAL else str(frame[n].dtype) for n in FEATURE_NAMES},
        "canonical_missingness": {n: int(frame[n].isna().sum()) for n in FEATURE_NAMES},
        "source_and_feature_states": {n: dict(sorted(c.items())) for n, c in sorted(states.items())},
        "original_zero_based_index_preserved": frame.index.tolist() == list(range(len(outcomes))),
        "feature_order": list(frame.columns),
    }


def verify_parity(path, training, batch, outcomes):
    """Re-read raw source, call single-record serving entry and compare all feature rows/states."""
    identity = IdentityPolicy()
    singles = []
    for raw, expected in zip(read_csv(path, training), outcomes, strict=True):
        record = raw.fields
        require(record is not None, "Actual input has structural record failures; review coverage")
        # The future serving path has exactly 24 fields, never the training label.
        serving_raw = type(raw)(raw.record_index, {n: record[n] for n in STREAM_COLUMNS})
        observed = process_record(serving_raw, identity)
        require(observed.features.states == expected.features.states, "Train/serve source-state mismatch")
        require(observed.eligible == expected.eligible, "Train/serve eligibility mismatch")
        repeated = extract_record(serving_raw.fields)
        require(repeated.states == observed.features.states and repeated.issue_codes == observed.features.issue_codes,
                "Repeated extraction metadata mismatch")
        np.testing.assert_equal(repeated.values, observed.features.values)
        singles.append(observed.features)
    pd.testing.assert_frame_equal(batch, canonical_frame(singles, index=batch.index))
    return {"records_checked": len(singles), "canonical_values_order_dtypes": True,
            "source_states_and_eligibility": True, "repeated_extraction_deterministic": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--frozen-private-dir", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--report", default="reports/phase2/verification.json")
    args = parser.parse_args()
    start = time.perf_counter()
    root, data = Path(__file__).resolve().parents[1], Path(args.data_dir)
    private = private_directory(args.frozen_private_dir)
    evidence = private_directory(args.evidence_dir)
    require(private != evidence, "Keep frozen Phase 1 evidence separate from Phase 2 outputs")
    frozen_path = private / "frozen/s03.v1.json"
    frozen_sha = sha256(frozen_path)
    source_paths = [data / "sessions_train.csv", data / "stream_sessions.csv"]
    source_shas = [sha256(p) for p in source_paths]
    implementation_paths = ["schema.py", "features.py", "validation.py", "preprocessing.py"]
    implementation_shas = {n: sha256(root/"src/fraud_pipeline"/n) for n in implementation_paths}
    schema = load_contract()
    # Verify-only loads and checks exact existing assignments; it never calls the splitter
    # when the saved file exists and never overwrites it or the public accepted manifest.
    frozen_proof = verify_frozen(source_paths[0], private, root/"configs/evaluation.v1.json",
                                 root/"reports/phase1/evaluation_freeze.json", root/"reports/phase1/splits.json",
                                 verify_only=True)
    frozen = json.loads(frozen_path.read_text())
    require(frozen_proof["private_document_sha256"] == frozen_sha, "Frozen document fingerprint mismatch")
    prior_audit = json.loads((root/"reports/phase1/audit.json").read_text())["integrity"]
    expected_stream_sha = prior_audit["stream"]["sha256"]
    require(source_shas[1] == expected_stream_sha, "Stream differs from retained Phase 1 source")
    datasets = {}
    frames, ledgers = [], []
    parity = {}
    for name, path, training in zip(("train", "stream"), source_paths, (True, False)):
        frame, outcomes = extract_dataset(path, training)
        frames.append(frame)
        ledgers.append(outcomes)
        validate_frame(frame)
        result = aggregate(frame, outcomes)
        result["source_sha256"] = sha256(path)
        datasets[name] = result
        require(result["input_records"] == prior_audit[name]["logical_records"], "Observed input count differs from Phase 1")
        require(result["expected_missing_cells"] == {n: prior_audit[name]["numeric_states"][n].get("blank", 0)
                                                      for n in EXPECTED_MISSING}, "Expected missingness differs from Phase 1")
        for sensor, presence_count in prior_audit[name]["sensor_vocabulary"].items():
            require(result["source_and_feature_states"][f"sensor_present_{sensor}"]["OBSERVED_VALID"] == presence_count,
                    "Recognized sensor presence differs from retained independent audit")
            for stat in ("mean", "var", "n"):
                require(result["canonical_missingness"][f"sensor_{sensor}_{stat}"] == len(outcomes) - presence_count,
                        "Canonical sensor statistic missingness differs from retained actual-data audit")
        write_json(evidence/f"{name}-row-evidence.json", [
            {"record_index": o.record_index, "session_id": o.session_id, "account_id": o.account_id,
             "eligible": o.eligible, "quality": o.quality, "issues": o.issue_codes,
             "states": o.features.states if o.features is not None else {}} for o in outcomes])
        parity[name] = verify_parity(path, training, frame, outcomes)
    # Coverage is a gate, not permission to drop a row or change a frozen partition.
    require(datasets["train"]["ineligible"] == 0, "Training eligibility changed frozen evaluation coverage; stop for review")
    require([[o.session_id, o.account_id] for o in ledgers[0]] == frozen["row_identity_private"], "Original row identity mapping mismatch")
    prior = json.loads((private/"anomalies.json").read_text())
    reconciliation = {}
    for name, outcomes in zip(("train", "stream"), ledgers):
        found = {o.record_index: o for o in outcomes if o.issue_codes}
        previous = {o["record_index"]: o for o in prior[name]}
        require(set(found) == set(previous), "Production quality outcomes differ from Phase 1 anomalies; inspect private evidence")
        for index, item in previous.items():
            require(found[index].session_id == item["session_id"], "Anomaly identity mismatch")
            actual_fields = {c.split(":", 1)[1] for c in found[index].issue_codes if ":" in c}
            require(actual_fields == {i["field"] for i in item["issues"]}, "Anomaly field mismatch")
        reconciliation[name] = {"previous_damaged_records": len(previous), "production_issue_records": len(found),
                                "exact_private_row_identity_and_field_match": True,
                                "new_issue_records": 0,
                                "all_previous_damaged_records_eligible": all(o.eligible for o in found.values())}
    fold_reports = []
    output_layouts = {}
    for fold in frozen["folds"]:
        train = frames[0].iloc[fold["train"]]
        valid = frames[0].iloc[fold["validation"]]
        require(train.index.tolist() == fold["train"] and valid.index.tolist() == fold["validation"], "Frozen original index mapping changed")
        for model_id in ("M01", "M02", "M03", "M04", "M08"):
            pre = ModelPreprocessor(model_id).fit(train)
            before = state_hash(pre)
            transformed_train = pre.transform(train)
            transformed_valid = pre.transform(valid)
            np.testing.assert_equal(pre.transform(valid.iloc[:4]), np.vstack([pre.transform(valid.iloc[[i]]) for i in range(4)]))
            # Perturb held-out values/categories only. None can influence learned training state.
            changed = valid.iloc[:2].copy(deep=True)
            changed["noise_a"] = [123456.0, -123456.0]
            changed["connection_type"] = pd.array(["heldout_only_a", "heldout_only_b"], dtype=pd.StringDtype(storage="python"))
            pre.transform(changed)
            require(state_hash(pre) == before, "Held-out transform mutated fitted training state")
            independent = ModelPreprocessor(model_id).fit(train)
            require(pre.manifest() == independent.manifest(), "Held-out perturbations changed learned training manifest")
            # Only transform already-fitted state on stream; no learning/configuration selection.
            transformed_stream = pre.transform(frames[1])
            require(state_hash(pre) == before, "Serving-compatible transform mutated fitted state")
            expected_dim = len(pre.get_feature_names_out())
            require(all(x.shape[1] == expected_dim for x in (transformed_train, transformed_valid, transformed_stream)), "Transformed dimension changed")
            manifest = pre.manifest()
            layout = {"output_names": manifest["output_names"], "dtype": manifest["output_dtype"],
                      "provenance": manifest["provenance"], "categories": manifest["categories"]}
            layout_sha = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
            output_layouts[layout_sha] = layout
            write_json(evidence/f"fold-{fold['fold']}-{model_id}-preprocessing.json", manifest)
            fold_reports.append({
                "fold": fold["fold"], "model_id": model_id, "training_rows": len(train), "validation_rows": len(valid),
                "encoded_dimension": expected_dim, "dtype": str(transformed_valid.dtype),
                "output_layout_sha256": layout_sha,
                "numeric_missing_masks": len(manifest["fixed_mask_order"]),
                "all_missing_training_numeric_columns": manifest["all_missing_train_columns"],
                "vocabulary_sizes_including_reserved_missing": {n: len(v) for n, v in manifest["categories"].items()},
                "training_only_fit": True, "heldout_transform_state_unchanged": True,
                "heldout_perturbation_negative_control": True, "repeated_training_fit_same_manifest": True,
                "original_partition_indices_preserved": True, "single_batch_transform_parity": True,
                "stream_transform_only_state_unchanged": True,
                "validation_native_nan_cells": int(np.isnan(transformed_valid).sum()),
            })
    require([sha256(p) for p in source_paths] == source_shas and sha256(frozen_path) == frozen_sha,
            "Immutable source/frozen assignment changed during verification")
    require({n: sha256(root/"src/fraud_pipeline"/n) for n in implementation_paths} == implementation_shas,
            "Production implementation changed during verification")
    result = {
        "version": "1.0.0", "scope": "A9 Phase 2 feature/preprocessing verification only; no classifier fitting, scores or predictive metrics",
        "runtime": {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
                    **{n: version(n) for n in ("scikit-learn", "numpy", "scipy", "pandas")}},
        "schema_version": schema["schema_version"], "schema_sha256": sha256(root/"configs/feature_schema.v1.json"),
        "preprocessing_config_sha256": sha256(root/"configs/preprocessing.v1.json"),
        "canonical_slots": 69, "provenance_contract_verified": True,
        "implementation_sha256": implementation_shas,
        "datasets": datasets, "feature_parity": parity, "phase1_reconciliation": reconciliation,
        "frozen_partition_set_sha256": frozen_proof["partition_set_sha256"],
        "frozen_private_document_sha256": frozen_sha, "frozen_binding_verified": True,
        "source_and_assignments_unchanged": True, "preprocessing_fold_checks": fold_reports,
        "transformed_output_layouts": output_layouts,
        "preprocessing_fit_calls": 2 * len(fold_reports),
        "predictive_estimators_fitted": 0, "risk_scores_produced": 0,
        "deferred": ["Full T08 fitted classifier score parity and final artifact round-trip", "T09-T17 runtime/replay/final packaging", "Phase 3 predictive experiments"],
    }
    write_json(args.report, result)
    elapsed = time.perf_counter() - start
    write_json(evidence/"execution.json", {"elapsed_seconds": elapsed, "predictive_fit_seconds": 0,
                                            "preprocessing_fit_checks": len(fold_reports),
                                            "preprocessing_fit_calls": 2 * len(fold_reports), "result": "PASS"})
    print(json.dumps({"result": "PASS", "datasets": {n: {k: v[k] for k in ("input_records", "eligible", "ineligible", "quality")} for n, v in datasets.items()},
                      "preprocessing_checks": len(fold_reports), "predictive_fits": 0, "risk_scores": 0,
                      "elapsed_seconds": round(elapsed, 3)}))


if __name__ == "__main__":
    main()
