"""A10: exactly fifteen I00/F01 fits on existing S03 partitions; no later-stage execution."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from analysis.common import clean_json, private_directory, sha256, write_json
from analysis.freeze import fingerprint, run as verify_frozen
from experiments.config import effective_parameters, estimator_for, load_config
from experiments.metrics import aggregate_folds, evaluate
from fraud_pipeline.inference import FittedInference, ScoreInvariantError, positive_class_scores
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.validation import extract_dataset


class ExperimentIntegrityError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ExperimentIntegrityError(message)


def timed(trace, phase, operation):
    trace["active_phase"] = phase
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        return operation()
    finally:
        trace.setdefault("timings", {})[phase] = {"wall_seconds": time.perf_counter()-wall,
                                                  "process_cpu_seconds": time.process_time()-cpu}


def fit_partition(frame, labels, fold, preprocessor, estimator, trace=None):
    """One fit boundary, also independently tested with spies; no full-data fitted state."""
    trace = trace if trace is not None else {}
    train_indices, validation_indices = fold["train"], fold["validation"]
    require(not set(train_indices) & set(validation_indices), "Training/validation indices overlap")
    require(frame.index.tolist() == list(range(len(frame))), "Canonical original source index mapping changed")
    train, valid = frame.iloc[train_indices], frame.iloc[validation_indices]
    require(train.index.tolist() == train_indices and valid.index.tolist() == validation_indices,
            "Partition order changed")
    train_labels = np.asarray(labels)[train_indices]
    timed(trace, "preprocessor_fit", lambda: preprocessor.fit(train))
    before = joblib.hash(preprocessor)
    transformed_train = timed(trace, "training_transform", lambda: preprocessor.transform(train))
    transformed_valid = timed(trace, "validation_transform", lambda: preprocessor.transform(valid))
    require(joblib.hash(preprocessor) == before, "Transform mutated learned training preprocessing state")
    require(len(transformed_train) == len(train) and len(transformed_valid) == len(valid), "Transform dropped rows")
    timed(trace, "estimator_fit", lambda: estimator.fit(transformed_train, train_labels))
    scores = timed(trace, "validation_scoring", lambda: positive_class_scores(estimator, transformed_valid))
    require(joblib.hash(preprocessor) == before, "Scoring mutated preprocessing state")
    return scores, {
        "original_indices_preserved": True, "train_only_preprocessing_fit": True,
        "preprocessing_state_unchanged_after_transform": True,
        "training_rows": len(train), "validation_rows": len(valid),
        "encoded_dimension": int(transformed_valid.shape[1]),
        "transformed_dtype": str(transformed_valid.dtype),
        "preprocessing_state_fingerprint": before,
        "training_indices_sha256": fingerprint(train_indices),
        "validation_indices_sha256": fingerprint(validation_indices),
    }


def hardware():
    model = "not reported"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        model = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith("model name")), model)
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {"system": platform.system(), "machine": platform.machine(), "cpu_model": model,
            "visible_logical_cpus": os.cpu_count(), "cgroup_cpu_max": quota.read_text().strip() if quota.exists() else None,
            "thread_environment": {key: os.environ.get(key) for key in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "threadpools": [{k: item.get(k) for k in ("user_api", "internal_api", "num_threads", "version", "architecture")}
                            for item in threadpool_info()]}


def compose_results(rows):
    return {model: {metric: aggregate_folds([r for r in rows if r["model_id"] == model], metric)
                   for metric in ("average_precision", "roc_auc", "recall_at_fpr_le_0.01")}
            for model in ("M01", "M02", "M03", "M04", "M08")}


def save_private_predictions(path, outcomes, validation_indices, scores):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_index_zero_based", "record_index", "session_id", "account_id", "label", "positive_score"])
        for index, score in zip(validation_indices, scores, strict=True):
            row = outcomes[index]
            writer.writerow([index, row.record_index, row.session_id, row.account_id, row.label, float(score)])


def convergence(estimator, captured):
    result = {"convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in captured)}
    for name in ("n_iter_", "loss_", "n_layers_", "n_outputs_"):
        if hasattr(estimator, name):
            result[name] = clean_json(getattr(estimator, name))
    parameters = estimator.get_params()
    if "early_stopping" in parameters:
        result["early_stopping"] = parameters["early_stopping"]
    if hasattr(estimator, "validation_scores_"):
        result["internal_validation_scores_present"] = estimator.validation_scores_ is not None
    return result


def run(args):
    root = Path(__file__).resolve().parents[1]
    config_path = root/"configs/experiments.stage_a.v1.json"
    config = load_config(config_path)
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    require(not (report_dir/"results.json").exists() and not (report_dir/"effective_parameters.json").exists(),
            "Refusing to overwrite existing experiment reports; use a new report directory for an explicit reproduction")
    evidence_root = private_directory(args.evidence_dir)
    run_name = "stage-a-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    private_run = evidence_root/run_name
    private_run.mkdir(exist_ok=False)
    print("Stage A private evidence directory:", run_name, flush=True)
    total_start = time.perf_counter()
    config_sha = sha256(config_path)
    tracked_sources = list((root/"experiments").glob("*.py")) + list((root/"src/fraud_pipeline").glob("*.py"))
    implementation = {str(path.relative_to(root)): sha256(path) for path in sorted(tracked_sources)}
    phase2 = json.loads((root/"reports/phase2/verification.json").read_text())
    for name, expected in phase2["implementation_sha256"].items():
        require(sha256(root/"src/fraud_pipeline"/name) == expected, "Accepted A9 implementation fingerprint mismatch")
    require(sha256(root/"configs/feature_schema.v1.json") == phase2["schema_sha256"], "Canonical schema changed")
    require(sha256(root/"configs/preprocessing.v1.json") == phase2["preprocessing_config_sha256"], "A9 preprocessing policy changed")
    extraction_trace = {}
    proof = timed(extraction_trace, "frozen_binding_verification", lambda: verify_frozen(
        args.train, args.frozen_private_dir, root/"configs/evaluation.v1.json",
        root/"reports/phase1/evaluation_freeze.json", root/"reports/phase1/splits.json", verify_only=True))
    frozen_path = Path(args.frozen_private_dir)/"frozen/s03.v1.json"
    frozen_sha = sha256(frozen_path)
    frozen = json.loads(frozen_path.read_text())
    frame, outcomes = timed(extraction_trace, "shared_training_extraction", lambda: extract_dataset(args.train, training=True))
    require(all(o.eligible for o in outcomes), "Eligibility changes frozen evaluation coverage; stop for review")
    require([[o.session_id, o.account_id] for o in outcomes] == frozen["row_identity_private"], "Original row identity/order mismatch")
    labels = np.asarray([o.label for o in outcomes], dtype=np.int64)
    original_frame_hash = joblib.hash(frame)
    originals = {"train": sha256(args.train), "frozen": frozen_sha,
                 "schema": phase2["schema_sha256"], "preprocessing": phase2["preprocessing_config_sha256"]}
    effective = clean_json(effective_parameters(config))
    prepared = {"created_utc_before_predictive_fits": datetime.now(timezone.utc).isoformat(),
        "approval": "A10", "experiment_config": config, "experiment_config_sha256": config_sha,
        "effective_estimators": effective, "implementation_sha256": implementation,
        "evaluation_config_sha256": proof["binding"]["config_sha256"],
        "preprocessing_config_sha256": originals["preprocessing"], "schema_sha256": originals["schema"],
        "source_sha256": originals["train"], "frozen_document_sha256": frozen_sha,
        "partition_set_sha256": proof["partition_set_sha256"],
        "runtime": {"python": platform.python_version(), **{n: version(n) for n in
            ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl")}},
        "hardware_and_cpu_control": hardware(),
        "timing_boundaries": "perf_counter wall / process_time CPU per phase. Estimator fit excludes extraction/preprocessing/scoring/serialization. Total includes setup and IO. No serving latency benchmark."}
    # Complete parameters/defaults are persisted before any classifier fitting/results.
    write_json(report_dir/"effective_parameters.json", prepared)
    write_json(private_run/"effective_parameters.json", prepared)
    rows = [{"model_id": model, "fold": fold, "experiment_id": f"A-{model}-I00-F01-S03-f{fold}",
             "status": "NOT_RUN", "metrics": None, "reason": "Pending authorized execution"}
            for model in config["model_order"] for fold in config["folds"]]
    failure = None
    for row in rows:
        model, fold_number = row["model_id"], row["fold"]
        fold = next(f for f in frozen["folds"] if f["fold"] == fold_number)
        destination = private_run/row["experiment_id"]
        destination.mkdir()
        row.update({"reason": None, "warnings": [], "config_sha256": config_sha,
                    "effective_estimator_sha256": fingerprint(effective[model]),
                    "composition": next(f for f in proof["folds"] if f["fold"] == fold_number)})
        trace, captured = {}, []
        fit_start = time.perf_counter()
        print("Starting", row["experiment_id"], flush=True)
        try:
            preprocessor, estimator = ModelPreprocessor(model), estimator_for(config, model)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                scores, integrity = fit_partition(frame, labels, fold, preprocessor, estimator, trace)
                metrics = timed(trace, "metric_evaluation", lambda: evaluate(labels[fold["validation"]], scores))
            require(clean_json(estimator.get_params()) == effective[model]["parameters"], "Estimator settings changed during fitting")
            require(joblib.hash(frame) == original_frame_hash, "Training orchestration mutated canonical source frame")
            if model == "M01":
                require(np.ptp(scores) == 0 and abs(metrics["average_precision"]-labels[fold["validation"]].mean()) < 1e-12
                        and metrics["roc_auc"] == 0.5 and metrics["recall_at_fpr_le_0.01"]["recall"] == 0,
                        "Constant-prior Dummy sanity check failed")
            manifest = preprocessor.manifest()
            row.update({"status": "PASS", "metrics": metrics, "integrity": integrity,
                        "convergence": convergence(estimator, captured),
                        "classes": estimator.classes_.tolist(), "positive_class_index": int(np.flatnonzero(estimator.classes_ == 1)[0]),
                        "preprocessing_output_names_sha256": fingerprint(manifest["output_names"]),
                        "preprocessing_manifest_sha256": fingerprint(manifest)})
            write_json(destination/"preprocessing.json", manifest)
            timed(trace, "private_serialization", lambda: joblib.dump(FittedInference(preprocessor, estimator), destination/"fold_inference.joblib", compress=3))
            save_private_predictions(destination/"heldout_predictions.csv", outcomes, fold["validation"], scores)
            write_json(destination/"reuse_identity.json", {**row, "effective_estimator": effective[model],
                "frozen_document_sha256": frozen_sha, "partition_set_sha256": proof["partition_set_sha256"],
                "implementation_sha256": implementation, "fold_inference_sha256": sha256(destination/"fold_inference.joblib"),
                "heldout_predictions_sha256": sha256(destination/"heldout_predictions.csv")})
        except Exception as error:
            # A failed experiment aborts this run. It is never a recoverable record error
            # or a reason to drop the fold/adjust settings/retry using held-out results.
            failure = error
            row.update({"status": "FAIL", "metrics": None,
                        "reason": f"{type(error).__name__} during {trace.get('active_phase', 'setup')}; details retained privately"})
            (destination/"failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        row["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in captured]
        row["timings"] = trace.get("timings", {})
        row["total_fold_wall_seconds"] = time.perf_counter()-fit_start
        write_json(destination/"result.json", row)
        write_json(private_run/"progress.json", rows)
        print(json.dumps({"experiment": row["experiment_id"], "status": row["status"],
                          "fit_wall_seconds": row["timings"].get("estimator_fit", {}).get("wall_seconds"),
                          "warnings": len(row["warnings"]), "metrics": row["metrics"]}), flush=True)
        if failure is not None:
            break
    require(sha256(args.train) == originals["train"] and sha256(frozen_path) == originals["frozen"], "Immutable source/assignments changed")
    require(sha256(config_path) == config_sha and all(sha256(root/p) == s for p, s in implementation.items()), "Experiment code/config changed during execution")
    result = {"stage": "A", "version": "1.0.0", "approval": "A10", "imbalance": "I00", "features": "F01",
        "intended_fits": 15, "status_counts": {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "NOT_RUN", "INCOMPATIBLE")},
        "prepared_config_sha256": sha256(report_dir/"effective_parameters.json"),
        "experiment_config_sha256": config_sha, "frozen_document_sha256": frozen_sha,
        "partition_set_sha256": proof["partition_set_sha256"], "rows": rows,
        "aggregate": compose_results(rows), "setup_timings": extraction_trace["timings"],
        "total_run_wall_seconds": time.perf_counter()-total_start, "original_sources_and_folds_unchanged": True,
        "phase_status": "Phase 3 IN PROGRESS; Stage A review only, not final selection",
        "private_objects_and_predictions_retained": True,
        "deferred": ["Stage B-E", "I04/I05", "F06/subgroup predictive diagnostics", "Final selection/refit/artifact", "Phase 4"]}
    write_json(report_dir/"results.json", result)
    write_json(private_run/"results.json", result)
    print("Stage A status:", result["status_counts"], "total wall seconds:", result["total_run_wall_seconds"], flush=True)
    if failure is not None:
        raise ExperimentIntegrityError("Stage A aborted after a failed fit; remaining registry entries are NOT_RUN") from failure
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--frozen-private-dir", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--report-dir", default="reports/phase3/stage_a")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
