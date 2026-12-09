"""Explicit compatibility for trusted, private monitoring references; never fits.

Hashes bind a trusted manifest, not publisher authenticity or safe untrusted pickle.
Legacy A17 references must be packaged explicitly offline; serving never repairs them.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from pickle import UnpicklingError

import joblib
import numpy as np

from fraud_pipeline.artifacts import ROOT, file_sha, fingerprint, runtime
from fraud_pipeline.extension_monitor import WindowMonitor
from fraud_pipeline.extension_novelty import ReferenceNovelty, NUMERICS
from fraud_pipeline.schema import CATEGORICAL, SCHEMA_VERSION, load_contract

VERSION = "1.0.0"
CONFIG_PATHS = ("configs/monitoring.v1.json", "configs/extensions.a17.v1.json",
                "configs/extensions.context.a17.v1.json")
IMPLEMENTATIONS = tuple("src/fraud_pipeline/"+name+".py" for name in (
    "monitoring_profiles", "extension_novelty", "extension_monitor", "extension_direct",
    "extension_explain", "extension_replay"))


class ProfileLoadError(ValueError):
    """An explicitly requested monitoring profile is incompatible; reject before ingestion."""


def require(condition, message):
    if not condition: raise ProfileLoadError(message)


def configuration():
    return json.loads((ROOT/CONFIG_PATHS[0]).read_text(encoding="utf-8"))


def binding(loaded):
    require(loaded.manifest["release_id"] == configuration()["model_release"], "Monitoring requires the U01 release")
    return {"model_release": loaded.manifest["release_id"],
            "model_manifest_sha256": fingerprint(loaded.manifest),
            "model_components": loaded.manifest["components"],
            "canonical_schema_version": SCHEMA_VERSION,
            "canonical_schema_sha256": fingerprint(load_contract()),
            "transformed_layout_sha256": fingerprint(loaded.inference.preprocessor.get_feature_names_out().tolist()),
            "configuration_sha256": {name: file_sha(ROOT/name) for name in CONFIG_PATHS},
            "implementation_sha256": {name: file_sha(ROOT/name) for name in IMPLEMENTATIONS},
            "runtime": runtime()}


def reference_identity(kind, source_sha256, origin_sha256, proper_rows, calibration_rows):
    """Identity hashes and aggregate support only; never account/session keys or raw rows."""
    return {"kind": kind, "source_sha256": source_sha256, "origin_sha256": origin_sha256,
            "proper_rows": proper_rows, "calibration_rows": calibration_rows,
            "protocol_sha256": file_sha(ROOT/CONFIG_PATHS[1])}


def validate_reference(identity, loaded):
    require(type(identity) is dict and set(identity) == {
        "kind", "source_sha256", "origin_sha256", "proper_rows", "calibration_rows", "protocol_sha256"}, "Reference identity fields mismatch")
    require(identity["kind"] in ("private_training_reference", "synthetic_demo"), "Unsupported reference kind")
    for name in ("source_sha256", "origin_sha256", "protocol_sha256"):
        require(type(identity[name]) is str and re.fullmatch(r"[0-9a-f]{64}", identity[name]) is not None, "Invalid reference fingerprint")
    require(type(identity["proper_rows"]) is int and identity["proper_rows"] >= 128, "Insufficient reference support")
    require(type(identity["calibration_rows"]) is int and 2 <= identity["calibration_rows"] <= 2048, "Invalid calibration support")
    require(identity["protocol_sha256"] == file_sha(ROOT/CONFIG_PATHS[1]), "Reference protocol mismatch")
    if identity["kind"] == "private_training_reference":
        require(identity["source_sha256"] == loaded.manifest["training"]["source_sha256"], "Reference training source mismatch")


def validate_state(profile, identity):
    require(type(profile) is dict and set(profile) == {
        "novelty", "monitor", "risk_median", "semantics", "source_sha256", "config_sha256"}, "Unsupported profile payload")
    require(profile["source_sha256"] == identity["source_sha256"] and
            profile["config_sha256"] == identity["protocol_sha256"], "Payload reference identity mismatch")
    require(type(profile["semantics"]) is str, "Invalid profile semantics")
    require(type(profile["risk_median"]) in (int, float) and np.isfinite(profile["risk_median"]) and
            0 <= profile["risk_median"] <= 1, "Invalid risk reference")
    novelty, monitor = profile["novelty"], profile["monitor"]
    require(type(novelty) is ReferenceNovelty and set(vars(novelty)) == {
        "method", "numeric_reference", "category_reference", "forest", "calibration"}, "Unsupported novelty fitted class/state")
    require(novelty.method == configuration()["novelty_method"] and novelty.forest is None, "Unsupported novelty method")
    require(tuple(novelty.numeric_reference) == NUMERICS and tuple(novelty.category_reference) == CATEGORICAL, "Novelty feature layout mismatch")
    for values in novelty.numeric_reference.values():
        require(len(values) == 3 and np.isfinite(values).all() and values[1] > 0 and 0 < values[2] < 1, "Invalid robust reference state")
    n = identity["proper_rows"]
    for counts, denominator in novelty.category_reference.values():
        require(type(counts) is dict and counts and all(type(k) is str and
            (k == "__MISSING__" or re.fullmatch(r"[a-z][a-z0-9_]*", k)) and type(v) is int and v >= 0 for k,v in counts.items()), "Invalid category reference")
        require(sum(counts.values()) == n and denominator == n+len(counts)+1, "Category reference support mismatch")
    calibration = novelty.calibration
    require(type(calibration) is np.ndarray and calibration.dtype == np.dtype("float64") and
            calibration.shape == (identity["calibration_rows"],) and np.isfinite(calibration).all() and
            (np.diff(calibration) >= 0).all(), "Invalid novelty calibration")
    require(type(monitor) is WindowMonitor and set(vars(monitor)) == {
        "window", "minimum", "stride", "consecutive", "cooldown", "count", "check", "suppressed",
        "streak", "last_alert", "reference", "quality_reference"}, "Unsupported monitor state")
    config = configuration()
    require((monitor.window.maxlen, monitor.minimum, monitor.stride, monitor.consecutive, monitor.cooldown) ==
        (config["window"], config["minimum_support"], config["stride"], config["consecutive_checks"], config["cooldown_checks"]), "Monitor configuration mismatch")
    require(not monitor.window and monitor.count == monitor.check == monitor.suppressed == 0 and
            not monitor.streak and not monitor.last_alert, "Profile contains replay state; fresh reference required")
    require(monitor.quality_reference == {"recovered": 0., "failed": 0.}, "Quality reference mismatch")
    require(tuple(monitor.reference) == NUMERICS+("risk", "novelty")+CATEGORICAL, "Monitor feature layout mismatch")
    for name, ref in monitor.reference.items():
        require(0 <= ref["missing_rate"] <= 1 and np.isfinite(ref["missing_rate"]), "Invalid missingness reference")
        if name in CATEGORICAL:
            require(set(ref) == {"vocabulary", "counts", "missing_rate"} and tuple(sorted(ref["counts"])) == ref["vocabulary"], "Invalid monitor vocabulary")
            require(all(type(k) is str and type(v) is int and v >= 0 for k,v in ref["counts"].items()) and sum(ref["counts"].values()) == n, "Invalid categorical support")
        else:
            require(set(ref) == {"edges", "counts", "missing_rate"}, "Invalid histogram fields")
            edges, counts = ref["edges"], ref["counts"]
            require(type(edges) is np.ndarray and 2 <= len(edges) <= 11 and edges.dtype == np.dtype("float64") and
                np.isneginf(edges[0]) and np.isposinf(edges[-1]) and np.isfinite(edges[1:-1]).all() and (np.diff(edges)>0).all(), "Invalid histogram edges")
            require(type(counts) is np.ndarray and counts.shape == (len(edges)-1,) and counts.dtype.kind in "iu" and
                (counts >= 0).all() and int(counts.sum()) == round(n*(1-ref["missing_rate"])), "Invalid histogram support")


@dataclass(frozen=True)
class ValidatedProfile:
    data: dict
    manifest: dict

    def __getitem__(self, name): return self.data[name]


def package_profile(profile, directory, loaded, identity, original_bytes=None):
    """Explicit offline packaging of existing fitted state; exclusive destination, no fitting."""
    validate_reference(identity, loaded); validate_state(profile, identity)
    directory = Path(directory)
    buffer = BytesIO()
    if original_bytes is None: joblib.dump(profile, buffer, compress=3); payload = buffer.getvalue()
    else:
        payload = original_bytes
        require(hashlib.sha256(payload).hexdigest() == identity["origin_sha256"], "Original reference bytes mismatch")
    manifest = {"format": "trusted.experimental.monitoring", "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(), "binding": binding(loaded),
        "reference": identity, "reference_id": fingerprint(identity), "fitted_state_hash": joblib.hash(profile),
        "component": {"filename": "profile.joblib", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}
    directory.mkdir(parents=True, exist_ok=False)
    (directory/"profile.joblib").write_bytes(payload)
    (directory/"manifest.json").write_bytes((json.dumps(manifest, indent=2, allow_nan=False)+"\n").encode())
    return {"reference_id": manifest["reference_id"], "manifest_sha256": file_sha(directory/"manifest.json")}


def load_profile(directory, loaded, expected_reference_id, expected_manifest_sha256):
    """Reject incompatible/incorrect identity and bytes BEFORE trusted deserialization."""
    directory = Path(directory)
    try:
        manifest_bytes = (directory/"manifest.json").read_bytes()
        require(hashlib.sha256(manifest_bytes).hexdigest() == expected_manifest_sha256, "Monitoring manifest checksum mismatch")
        def pairs(items):
            require(len({key for key, value in items}) == len(items), "Duplicate monitoring manifest key")
            return dict(items)
        def constant(value): raise ProfileLoadError("Nonstandard monitoring JSON constant")
        manifest = json.loads(manifest_bytes, object_pairs_hook=pairs, parse_constant=constant)
        require(type(manifest) is dict and set(manifest) == {
            "format", "version", "created_utc", "binding", "reference", "reference_id", "fitted_state_hash", "component"}, "Invalid monitoring manifest")
        require((manifest["format"], manifest["version"]) == ("trusted.experimental.monitoring", VERSION), "Unsupported monitoring profile version")
        timestamp = datetime.fromisoformat(manifest["created_utc"].replace("Z", "+00:00"))
        require(timestamp.utcoffset() is not None and timestamp.utcoffset().total_seconds() == 0, "Profile timestamp must be UTC")
        require(manifest["binding"] == binding(loaded), "Profile model/schema/configuration/implementation/runtime mismatch")
        validate_reference(manifest["reference"], loaded)
        require(manifest["reference_id"] == expected_reference_id == fingerprint(manifest["reference"]), "Unexpected reference identity")
        component = manifest["component"]
        require(set(component) == {"filename", "bytes", "sha256"} and component["filename"] == "profile.joblib", "Invalid profile component")
        payload = (directory/"profile.joblib").read_bytes()
        require(type(component["bytes"]) is int and len(payload) == component["bytes"] and
                hashlib.sha256(payload).hexdigest() == component["sha256"], "Profile component checksum/size mismatch")
        profile = joblib.load(BytesIO(payload))
        validate_state(profile, manifest["reference"])
        require(joblib.hash(profile) == manifest["fitted_state_hash"], "Profile fitted-state mismatch")
        return ValidatedProfile(profile, manifest)
    except ProfileLoadError: raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError, ImportError, UnpicklingError) as error:
        raise ProfileLoadError("Monitoring profile is missing, malformed or incompatible") from error
