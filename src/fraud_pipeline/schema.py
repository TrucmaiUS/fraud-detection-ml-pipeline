"""Explicit v1.0.0 predictive boundary; metadata never enters this allowlist."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.0"
STRUCTURED_NUMERIC = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level", "storage_free_ratio",
    "ram_used_ratio", "process_count", "step_ratio", "hour_of_day", "noise_a", "noise_b", "noise_c",
)
CATEGORICAL = ("connection_type", "os_family", "app_build_channel")
KNOWN_CATEGORIES = {
    "connection_type": ("wifi", "cellular", "ethernet", "unknown"),
    "os_family": ("os_a", "os_b", "os_c"),
    "app_build_channel": ("stable", "beta", "internal"),
}
SENSORS = ("accel", "gyro", "grav", "rot", "mag", "prox", "baro", "light")
PERMISSIONS = ("accounts", "camera", "contacts", "loc.coarse", "loc.fine", "net.state",
               "phone.state", "sms", "storage.read", "wifi.state")
SENSOR_FEATURES = ("sensor_count",) + tuple(f"sensor_present_{s}" for s in SENSORS) + tuple(
    f"sensor_{s}_{stat}" for s in SENSORS for stat in ("mean", "var", "n"))
TIME_FEATURES = ("event_utc_hour_sin", "event_utc_hour_cos",
                 "event_utc_weekday_sin", "event_utc_weekday_cos")
PERMISSION_FEATURES = tuple(f"permission_{p.replace('.', '_')}" for p in PERMISSIONS) + ("permission_count",)
UA_FEATURES = ("ua_major", "ua_minor", "ua_patch")
FEATURE_NAMES = STRUCTURED_NUMERIC + CATEGORICAL + SENSOR_FEATURES + TIME_FEATURES + PERMISSION_FEATURES + UA_FEATURES
NUMERIC = tuple(n for n in FEATURE_NAMES if n not in CATEGORICAL)
STREAM_COLUMNS = (
    "session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions", "client_ua",
    *STRUCTURED_NUMERIC[:12], *CATEGORICAL, *STRUCTURED_NUMERIC[12:],
)
TRAIN_COLUMNS = STREAM_COLUMNS + ("label",)
GROUPS = dict(zip(FEATURE_NAMES, ("structured_numeric",)*15 + ("structured_categorical",)*3
                  + ("sensor",)*33 + ("timestamp",)*4 + ("permissions",)*11 + ("ua_version",)*3))
SAFE_INTEGER = 2**53 - 1
EXPECTED_MISSING = frozenset(("sensor_consistency", "battery_level"))


class SchemaInvariantError(RuntimeError):
    """Implementation/configuration invariant failure, never a recoverable data issue."""


def load_contract(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "configs/feature_schema.v1.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    entries = schema["features"]
    if (schema["schema_version"] != SCHEMA_VERSION or len(entries) != 69
            or tuple(f["name"] for f in entries) != FEATURE_NAMES
            or tuple(f["order"] for f in entries) != tuple(range(69))
            or tuple(schema["input_schema"]["train_columns"]) != TRAIN_COLUMNS
            or tuple(schema["input_schema"]["stream_columns"]) != STREAM_COLUMNS
            or tuple(schema["sensor_vocabulary"]) != SENSORS
            or tuple(schema["permission_vocabulary"]) != PERMISSIONS
            or schema["known_categories"] != {k: list(v) for k, v in KNOWN_CATEGORIES.items()}):
        raise SchemaInvariantError("Code and canonical schema are incompatible")
    for entry in entries:
        name = entry["name"]
        source = name if name in STRUCTURED_NUMERIC + CATEGORICAL else {
            "sensor": "sensor_payload", "timestamp": "event_ts",
            "permissions": "granted_permissions", "ua_version": "client_ua",
        }[GROUPS[name]]
        if (entry["group"] != GROUPS[name] or entry["provenance"] != [source]
                or entry["source"] != source or not entry["predictor"] or not entry["nullable"]
                or entry["ablation_dependencies"] != [GROUPS[name]]
                or entry["dtype"] != ("nullable_string" if name in CATEGORICAL else "float64")):
            raise SchemaInvariantError("Invalid feature type/provenance contract")
    return schema


def feature_names_for(variant="F01"):
    """Static approved ablation mapping; this function does not execute experiments."""
    removed = {"F00": {"sensor", "timestamp", "permissions", "ua_version"}, "F01": set(),
               "F02": {"sensor"}, "F03": {"timestamp"}, "F04": {"permissions"}, "F05": {"ua_version"}}
    if variant not in removed:
        raise ValueError("Only approved F00-F05 mappings are available")
    return tuple(n for n in FEATURE_NAMES if GROUPS[n] not in removed[variant])


def canonical_frame(records, index=None):
    """Construct the same typed frame from batch or single-record extraction results."""
    frame = pd.DataFrame([r.values for r in records], columns=FEATURE_NAMES, index=index)
    for name in NUMERIC:
        frame[name] = frame[name].astype("float64")
    for name in CATEGORICAL:
        frame[name] = frame[name].astype(pd.StringDtype(storage="python"))
    validate_frame(frame)
    return frame


def validate_frame(frame, names=FEATURE_NAMES):
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != tuple(names):
        raise SchemaInvariantError("Canonical feature names/order mismatch; metadata is forbidden")
    for name in names:
        if name in CATEGORICAL:
            if not isinstance(frame[name].dtype, pd.StringDtype):
                raise SchemaInvariantError("Canonical categories require nullable string dtype")
            if not frame[name].dropna().str.fullmatch(r"[a-z][a-z0-9_]*", flags=re.ASCII).all():
                raise SchemaInvariantError("Invalid canonical category token")
        elif frame[name].dtype != np.dtype("float64") or np.isinf(frame[name].to_numpy()).any():
            raise SchemaInvariantError("Canonical numeric dtype or finite/missing invariant failed")
        else:
            observed = frame[name].dropna().to_numpy()
            binary = name.startswith("sensor_present_") or name in PERMISSION_FEATURES[:-1]
            integral = binary or name in ("retry_count", "visible_network_count", "process_count", "hour_of_day", "sensor_count", "permission_count") or name.endswith("_n") or name in UA_FEATURES
            nonnegative = integral or name in ("handshake_ms", "scan_duration_ms", "session_duration_s") or name.endswith("_var")
            if (integral and ((observed != np.floor(observed)).any() or (np.abs(observed) > SAFE_INTEGER).any())
                    or nonnegative and (observed < 0).any()
                    or binary and (observed > 1).any()
                    or name == "hour_of_day" and (observed > 23).any()
                    or name == "sensor_count" and (observed > 8).any()
                    or name in TIME_FEATURES and (np.abs(observed) > 1).any()):
                raise SchemaInvariantError("Canonical feature constraint violated")
    if set(SENSOR_FEATURES) <= set(names):
        flags = frame.loc[:, [f"sensor_present_{s}" for s in SENSORS]]
        known = frame.sensor_count.notna()
        if (flags.loc[known].isna().any().any() or flags.loc[~known].notna().any().any()
                or not (frame.loc[known, "sensor_count"] == flags.loc[known].sum(axis=1)).all()):
            raise SchemaInvariantError("Sensor coverage/count invariant failed")
        for sensor in SENSORS:
            absent = frame[f"sensor_present_{sensor}"].eq(0) | ~known
            if frame.loc[absent, [f"sensor_{sensor}_{s}" for s in ("mean", "var", "n")]].notna().any().any():
                raise SchemaInvariantError("Absent/invalid sensor cannot have observed statistics")
    if set(PERMISSION_FEATURES) <= set(names):
        known = frame.permission_count.notna()
        flags = frame.loc[:, PERMISSION_FEATURES[:-1]]
        if (flags.loc[known].isna().any().any() or flags.loc[~known].notna().any().any()
                or (frame.loc[known, "permission_count"] < 1).any()
                or (frame.loc[known, "permission_count"] < flags.loc[known].sum(axis=1)).any()):
            raise SchemaInvariantError("Permission count/coverage invariant failed")
