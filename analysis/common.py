"""Raw-first input handling and aggregate-only analytical helpers.

These parsers inspect evidence. Their vocabulary is discovered separately in each
dataset, and is never fitted preprocessing or a production feature contract.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level", "storage_free_ratio",
    "ram_used_ratio", "process_count", "step_ratio", "hour_of_day", "noise_a", "noise_b", "noise_c",
)
CATEGORICAL = ("connection_type", "os_family", "app_build_channel")
RAW = ("session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions", "client_ua")
TRAIN_HEADER = (
    *RAW, *NUMERIC[:12], *CATEGORICAL, *NUMERIC[12:], "label",
)
COUNT_FIELDS = ("retry_count", "visible_network_count", "process_count")
UA_PATTERNS = (
    re.compile(r"GCApp/(\d+)\.(\d+)\.(\d+) \((\w+); build=(\w+)\)", re.I),
    re.compile(r"gcapp-(\d+)\.(\d+)\.(\d+)-(\w+) (\w+)", re.I),
    re.compile(r"(\w+) GCApp v(\d+)\.(\d+)\.(\d+) \[(\w+)\]", re.I),
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(raw):
    if raw == "":
        return None, "blank"
    try:
        value = float(raw)
    except (ValueError, TypeError):
        return None, "malformed"
    return (value, "finite") if math.isfinite(value) else (None, "nonfinite")


def timestamp(raw):
    if not raw:
        return None, "blank"
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if value.tzinfo is None:
            return None, "timezone_missing"
        return value.astimezone(timezone.utc), "valid"
    except (ValueError, TypeError):
        return None, "malformed"


def parse_ua(raw):
    for fmt, pattern in enumerate(UA_PATTERNS, 1):
        match = pattern.fullmatch(raw)
        if match:
            g = match.groups()
            if fmt == 1:
                major, minor, patch, os, channel = g
            elif fmt == 2:
                major, minor, patch, channel, os = g
            else:
                os, major, minor, patch, channel = g
            return {"format": fmt, "major": int(major), "minor": int(minor),
                    "patch": int(patch), "os": os.lower(), "channel": channel.lower()}
    return None


def parse_sensor(raw):
    """Strict JSON, including nonstandard NaN/Infinity and duplicate-key checks."""
    duplicate_keys = []

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                duplicate_keys.append(key)
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("nonstandard JSON constant")

    if not raw:
        return None, ["blank"]
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (ValueError, TypeError):
        return None, ["invalid_json"]
    if not isinstance(value, dict):
        return None, ["nonobject"]
    issues = ["duplicate_key"] if duplicate_keys else []
    for sensor, stats in value.items():
        if not isinstance(stats, dict):
            issues.append("nested_nonobject")
            continue
        if set(stats) != {"mean", "var", "n"}:
            issues.append("nested_keys")
        for key, item in stats.items():
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                issues.append("nested_nonnumeric")
            elif not math.isfinite(item):
                issues.append("nested_nonfinite")
            elif key == "var" and item < 0:
                issues.append("negative_variance")
            elif key == "n" and (item < 0 or not float(item).is_integer()):
                issues.append("invalid_sample_count")
    return value, issues


def read_raw(path, labelled):
    """No automatic NA recognition, dtype inference or source-file mutation."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader)
        rows, widths, structural = [], Counter(), []
        for index, values in enumerate(reader, 1):
            widths[len(values)] += 1
            if len(values) != len(header):
                structural.append(index)
                continue
            rows.append(dict(zip(header, values)))
    expected = TRAIN_HEADER if labelled else TRAIN_HEADER[:-1]
    info = {"sha256": sha256(path), "header": header, "columns": len(header),
            "logical_records": sum(widths.values()), "width_counts": widths,
            "structural_error_count": len(structural),
            "duplicate_headers": len(header) - len(set(header)),
            "schema_matches": set(header) == set(expected),
            "header_order_matches": header == list(expected)}
    if structural or info["duplicate_headers"] or not info["schema_matches"]:
        raise ValueError("CSV structural/schema audit failed; inspect source privately")
    return rows, info


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean_json(value), indent=2, sort_keys=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def private_directory(path):
    path = Path(path).resolve()
    repo = Path(__file__).resolve().parents[1]
    if path == repo or repo in path.parents:
        raise ValueError("Private evidence directory must be outside the public repository")
    path.mkdir(parents=True, exist_ok=True)
    return path


def distribution(values):
    x = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return {"finite": 0}
    q = x.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1])
    iqr = q.loc[.75] - q.loc[.25]
    return {"finite": len(x), "unique": x.nunique(), "mean": x.mean(),
            "std_ddof1": x.std(), "skew": x.skew(), "quantiles": q.to_dict(),
            "iqr": iqr, "iqr_outliers": int(((x < q.loc[.25] - 1.5*iqr) |
                                              (x > q.loc[.75] + 1.5*iqr)).sum()),
            "top_value_share": x.value_counts(normalize=True).iloc[0],
            "zero_count": int(x.eq(0).sum()), "negative_count": int(x.lt(0).sum()),
            "noninteger_count": int(x.mod(1).ne(0).sum()),
            "repeated_top_values_min_count5": x.value_counts().loc[lambda s: s>=5].head(8).to_dict()}


def analytical_frame(rows):
    """Ephemeral descriptive frame; explicitly not a production extractor."""
    frame = pd.DataFrame(rows)
    for name in NUMERIC:
        frame[name] = [number(r[name])[0] for r in rows]
    if "label" in frame:
        frame["label"] = frame["label"].astype(int)
    frame["timestamp"] = pd.to_datetime([timestamp(r["event_ts"])[0] for r in rows], utc=True)
    frame["utc_hour"] = frame.timestamp.dt.hour
    frame["utc_weekday"] = frame.timestamp.dt.dayofweek
    frame["hour_offset"] = (frame.hour_of_day - frame.utc_hour) % 24
    payloads = [parse_sensor(r["sensor_payload"])[0] for r in rows]
    sensors = sorted({s for payload in payloads if payload is not None for s in payload})
    frame["sensor_count"] = [len(p) if p is not None else np.nan for p in payloads]
    for sensor in sensors:
        frame[f"sensor_present:{sensor}"] = [int(sensor in p) if p is not None else np.nan for p in payloads]
        for stat in ("mean", "var", "n"):
            frame[f"sensor:{sensor}:{stat}"] = [
                p.get(sensor, {}).get(stat, np.nan)
                if p is not None and isinstance(p.get(sensor, {}), dict) else np.nan for p in payloads]
    permissions = [r["granted_permissions"].split(";") if r["granted_permissions"] else [] for r in rows]
    tokens = sorted({t.strip().lower() for parts in permissions for t in parts if t.strip()})
    frame["permission_count"] = [len(set(t.strip().lower() for t in parts if t.strip())) for parts in permissions]
    for token in tokens:
        frame[f"permission:{token}"] = [int(token in {t.strip().lower() for t in parts}) for parts in permissions]
    uas = [parse_ua(r["client_ua"]) for r in rows]
    for attr in ("format", "major", "minor", "patch"):
        frame[f"ua_{attr}"] = [u[attr] if u else np.nan for u in uas]
    return frame


def categorical_summary(frame, name, labelled=True):
    values = frame[name].fillna("<missing>").astype(str)
    counts = values.value_counts()
    result = {"cardinality": len(counts), "counts": counts.to_dict(),
              "rare_categories_lt_1pct": int((counts / len(frame) < .01).sum()),
              "rare_session_count": int(counts[counts / len(frame) < .01].sum())}
    if labelled:
        table = pd.crosstab(values, frame.label).reindex(columns=[0, 1], fill_value=0)
        result["by_class"] = {str(k): {"negative": int(row[0]), "positive": int(row[1]),
                                        "prevalence": row[1] / row.sum()}
                              for k, row in table.iterrows()}
        # Population description, not a significance test with independent sessions.
        expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.to_numpy().sum()
        chi = np.divide((table.to_numpy() - expected)**2, expected,
                        out=np.zeros_like(expected), where=expected > 0).sum()
        denom = len(frame) * min(table.shape[0]-1, table.shape[1]-1)
        result["cramers_v_unadjusted"] = float(np.sqrt(chi/denom)) if denom else None
    return result
