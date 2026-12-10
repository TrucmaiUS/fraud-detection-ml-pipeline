"""Deterministic N/C/S/T/P/U extraction; no fitting, IDs or operational state in predictors."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Mapping

from fraud_pipeline.schema import (
    CATEGORICAL, EXPECTED_MISSING, FEATURE_NAMES, KNOWN_CATEGORIES, PERMISSIONS,
    SAFE_INTEGER, SENSORS, STREAM_COLUMNS, STRUCTURED_NUMERIC, TIME_FEATURES,
)

ASCII_SPACE = " \t\r\n\v\f"
LOWER_ASCII = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
TOKEN = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)
PERMISSION_TOKEN = re.compile(r"[a-z][a-z0-9]*(?:[._][a-z0-9]+)*", re.ASCII)
TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", re.ASCII)
VERSION = r"(?P<major>[0-9]+)\.(?P<minor>[0-9]+)\.(?P<patch>[0-9]+)"
IDENTIFIER = r"[a-z][a-z0-9_]*"
UA_PATTERNS = tuple(re.compile(p, re.ASCII) for p in (
    rf"gcapp/{VERSION} \((?P<os>{IDENTIFIER}); build=(?P<channel>{IDENTIFIER})\)",
    rf"gcapp-{VERSION}-(?P<channel>{IDENTIFIER}) (?P<os>{IDENTIFIER})",
    rf"(?P<os>{IDENTIFIER}) gcapp v{VERSION} \[(?P<channel>{IDENTIFIER})\]",
))


@dataclass(frozen=True)
class RecordFeatures:
    values: tuple
    states: dict[str, str]
    issue_codes: tuple[str, ...]
    substantive_sources: tuple[str, ...]
    ua_metadata: dict[str, str]

    @property
    def has_substantive_information(self):
        return bool(self.substantive_sources)


def text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("Raw CSV fields must be strings or None")
    return value.strip(ASCII_SPACE)


def normalized(value):
    return text(value).translate(LOWER_ASCII)


def numeric_value(raw, *, integer=False, nonnegative=False, hour=False, json_number=False):
    """Validate exact decimal integrality before conversion; never round a fractional count."""
    if json_number:
        if not isinstance(raw, Decimal):
            return math.nan, "MALFORMED"
        number = raw
    else:
        raw = text(raw)
        if not raw:
            return math.nan, "MISSING"
        if not NUMBER.fullmatch(raw):
            return math.nan, "MALFORMED"
        try:
            number = Decimal(raw)
        except InvalidOperation:
            return math.nan, "MALFORMED"
    if not number.is_finite():
        return math.nan, "MALFORMED"
    if nonnegative and number < 0:
        return math.nan, "MALFORMED"
    if integer and (number != number.to_integral_value() or number.copy_abs() > SAFE_INTEGER):
        return math.nan, "MALFORMED"
    if hour and not 0 <= number <= 23:
        return math.nan, "MALFORMED"
    value = float(number)
    if not math.isfinite(value):
        return math.nan, "MALFORMED"
    return value, "OBSERVED_VALID"


class JSONObject:
    """Keep duplicate keys visible at every object level; never choose first/last values."""

    def __init__(self, pairs):
        self.values = {}
        self.duplicates = set()
        for key, value in pairs:
            if key in self.values:
                self.duplicates.add(key)
            else:
                self.values[key] = value


class NonstandardJSON(ValueError):
    pass


def reject_constant(value):
    raise NonstandardJSON("Nonstandard JSON numeric constant")


def json_decimal(token):
    """Keep an unrepresentable JSON number local to its measurement.

    The JSON decoder already checked numeric syntax. Decimal can still reject an
    exponent outside its representation range; a nonnumeric sentinel lets the
    existing measurement validator reject that value without losing siblings.
    """
    try:
        return Decimal(token)
    except InvalidOperation:
        return None


class Extraction:
    def __init__(self):
        self.values = {n: None if n in CATEGORICAL else math.nan for n in FEATURE_NAMES}
        self.states = {}
        self.issues = set()
        self.substantive = set()
        self.ua_metadata = {}

    def issue(self, kind, path):
        self.issues.add(f"{kind}:{path}")

    def missing(self, path, expected=False):
        self.states[path] = "MISSING"
        if not expected:
            self.issue("unexpected_missing", path)

    def sensor(self, raw):
        raw = text(raw)
        if not raw:
            self.missing("sensor_payload")
            self.sensor_missing_states("MISSING")
            return
        try:
            obj = json.loads(raw, object_pairs_hook=JSONObject, parse_int=json_decimal,
                             parse_float=json_decimal, parse_constant=reject_constant)
        except (json.JSONDecodeError, NonstandardJSON, RecursionError):
            self.invalid_sensor()
            return
        if not isinstance(obj, JSONObject):
            self.invalid_sensor()
            return
        known = set(obj.values) & set(SENSORS)
        unknown = set(obj.values) - set(SENSORS)
        if unknown:
            self.issue("unknown", "sensor_payload.keys")
        if obj.duplicates:
            self.issue("duplicate_key", "sensor_payload")
        self.values["sensor_count"] = float(len(known))
        self.states["sensor_count"] = "OBSERVED_VALID"
        self.states["sensor_payload"] = "OBSERVED_VALID" if known else "UNKNOWN_ONLY" if unknown else "VALID_EMPTY"
        if known or not obj.values:
            self.substantive.add("sensor_payload")
        for sensor in SENSORS:
            prefix = f"sensor_{sensor}"
            present = sensor in known
            self.values[f"sensor_present_{sensor}"] = float(present)
            self.states[f"sensor_present_{sensor}"] = "OBSERVED_VALID" if present else "ABSENT"
            if not present:
                for stat in ("mean", "var", "n"):
                    self.states[f"{prefix}_{stat}"] = "ABSENT"
                continue
            nested = obj.values[sensor]
            if sensor in obj.duplicates or not isinstance(nested, JSONObject):
                kind = "duplicate_key" if sensor in obj.duplicates else "malformed"
                self.issue(kind, f"sensor_payload.{sensor}")
                for stat in ("mean", "var", "n"):
                    self.states[f"{prefix}_{stat}"] = "AMBIGUOUS" if kind == "duplicate_key" else "MALFORMED"
                continue
            if set(nested.values) - {"mean", "var", "n"}:
                self.issue("unknown", f"sensor_payload.{sensor}.keys")
            if nested.duplicates:
                self.issue("duplicate_key", f"sensor_payload.{sensor}")
            for stat in ("mean", "var", "n"):
                name, path = f"{prefix}_{stat}", f"sensor_payload.{sensor}.{stat}"
                if stat in nested.duplicates:
                    self.states[name] = "AMBIGUOUS"
                    self.issue("duplicate_key", path)
                elif stat not in nested.values:
                    self.states[name] = "MISSING"
                    self.issue("unexpected_missing", path)
                else:
                    value, state = numeric_value(nested.values[stat], integer=stat == "n",
                                                 nonnegative=stat in ("var", "n"), json_number=True)
                    self.values[name], self.states[name] = value, state
                    if state != "OBSERVED_VALID":
                        self.issue("malformed", path)

    def sensor_missing_states(self, state):
        for name in FEATURE_NAMES:
            if name.startswith("sensor_") and name != "sensor_consistency":
                self.states[name] = state

    def invalid_sensor(self):
        self.states["sensor_payload"] = "INVALID"
        self.issue("malformed", "sensor_payload")
        self.sensor_missing_states("INVALID")

    def timestamp(self, raw):
        raw = text(raw)
        parsed = None
        if raw and TIMESTAMP.fullmatch(raw):
            try:
                parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw[-1] in "Zz" else raw).astimezone(timezone.utc)
            except (ValueError, OverflowError):
                pass
        if parsed is None:
            state = "INVALID" if raw else "MISSING"
            self.states["event_ts"] = state
            self.issue("malformed" if raw else "unexpected_missing", "event_ts")
            for name in TIME_FEATURES:
                self.states[name] = state
            return
        hour, day = 2 * math.pi * parsed.hour / 24, 2 * math.pi * parsed.weekday() / 7
        for name, value in zip(TIME_FEATURES, (math.sin(hour), math.cos(hour), math.sin(day), math.cos(day))):
            self.values[name], self.states[name] = value, "OBSERVED_VALID"
        self.states["event_ts"] = "OBSERVED_VALID"
        self.substantive.add("event_ts")

    def permissions(self, raw):
        raw = text(raw)
        names = [f"permission_{p.replace('.', '_')}" for p in PERMISSIONS] + ["permission_count"]
        if not raw:
            self.missing("granted_permissions")
            for name in names:
                self.states[name] = "MISSING"
            return
        tokens, malformed = set(), False
        for token in raw.split(";"):
            token = normalized(token)
            if PERMISSION_TOKEN.fullmatch(token):
                tokens.add(token)
            else:
                malformed = True
        if malformed:
            self.issue("malformed", "granted_permissions.tokens")
        if not tokens:
            self.states["granted_permissions"] = "NO_VALID_TOKENS"
            for name in names:
                self.states[name] = "MALFORMED"
            return
        known = tokens & set(PERMISSIONS)
        if tokens - set(PERMISSIONS):
            self.issue("unknown", "granted_permissions.tokens")
        self.states["granted_permissions"] = "OBSERVED_VALID" if known else "UNKNOWN_ONLY"
        self.values["permission_count"] = float(len(tokens))
        self.states["permission_count"] = "OBSERVED_VALID"
        for permission, name in zip(PERMISSIONS, names):
            self.values[name] = float(permission in tokens)
            self.states[name] = "OBSERVED_VALID" if permission in known else "ABSENT"
        if known:
            self.substantive.add("granted_permissions")

    def ua(self, raw):
        raw = re.sub(r"[ \t]+", " ", normalized(raw))
        match = next((m for p in UA_PATTERNS if (m := p.fullmatch(raw))), None)
        if match is None:
            state = "UNKNOWN" if raw else "MISSING"
            self.states["client_ua"] = state
            self.issue("unknown" if raw else "unexpected_missing", "client_ua")
            for part in ("major", "minor", "patch"):
                self.states[f"ua_{part}"] = state
            return
        versions = [numeric_value(match[part], integer=True, nonnegative=True) for part in ("major", "minor", "patch")]
        if any(s != "OBSERVED_VALID" for _, s in versions):
            self.states["client_ua"] = "INVALID"
            self.issue("malformed", "client_ua.version")
            for part in ("major", "minor", "patch"):
                self.states[f"ua_{part}"] = "INVALID"
            return
        self.states["client_ua"] = "OBSERVED_VALID"
        self.substantive.add("client_ua")
        for part, (value, state) in zip(("major", "minor", "patch"), versions):
            self.values[f"ua_{part}"], self.states[f"ua_{part}"] = value, state
        for key, structured in (("os", "os_family"), ("channel", "app_build_channel")):
            value = match[key]
            self.ua_metadata[key] = value
            if value not in KNOWN_CATEGORIES[structured]:
                self.issue("unknown", f"client_ua.{key}")
            if self.values[structured] is not None and value != self.values[structured]:
                self.issue("conflict", f"client_ua.{key}")


def extract_record(record: Mapping[str, str | None]) -> RecordFeatures:
    """Extract one exact 24-column record; dataset identity reservations live in validation.py."""
    if set(record) != set(STREAM_COLUMNS) or len(record) != len(STREAM_COLUMNS):
        raise ValueError("Per-record extraction requires the exact serving schema")
    result = Extraction()
    for name in STRUCTURED_NUMERIC:
        value, state = numeric_value(
            record[name], integer=name in ("retry_count", "visible_network_count", "process_count", "hour_of_day"),
            nonnegative=name in ("handshake_ms", "scan_duration_ms", "session_duration_s", "retry_count", "visible_network_count", "process_count"),
            hour=name == "hour_of_day",
        )
        result.values[name], result.states[name] = value, state
        if state == "OBSERVED_VALID":
            result.substantive.add(name)
        elif state == "MALFORMED":
            result.issue("malformed", name)
        elif name not in EXPECTED_MISSING:
            result.issue("unexpected_missing", name)
    for name in CATEGORICAL:
        value = normalized(record[name])
        if not value:
            result.missing(name)
        elif not TOKEN.fullmatch(value):
            result.states[name] = "MALFORMED"
            result.issue("malformed", name)
        else:
            result.values[name] = value
            known = value in KNOWN_CATEGORIES[name]
            state = "UNKNOWN" if not known else "UNINFORMATIVE_UNKNOWN" if name == "connection_type" and value == "unknown" else "OBSERVED_VALID"
            result.states[name] = state
            if state == "OBSERVED_VALID":
                result.substantive.add(name)
            elif not known:
                result.issue("unknown", name)
    result.sensor(record["sensor_payload"])
    result.timestamp(record["event_ts"])
    result.permissions(record["granted_permissions"])
    result.ua(record["client_ua"])
    return RecordFeatures(tuple(result.values[n] for n in FEATURE_NAMES), result.states,
                          tuple(sorted(result.issues)), tuple(sorted(result.substantive)), result.ua_metadata)
