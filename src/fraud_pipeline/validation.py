"""Dataset structure/identity handling surrounding the shared per-record extractor."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from fraud_pipeline.features import RecordFeatures, extract_record
from fraud_pipeline.schema import STREAM_COLUMNS, TRAIN_COLUMNS, canonical_frame


class InputSystemError(ValueError):
    """Dataset structure or lost logical CSV boundaries; abort ingestion."""


class TrainingMetadataError(ValueError):
    """Invalid training label/group; requires review rather than a changed partition."""


def validate_header(header, training=False):
    expected = TRAIN_COLUMNS if training else STREAM_COLUMNS
    if len(header) != len(set(header)) or set(header) != set(expected) or len(header) != len(expected):
        raise InputSystemError("Missing, duplicate or unexpected input columns")


@dataclass(frozen=True)
class RawRecord:
    record_index: int
    fields: dict | None


@dataclass(frozen=True)
class FeatureOutcome:
    record_index: int
    session_id: str | None
    account_id: str | None
    label: int | None
    features: RecordFeatures | None
    eligible: bool
    quality: str
    issue_codes: tuple[str, ...]


def read_csv(path, training=False):
    """Incremental logical records; no sorting, truncation repair or source mutation."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, None)
            if header is None:
                raise InputSystemError("Empty input dataset")
            validate_header(header, training)
            for index, cells in enumerate(reader, 1):
                # Wrong width has a known boundary but no trustworthy column alignment.
                yield RawRecord(index, dict(zip(header, cells)) if len(cells) == len(header) else None)
        except csv.Error as error:
            raise InputSystemError("CSV corruption lost trustworthy logical record boundaries") from error


class IdentityPolicy:
    """Per-dataset exact first occurrence reservation, including failed first records."""

    def __init__(self):
        self.seen = set()

    def reserve(self, session_id):
        if session_id is None:
            return "missing_identity"
        if not isinstance(session_id, str):
            raise TypeError("Session identity must be an original string")
        if not session_id.strip():
            return "missing_identity"
        if session_id in self.seen:
            return "duplicate_identity"
        self.seen.add(session_id)
        return None


def process_record(raw, identity, training=False):
    if raw.fields is None:
        return FeatureOutcome(raw.record_index, None, None, None, None, False, "failed", ("record_width",))
    record = raw.fields
    validate_header(list(record), training)
    session_id, account_id = record["session_id"], record["account_id"]
    identity_issue = identity.reserve(session_id)
    label = None
    issues = set()
    if identity_issue:
        issues.add(identity_issue)
    if training:
        if not account_id or not account_id.strip() or record["label"] not in ("0", "1"):
            raise TrainingMetadataError("Missing grouping identity or invalid original binary training target")
        label = int(record["label"])
    elif not account_id or not account_id.strip():
        issues.add("unexpected_missing:account_id")
    features = extract_record({name: record[name] for name in STREAM_COLUMNS})
    issues.update(features.issue_codes)
    eligible = identity_issue is None and features.has_substantive_information
    if not features.has_substantive_information:
        issues.add("no_substantive_information")
    quality = "failed" if not eligible else "recovered" if issues else "clean"
    return FeatureOutcome(raw.record_index, session_id, account_id, label, features,
                          eligible, quality, tuple(sorted(issues)))


def extract_dataset(path, training=False):
    identity = IdentityPolicy()
    outcomes = [process_record(raw, identity, training) for raw in read_csv(path, training)]
    # Structural failures stay in the ledger. Their feature row is explicitly missing.
    from fraud_pipeline.features import Extraction
    empty = Extraction()
    missing = RecordFeatures(tuple(empty.values.values()), {}, (), (), {})
    frame = canonical_frame([o.features if o.features is not None else missing for o in outcomes],
                            index=[o.record_index - 1 for o in outcomes])
    return frame, outcomes
