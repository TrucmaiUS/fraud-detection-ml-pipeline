"""Training-reference novelty, independent of fraud labels and the risk classifier."""
from collections import Counter, deque
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from fraud_pipeline.schema import NUMERIC, CATEGORICAL, GROUPS, validate_frame

NUMERICS = tuple(n for n in NUMERIC if n not in ("ua_minor", "ua_patch"))
SOURCE_GROUPS = tuple(dict.fromkeys(GROUPS.values()))


class ReferenceNovelty:
    """Group-balanced robust deviations, optionally followed by a fixed Isolation Forest.

    Fit and calibration must be account-disjoint. No fit during inference. Calibration
    ranks describe this reference; dependent sessions prevent a coverage guarantee.
    """
    def __init__(self, method="robust_group_distance"):
        if method not in ("robust_group_distance", "isolation_forest"):
            raise ValueError("Unsupported bounded novelty method")
        self.method = method

    def fit(self, proper, calibration):
        validate_frame(proper); validate_frame(calibration)
        if len(proper) < 2 or len(calibration) < 2:
            raise ValueError("Insufficient independent reference partitions")
        self.numeric_reference = {}
        for name in NUMERICS:
            values = proper[name].dropna().to_numpy()
            median = float(np.median(values)) if len(values) else 0.0
            spread = float(np.subtract(*np.percentile(values, [75, 25]))) if len(values) else 0.0
            if spread == 0: spread = float(np.std(values)) if len(values) else 1.0
            self.numeric_reference[name] = (median, spread or 1.0,
                (int(proper[name].isna().sum()) + 1) / (len(proper) + 2))
        self.category_reference = {}
        for name in CATEGORICAL:
            counts = Counter(proper[name].fillna("__MISSING__").tolist())
            self.category_reference[name] = (dict(counts), len(proper) + len(counts) + 1)
        groups = self._groups(proper)
        self.forest = None
        if self.method == "isolation_forest":
            self.forest = IsolationForest(n_estimators=100, max_samples=min(256, len(proper)),
                contamination="auto", random_state=42, n_jobs=1).fit(groups)
        self.calibration = np.sort(self._score(self._groups(calibration)))
        return self

    def _groups(self, frame):
        parts = {g: [] for g in SOURCE_GROUPS}
        for name, (median, spread, missing_rate) in self.numeric_reference.items():
            values = frame[name].to_numpy(dtype=float)
            # This is a detector score transform, never clipping predictor values.
            distance = np.log1p(np.abs((values - median) / spread))
            distance = np.where(np.isnan(values), -np.log(missing_rate), distance)
            parts[GROUPS[name]].append(distance)
        for name, (counts, denominator) in self.category_reference.items():
            surprise = [-np.log((counts.get(str(v), 0) + 1) / denominator)
                        for v in frame[name].fillna("__MISSING__")]
            parts[GROUPS[name]].append(np.asarray(surprise))
        return np.column_stack([np.mean(parts[g], axis=0) for g in SOURCE_GROUPS])

    def _score(self, groups):
        return groups.mean(axis=1) if self.forest is None else -self.forest.score_samples(groups)

    def evaluate(self, frame):
        validate_frame(frame)
        return self._evaluate_validated(frame)

    def _evaluate_validated(self, frame):
        """INTERNAL: only the same immutable outcome's successful core validation witness.

        Public evaluation always validates. This is neither an alternative validator nor
        a predictor path; the experimental sidecar is downstream of a genuine core score.
        """
        groups = self._groups(frame)
        scores = self._score(groups)
        n = len(self.calibration)
        tail = (1 + n - np.searchsorted(self.calibration, scores, side="left")) / (n + 1)
        return {"score": scores, "tail_probability": tail, "percentile": 1 - tail,
                "high_novelty": tail <= .01, "groups": groups,
                "drivers": [SOURCE_GROUPS[int(i)] for i in groups.argmax(axis=1)]}


class RecurringPatterns:
    """Bounded signature recurrence, with distinct lookup keys as support only."""
    def __init__(self, capacity=256, min_sessions=3, min_accounts=2):
        if capacity < min_sessions or min_accounts < 1: raise ValueError("Invalid recurrence bounds")
        self.events = deque(maxlen=capacity)
        self.min_sessions = min_sessions; self.min_accounts = min_accounts

    def observe(self, driver, account_key):
        self.events.append((driver, account_key))
        members = [a for d, a in self.events if d == driver]
        accounts = len(set(a for a in members if a is not None))
        return {"signature": driver, "sessions": len(members), "accounts": accounts,
                "recurring": len(members) >= self.min_sessions and accounts >= self.min_accounts}
