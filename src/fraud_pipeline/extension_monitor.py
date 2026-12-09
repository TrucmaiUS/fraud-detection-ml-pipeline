"""Bounded-window advisory distribution monitoring; no concept-drift claim."""
from collections import Counter, deque
import numpy as np
from scipy.spatial.distance import jensenshannon
from fraud_pipeline.schema import CATEGORICAL, validate_frame
from fraud_pipeline.extension_novelty import NUMERICS


def distances(reference, current):
    """Smoothed PSI/JSD and binned CDF distance, not a KS p-value."""
    p = np.asarray(reference, dtype=float) + .5
    q = np.asarray(current, dtype=float) + .5
    p /= p.sum(); q /= q.sum()
    return {"js": float(jensenshannon(p, q)**2),
            "psi": float(np.sum((q-p)*np.log(q/p))),
            "binned_ks": float(np.max(np.abs(np.cumsum(p)-np.cumsum(q))))}


class WindowMonitor:
    def __init__(self, window=512, minimum=128, stride=128, consecutive=2, cooldown=4):
        if not 2 <= minimum <= window or stride < 1 or consecutive < 1 or cooldown < 1:
            raise ValueError("Invalid bounded monitor configuration")
        self.window = deque(maxlen=window); self.minimum = minimum; self.stride = stride
        self.consecutive = consecutive; self.cooldown = cooldown
        self.count = self.check = self.suppressed = 0
        self.streak = Counter(); self.last_alert = {}; self.reference = {}
        self.quality_reference = {"recovered": 0.0, "failed": 0.0}

    def fit(self, frame, risks, novelties):
        validate_frame(frame)
        if len(frame) < self.minimum: raise ValueError("Insufficient training reference")
        for name in NUMERICS + ("risk", "novelty"):
            values = (frame[name].to_numpy(dtype=float) if name in frame else
                      np.asarray(risks if name == "risk" else novelties, dtype=float))
            if len(values) != len(frame): raise ValueError("Reference alignment mismatch")
            observed = values[np.isfinite(values)]
            interior = np.unique(np.quantile(observed, np.linspace(0, 1, 11)[1:-1])) if len(observed) else np.array([])
            edges = np.r_[-np.inf, interior, np.inf]
            counts = np.histogram(observed, edges)[0]
            self.reference[name] = {"edges": edges, "counts": counts,
                "missing_rate": float(np.isnan(values).mean())}
        for name in CATEGORICAL:
            counts = Counter(frame[name].fillna("__MISSING__").tolist())
            self.reference[name] = {"vocabulary": tuple(sorted(counts)), "counts": counts,
                "missing_rate": float(frame[name].isna().mean())}
        return self

    def observe(self, values, risk=None, novelty=None, quality="clean", recurring=False):
        # A terminal record enters the quality denominator even if ineligible.
        row = dict(values) if values is not None else {}
        row.update(risk=risk, novelty=novelty, quality=quality, recurring=bool(recurring))
        self.window.append(row); self.count += 1
        if len(self.window) < self.minimum or self.count % self.stride: return None
        self.check += 1; candidates = {}; metrics = {}
        eligible = [r for r in self.window if r.get("risk") is not None]
        if len(eligible) >= self.minimum:
            for name, reference in self.reference.items():
                raw = [r.get(name) for r in eligible]
                if "edges" in reference:
                    values = np.array([np.nan if v is None else v for v in raw], dtype=float)
                    observed = values[np.isfinite(values)]
                    d = distances(reference["counts"], np.histogram(observed, reference["edges"])[0])
                    missing = float(np.isnan(values).mean())
                    unknown = 0.0
                else:
                    raw = ["__MISSING__" if v is None or str(v) == "<NA>" else str(v) for v in raw]
                    counts = Counter(raw)
                    # Fixed missing bucket exists even when reference has no missing.
                    # This is a contract constant, never an inference-learned category.
                    vocabulary = tuple(dict.fromkeys((*reference["vocabulary"], "__MISSING__")))
                    unknown = sum(v for k, v in counts.items() if k not in vocabulary) / len(raw)
                    p = [reference["counts"].get(k, 0) for k in vocabulary] + [0]
                    q = [counts.get(k, 0) for k in vocabulary] + [unknown * len(raw)]
                    d = distances(p, q); missing = counts["__MISSING__"] / len(raw)
                delta = abs(missing - reference["missing_rate"])
                d.update(missing_delta=delta, unknown_rate=unknown); metrics[name] = d
                if (d["js"] >= .03 and (d["psi"] >= .2 or d["binned_ks"] >= .2)) or delta >= .1 or unknown >= .05:
                    candidates[name] = d
        alerts = []
        quality_counts = Counter(r["quality"] for r in self.window)
        quality_delta = {name: quality_counts[name]/len(self.window)-rate
                         for name,rate in self.quality_reference.items()}
        if any(delta >= .10 for delta in quality_delta.values()):
            candidates["data_quality"] = quality_delta
        for name in (*self.reference, "data_quality"):
            self.streak[name] = self.streak[name] + 1 if name in candidates else 0
            if self.streak[name] >= self.consecutive:
                if self.check - self.last_alert.get(name, -self.cooldown) >= self.cooldown:
                    alerts.append(name); self.last_alert[name] = self.check
                else: self.suppressed += 1
        return {"check": self.check, "window_size": len(self.window), "eligible_support": len(eligible),
                "alerts": alerts, "metrics": metrics, "suppressed": self.suppressed,
                "quality": dict(quality_counts), "quality_delta": quality_delta,
                "recurring_fraction": float(np.mean([r["recurring"] for r in self.window])),
                "meaning": "Reference distribution change; neither concept drift nor fraud evidence"}
