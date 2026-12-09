"""Arrival-ordered bounded behavioral feasibility prototype, never a production predictor."""
from collections import OrderedDict, deque
from datetime import datetime
import numpy as np
from fraud_pipeline.features import Extraction, text


class BehaviorHistory:
    def __init__(self, max_accounts=256, events=32, retries=16, window_seconds=300):
        if min(max_accounts, events, retries, window_seconds) < 1: raise ValueError("Invalid history bounds")
        self.max_accounts = max_accounts; self.events = events; self.retries = retries
        self.window_seconds = window_seconds; self.state = OrderedDict(); self.evictions = 0

    def observe(self, account_key, event_ts, values):
        # Account keys select state; they are never returned as feature values.
        validation = Extraction(); validation.timestamp(event_ts)
        if validation.states["event_ts"] != "OBSERVED_VALID": stamp = None
        else:
            # Parsing a value already accepted by the shared timestamp validator;
            # no second timestamp grammar or invented naive-time interpretation.
            normalized = text(event_ts)
            stamp = datetime.fromisoformat(normalized[:-1]+"+00:00" if normalized[-1] in "Zz" else normalized).timestamp()
        prior = self.state.pop(account_key, None) if account_key else None
        cold = prior is None
        if prior is None:
            prior = {"times": deque(maxlen=self.events), "retries": deque(maxlen=self.retries),
                     "last": None, "sensor": None, "ua": None, "permissions": None, "discarded_time": None}
        late = stamp is not None and prior["last"] is not None and stamp < prior["last"]
        usable = stamp is not None and not late
        times = prior["times"]
        truncated = bool(usable and prior["discarded_time"] is not None and prior["discarded_time"] >= stamp-self.window_seconds)
        sensor = tuple(values.get("sensor_present_"+n) for n in ("accel", "gyro", "grav", "rot", "mag", "prox", "baro", "light"))
        if not all(v is not None and np.isfinite(v) for v in sensor): sensor = None
        permissions = tuple(values.get(n) for n in sorted(values) if n.startswith("permission_") and n != "permission_count")
        if not permissions or not all(v is not None and np.isfinite(v) for v in permissions): permissions = None
        ua = values.get("ua_major")
        if ua is None or not np.isfinite(ua): ua = None
        result = {"cold_start": cold, "missing_timestamp": stamp is None, "out_of_order": late,
            "time_since_previous_s": stamp-prior["last"] if usable and prior["last"] is not None else None,
            "observed_sessions_5min": sum(t >= stamp-self.window_seconds for t in times) if usable else None,
            "count_is_lower_bound": truncated,
            "prior_retry_mean": float(np.mean(prior["retries"])) if prior["retries"] else None,
            "prior_retry_support": len(prior["retries"]),
            "sensor_profile_changed": sensor != prior["sensor"] if sensor is not None and prior["sensor"] is not None else None,
            "known_permission_mask_changed": permissions != prior["permissions"] if permissions is not None and prior["permissions"] is not None else None,
            "ua_major_changed": ua != prior["ua"] if ua is not None and prior["ua"] is not None else None}
        if usable:
            if len(times) == times.maxlen: prior["discarded_time"] = times[0]
            times.append(stamp); prior["last"] = stamp
        retry = values.get("retry_count")
        if retry is not None and np.isfinite(retry): prior["retries"].append(float(retry))
        for name, value in (("sensor", sensor), ("ua", ua), ("permissions", permissions)):
            if value is not None: prior[name] = value
        if account_key:
            self.state[account_key] = prior
            if len(self.state) > self.max_accounts: self.state.popitem(last=False); self.evictions += 1
        return result
