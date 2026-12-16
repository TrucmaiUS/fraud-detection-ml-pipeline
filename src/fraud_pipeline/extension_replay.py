"""Experimental opt-in sidecars around the unchanged streaming coordinator.

Not the submission CLI. Advisory work precedes the primary CSV flush so the unchanged
C6 worker/E2E timestamps still end at that flush. Optional errors disable that module;
core errors stay fatal. Advisory observations do not assert terminal delivery.
"""
import argparse
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import signal
import sys
import time
import joblib
from threadpoolctl import threadpool_limits
from fraud_pipeline.release_artifacts import load_release, DEFAULT_MODEL_DIR
from fraud_pipeline.schema import FEATURE_NAMES
from fraud_pipeline.candidate_fast import _typed_single_frame
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.extension_novelty import RecurringPatterns
from fraud_pipeline.stream_output import CsvSink
from fraud_pipeline.streaming import Config, run_pipeline
from fraud_pipeline.monitoring_profiles import load_profile, ValidatedProfile, ProfileLoadError, binding, validate_reference, validate_state


class Advisory:
    def __init__(self, loaded, profile=None, explanations=True, presentation_observer=None):
        self.loaded = loaded; self.profile = profile; self.explanations = explanations
        self.presentation_observer = presentation_observer
        self.patterns = RecurringPatterns(); self.salt = secrets.token_bytes(32)
        self.failures = {}; self.disabled = set(); self.count = 0; self.seconds = 0.; self.handle = None
        self.novelty_state = joblib.hash(profile["novelty"]) if profile is not None else None
        self.monitor_reference_state = joblib.hash(profile["monitor"].reference) if profile is not None else None

    def failure(self, name, error):
        self.failures[name] = self.failures.get(name, 0) + 1; self.disabled.add(name)
        # Exception types only: messages may contain private telemetry or paths.
        try:
            print(json.dumps({"event": "optional_extension_disabled", "module": name,
                              "error_type": type(error).__name__}), file=sys.stderr, flush=True)
        except Exception:
            # Optional diagnostics cannot replace a primary sink/root failure.
            self.failures["optional_diagnostic_write"] = self.failures.get("optional_diagnostic_write", 0) + 1

    def open(self, path):
        try: self.handle = Path(path).open("x", encoding="utf-8")
        except Exception as error: self.failure("sidecar", error)

    def observe(self, outcome, score):
        if "sidecar" in self.disabled: return
        started = time.perf_counter(); row = {"record_index": outcome.record_index, "terminal_delivery": "not_asserted"}
        values = dict(zip(FEATURE_NAMES, outcome.features.values)) if outcome.features is not None else None
        frame = None; novelty_score = None; recurring = False; diagnostic = None
        if score is not None:
            # Success of core score_outcome is the schema-validation witness. Independent
            # public detector/transform APIs still validate; no parallel parser exists.
            witness = self.loaded._last_validated if isinstance(self.loaded, DirectInference) else None
            same_record = witness is not None and witness[0] is outcome
            frame = witness[1] if same_record else _typed_single_frame(outcome.features)
            if self.profile is not None and "novelty" not in self.disabled:
                try:
                    result = (self.profile["novelty"]._evaluate_validated(frame) if same_record
                              else self.profile["novelty"].evaluate(frame))
                    novelty_score = float(result["score"][0]); high = bool(result["high_novelty"][0])
                    if self.presentation_observer is not None:
                        from fraud_pipeline.extension_novelty import SOURCE_GROUPS
                        diagnostic = {"score": novelty_score,
                            "upper_tail_rank": float(result["tail_probability"][0]),
                            "group_deviations": dict(zip(SOURCE_GROUPS, map(float, result["groups"][0]), strict=True))}
                    row["novelty"] = {"percentile": float(result["percentile"][0]), "high": high,
                        "low_risk_relative_to_training_median": score <= self.profile["risk_median"],
                        "driver": result["drivers"][0], "meaning": "unfamiliarity, not fraud"}
                    if high:
                        row["novelty"]["investigation"] = {
                            "sensor": "Check telemetry completeness and parser/release changes",
                            "ua_version": "Check expected client rollout before fraud investigation",
                            "structured_categorical": "Check new category or transport rollout",
                            "structured_numeric": "Inspect changed numeric measurements and data quality",
                            "timestamp": "Check timestamp validity and observed activity timing",
                            "permissions": "Check permission policy or client permission changes"
                        }[result["drivers"][0]]
                    if high:
                        key = hmac.new(self.salt, outcome.account_id.encode(), hashlib.sha256).digest() if outcome.account_id else None
                        pattern = self.patterns.observe(result["drivers"][0], key)
                        row["pattern"] = pattern; recurring = pattern["recurring"]
                except Exception as error: self.failure("novelty", error)
            if self.explanations and "explanation" not in self.disabled:
                try:
                    matrix = witness[2] if same_record else (self.loaded.transform(frame) if isinstance(self.loaded, DirectInference)
                                                           else self.loaded.inference.preprocessor.transform(frame))
                    result = explain(self.loaded.inference, matrix)
                    row["explanation"] = {"intercept": result["intercept"], "logit": float(result["logit"][0]),
                        "groups": {k: float(v[0]) for k, v in result["groups"].items()}, "meaning": result["semantics"]}
                except Exception as error: self.failure("explanation", error)
        if self.profile is not None and "monitor" not in self.disabled:
            try:
                report = self.profile["monitor"].observe(values, score, novelty_score, outcome.quality, recurring)
                if report is not None: row["monitor"] = report
            except Exception as error: self.failure("monitor", error)
        try:
            self.handle.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n"); self.handle.flush()
            self.count += 1
        except Exception as error: self.failure("sidecar", error)
        # Separate opt-in evidence from the unchanged extensions.jsonl contract.
        # It observes this exact outcome/score/result, never re-scores or pauses inference.
        if self.presentation_observer is not None and "presentation" not in self.disabled:
            try:
                self.presentation_observer({"event": "presentation_observation", **row,
                    "quality": outcome.quality, "risk_score": score, "novelty_diagnostic": diagnostic})
            except Exception as error: self.failure("presentation", error)
        self.seconds += time.perf_counter()-started

    def close(self):
        if self.handle is not None:
            try: self.handle.close()
            except Exception as error: self.failure("sidecar_close", error)


class AdvisorySink(CsvSink):
    def __init__(self, path, advisory):
        super().__init__(path); self.advisory = advisory
        advisory.open(Path(path).with_name("extensions.jsonl"))

    def emit(self, outcome, score):
        if "advisory" not in self.advisory.disabled:
            try: self.advisory.observe(outcome, score)
            except Exception as error: self.advisory.failure("advisory", error)
        # Preserve the approved worker/E2E end boundary: the actual terminal CSV
        # flush. An advisory observation does not assert terminal delivery.
        super().emit(outcome, score)

    def close(self):
        try: super().close()
        finally:
            try: self.advisory.close()
            except Exception as error: self.advisory.failure("optional_close", error)


def replay(config, direct=False, profile=None, sidecars=False, explanations=True, stop_requested=None,
           profile_dir=None, profile_manifest_sha256=None, reference_id=None, stderr=None,
           presentation_observer=None):
    context = {}
    def loader(path):
        loaded = load_release(path)  # Exactly once; all strict integrity checks retained.
        selected = (load_profile(profile_dir, loaded, reference_id, profile_manifest_sha256)
                    if profile_dir is not None else profile)
        if selected is not None and not isinstance(selected, ValidatedProfile):
            raise ProfileLoadError("Use a compatibility-validated monitoring profile")
        if selected is not None:
            if selected.manifest["binding"] != binding(loaded):
                raise ProfileLoadError("Monitoring profile does not match this model/configuration")
            validate_reference(selected.manifest["reference"], loaded)
            validate_state(selected.data, selected.manifest["reference"])
            if joblib.hash(selected.data) != selected.manifest["fitted_state_hash"]:
                raise ProfileLoadError("Monitoring profile state changed before replay")
        context["profile"] = selected
        if direct: loaded = DirectInference(loaded)
        context["loaded"] = loaded
        context["advisory"] = Advisory(loaded, selected, explanations, presentation_observer)
        return loaded
    result = run_pipeline(config, loader=loader,
        sink_factory=(lambda path: AdvisorySink(path, context["advisory"])) if sidecars else None,
        stop_requested=stop_requested, stderr=stderr)
    if result.run_dir is not None and "advisory" in context:
        advisory = context["advisory"]
        profile = context["profile"]
        try:
            novelty_unchanged = profile is None or joblib.hash(profile["novelty"]) == advisory.novelty_state
            reference_unchanged = profile is None or joblib.hash(profile["monitor"].reference) == advisory.monitor_reference_state
            if not novelty_unchanged or not reference_unchanged:
                advisory.failure("reference_state", RuntimeError("Optional fitted reference changed"))
        except Exception as error:
            novelty_unchanged = reference_unchanged = False
            advisory.failure("reference_state_check", error)
        try:
            (result.run_dir/"extensions_summary.json").write_text(json.dumps({
                "experimental": True, "direct": direct, "enabled": sidecars,
                "reference_id": None if profile is None else profile.manifest["reference_id"],
                "reference_kind": None if profile is None else profile.manifest["reference"]["kind"],
                "rows": advisory.count, "seconds": advisory.seconds, "failures": advisory.failures,
                "disabled": sorted(advisory.disabled), "primary_exit_code": result.exit_code,
                "novelty_fitted_state_unchanged": novelty_unchanged,
                "monitor_reference_unchanged": reference_unchanged,
                "core_operational_summary": {k: result.summary.get(k) for k in ("counters", "timing", "queue", "root_error")},
                "timing": "Optional work precedes primary CSV flush; unchanged C6 worker/E2E boundaries include it; inference remains core only",
                "state": "Bounded monitor512 and recurring256; core identity remains O(unique session IDs)"
            }, indent=2)+"\n", encoding="utf-8")
        except Exception as error: advisory.failure("extension_summary", error)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True); p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--run-dir", required=True); p.add_argument("--direct", action="store_true")
    p.add_argument("--sidecars", action="store_true"); p.add_argument("--profile-dir")
    p.add_argument("--no-explanations", action="store_true")
    p.add_argument("--profile-manifest-sha256"); p.add_argument("--profile-reference-id")
    p.add_argument("--queue-capacity", type=int, default=64)
    p.add_argument("--replay-rate",type=float);p.add_argument("--expected-record-count",type=int)
    args = p.parse_args()
    supplied = (args.profile_dir, args.profile_manifest_sha256, args.profile_reference_id)
    if any(supplied) and (not all(supplied) or not args.sidecars):
        p.error("Monitoring requires --sidecars and all three profile compatibility arguments")
    observed_signal = [False]
    def interrupted(signum, frame): observed_signal[0] = True
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with threadpool_limits(limits=1):
            result = replay(Config(input_path=Path(args.input), model_dir=Path(args.model_dir),
                run_dir=Path(args.run_dir), queue_capacity=args.queue_capacity, metric_sample_capacity=8192,
                replay_rate=args.replay_rate, expected_record_count=args.expected_record_count),
                direct=args.direct, sidecars=args.sidecars, explanations=not args.no_explanations,
                profile_dir=args.profile_dir, profile_manifest_sha256=args.profile_manifest_sha256,
                reference_id=args.profile_reference_id,
                stop_requested=lambda: observed_signal[0])
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)
    raise SystemExit(result.exit_code)
