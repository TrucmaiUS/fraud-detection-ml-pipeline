"""Optional, on-demand exact LR explanations; never imported by default scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
from fraud_pipeline.release_artifacts import load_release, DEFAULT_MODEL_DIR
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.validation import read_csv, IdentityPolicy, process_record


def explain_outcome(loaded, outcome):
    score = loaded.score_outcome(outcome)  # Genuine default fitted inference, no DirectInference.
    frame = canonical_frame([outcome.features])
    result = explain(loaded.inference, loaded.inference.preprocessor.transform(frame))
    np.testing.assert_allclose(result["score"][0], score, rtol=1e-12, atol=1e-12)
    return {"record_index": outcome.record_index, "release_id": loaded.manifest["release_id"],
            "risk_score": score, "status": outcome.quality, "intercept": result["intercept"],
            "logit": float(result["logit"][0]),
            "contributions": [{"feature": name, "logit_contribution": float(value)}
                              for name, value in zip(result["names"], result["contributions"][0], strict=True)],
            "groups": {name: float(value[0]) for name, value in result["groups"].items()},
            "meaning": result["semantics"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path)
    parser.add_argument("--record-index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.record_index < 1: parser.error("record-index must be positive")
    output, model = args.output.resolve(), args.model_dir.resolve()
    if output == args.input.resolve() or model == output or model in output.parents:
        parser.error("Explanation output overlaps protected input/model paths")
    loaded = load_release(args.model_dir); identity = IdentityPolicy()
    for raw in read_csv(args.input):
        outcome = process_record(raw, identity)
        if raw.record_index == args.record_index:
            document = explain_outcome(loaded, outcome)
            with output.open("x", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, allow_nan=False); handle.write("\n")
            return 0
    parser.error("record-index is outside the input")


if __name__ == "__main__": raise SystemExit(main())
