"""A8 design/freeze consistency checks; not production parser or model tests."""

import argparse
from collections import Counter
from pathlib import Path
import json

from analysis.common import sha256
from analysis.freeze import run as verify_frozen


def check_design(root):
    schema = json.loads((root/"configs/feature_schema.v1.json").read_text())
    features = schema["features"]
    assert len(features) == 69 and [f["order"] for f in features] == list(range(69))
    assert len({f["name"] for f in features}) == 69
    assert Counter(f["group"] for f in features) == {
        "structured_numeric": 15, "structured_categorical": 3, "sensor": 33,
        "timestamp": 4, "permissions": 11, "ua_version": 3}
    required = {"name", "order", "group", "source", "source_path", "provenance", "meaning",
                "rationale", "dtype", "nullable", "units", "constraints", "state_rule", "ablation_dependencies"}
    excluded = set(schema["excluded_predictive_sources"])
    for feature in features:
        assert required <= feature.keys()
        assert not set(feature["provenance"]) & excluded
        assert feature["name"] not in excluded
        assert feature["state_rule"] in {"N", "C", "S", "T", "P", "U"}
        assert feature["dtype"] in {"float64", "nullable_string"}
    headers = schema["input_schema"]
    assert len(headers["train_columns"]) == len(set(headers["train_columns"])) == 25
    assert len(headers["stream_columns"]) == len(set(headers["stream_columns"])) == 24
    assert set(headers["train_columns"])-set(headers["stream_columns"]) == {"label"}
    f06 = schema["ablations"]["F06"]
    assert f06["status"] == "PROPOSED_CONDITIONAL_NOT_AUTHORIZED"
    assert len(f06["remove_features"]) == 6
    assert set(f06["remove_features"]) <= {f["name"] for f in features}
    assert 69-len(f06["remove_features"]) == f06["expected_base_dimension"] == 63
    assert (root/"docs/feature_contract.md").is_file()
    return {"canonical_base_slots": 69, "explicit_order_unique_names_provenance": True,
            "F06_proposed_base_slots": 63, "production_extractor_checks": "NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--private-dir", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = Path(args.data_dir)
    fingerprints = {
        "ASSIGNMENT.md": "d099e3e636bffa365089311ec07a56662c4cd19fd54ed7d21e5151d60b19eaba",
        "sessions_train.csv": "2cb1b464d706010b75d61e134142b4140bd9797a2f221c13231a9257a070d853",
        "stream_sessions.csv": "3174f7b50fad612fbb3a52da7bb48f5746154d9fd6e123631cda5b2e6f221483"}
    # The assignment stays private/optional for a reviewer; supplied CSV identity is required.
    checked = []
    for name, expected in fingerprints.items():
        if name == "ASSIGNMENT.md" and not (data/name).exists():
            continue
        assert sha256(data/name) == expected, "Original source identity mismatch"
        checked.append(name)
    result = check_design(root)
    frozen = verify_frozen(data/"sessions_train.csv", args.private_dir,
                           root/"configs/evaluation.v1.json", root/"reports/phase1/evaluation_freeze.json",
                           root/"reports/phase1/splits.json", verify_only=True)
    print({"sources_unchanged": checked, **result, "T02_E08_partition_checks": frozen["verification"]})


if __name__ == "__main__":
    main()
