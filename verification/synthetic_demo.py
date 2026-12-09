"""Public synthetic-only demonstration of the actual incremental CLI; no fitting."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from fraud_pipeline.stream_output import OUTPUT_COLUMNS
from verification.baseline_artifact import synthetic_cases
from verification.streaming_smoke import write_csv


def demo(model_dir):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary); source = root / "synthetic.csv"
        write_csv(source, synthetic_cases())
        child = subprocess.run([sys.executable, "-m", "fraud_pipeline.streaming", "--input", str(source),
            "--model-dir", model_dir, "--run-dir", str(root/"run"), "--queue-capacity", "2",
            "--expected-record-count", "9"], capture_output=True, text=True, timeout=30)
        if child.returncode != 3: raise AssertionError("Demo must complete with explicit failed records")
        with (root/"run/scores.csv").open() as handle: rows = list(csv.DictReader(handle))
        assert tuple(rows[0]) == OUTPUT_COLUMNS
        assert Counter(r["status"] for r in rows) == {"clean": 1, "recovered": 4, "failed": 4}
        assert [int(r['record_index']) for r in rows] == list(range(1,10))
        assert all(math.isfinite(float(r['risk_score'])) and 0<=float(r['risk_score'])<=1 for r in rows if r['status']!='failed')
        assert all(r["risk_score"] == "" for r in rows if r["status"] == "failed")
        summary = json.loads((root/"run/summary.json").read_text())
        assert summary["completion"]["eof"] and all(summary["invariants"].values())
        assert summary["artifact"]["load_calls"] == 1 and summary["artifact"]["fitted_state_unchanged"]
        print(json.dumps({"demo": "PASS", "source": "nine synthetic sessions only", "exit_code": 3,
            "statuses": dict(Counter(r["status"] for r in rows)), "scores": rows,
            "meaning": "Failed records intentionally have no score; core risk output contract unchanged"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    demo(parser.parse_args().model_dir)
