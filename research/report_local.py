"""Render the comparison dashboard from a phase 3.5 evaluation directory."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render(root=HERE / "results/phase35"):
    def read(key):
        with (root / f"{key}.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    data = {k: read(k) for k in ["scores", "edits", "paired_deltas"]}
    seen = [r for r in read("alignment") if r["split"] == "fresh" and r["same"] == "1"]
    data["location"] = [sum(float(r["iou"]) >= 0.9 for r in seen), len(seen)]
    misses = [r for r in read("misses") if r["split"] == "fresh"]
    data["failures"] = Counter(r["stage"] for r in misses)
    data["aligned"] = sum(
        r["stage"] == "intensity" and float(r["iou"]) >= 0.9 for r in misses
    )
    template = (HERE / "local_report.html").read_text(encoding="utf8")
    return template.replace("__STATS__", json.dumps(data).replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "inputs", type=Path, nargs="?", default=HERE / "results/phase35"
    )
    parser.add_argument(
        "output", type=Path, nargs="?", default=HERE.parent / "docs/local.html"
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args.inputs), encoding="utf8")
