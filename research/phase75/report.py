"""An offline, threshold-adjustable review experiment. Contains no photos."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    folder = ROOT / "research/results/phase75"
    model = {}
    for key in ["scores", "pairs"]:
        with (folder / (key + ".csv")).open() as f:
            model[key] = [
                r for r in csv.DictReader(f) if r["scope"] in ("open", "blind")
            ]
    model["ci"] = json.loads((folder / "intervals.json").read_text())
    return (
        Path(__file__)
        .with_name("dashboard.html")
        .read_text(encoding="utf8")
        .replace(
            "__DATA__", json.dumps(model, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/priority.html").write_text(render(), encoding="utf8")
