"""Build a self-contained dashboard from the released aggregate evidence."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    folder = ROOT / "research/results/phase65"
    data = {}
    for key in ["budgets", "scores", "probe", "full", "boxes"]:
        with (folder / (key + ".csv")).open() as f:
            data[key] = list(csv.DictReader(f))
    data["intervals"] = json.loads((folder / "intervals.json").read_text())
    return (
        Path(__file__)
        .with_name("dashboard.html")
        .read_text(encoding="utf-8")
        .replace(
            "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/efficiency.html").write_text(render(), encoding="utf-8")
