"""Publish aggregate evidence only. No source images in this dashboard."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    data = ROOT / "research/results/phase7"
    groups = {}
    for name in ["scores", "panels"]:
        with (data / (name + ".csv")).open() as f:
            groups[name] = list(csv.DictReader(f))
    groups["ci"] = json.loads((data / "intervals.json").read_text())
    return (
        Path(__file__)
        .with_name("dashboard.html")
        .read_text(encoding="utf8")
        .replace(
            "__DATA__",
            json.dumps(groups, separators=(",", ":")).replace("<", "\\u003c"),
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/tiny.html").write_text(render(), encoding="utf8")
