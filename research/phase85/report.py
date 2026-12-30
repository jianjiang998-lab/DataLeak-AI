"""Render a standalone crop report that uses the published CSV files."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/phase85"


def render():
    data = {}
    for name in ("retrieval", "verified", "real"):
        with (OUT / (name + ".csv")).open() as f:
            data[name] = [r for r in csv.DictReader(f) if r["dataset"] != "dev"]
    source = Path(__file__).with_name("micro.html").read_text(encoding="utf8")
    return source.replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    (ROOT / "docs/micro.html").write_text(render(), encoding="utf8")
