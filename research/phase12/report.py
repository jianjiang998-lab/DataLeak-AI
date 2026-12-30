"""Offline companion for comparing aligned candidate verification methods."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    result = {}
    for key, file in [("crop", "phase12/ablation"), ("earlier", "phase115/verified")]:
        with (ROOT / "research/results" / (file + ".csv")).open() as f:
            result[key] = list(csv.DictReader(f))
    payload = json.dumps(result, separators=(",", ":")).replace("<", "\\u003c")
    return (
        Path(__file__)
        .with_name("verification.html")
        .read_text()
        .replace("__DATA__", payload)
    )


if __name__ == "__main__":
    (ROOT / "docs/verification.html").write_text(render())
