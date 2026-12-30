"""Build the offline research index from the published measurements."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    results = {}
    for name in ("benchmark", "large"):
        with (ROOT / "research/results/phase8" / (name + ".csv")).open() as f:
            results[name] = list(csv.DictReader(f))
    return (
        Path(__file__)
        .with_name("index.html")
        .read_text(encoding="utf8")
        .replace(
            "__DATA__",
            json.dumps(results, separators=(",", ":")).replace("<", "\\u003c"),
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/index.html").write_text(render(), encoding="utf8")
