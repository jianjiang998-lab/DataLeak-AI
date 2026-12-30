"""Generate the interactive comparison from the reconciled CLI tables."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research/results/phase11"


def render():
    data = {}
    for key in ("retrieval", "top8", "verified", "real"):
        with (RESULTS / (key + ".csv")).open() as f:
            data[key] = list(csv.DictReader(f))
    return (
        Path(__file__)
        .with_name("joint.html")
        .read_text()
        .replace(
            "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/joint.html").write_text(render())
