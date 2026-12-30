"""Publish paired measurements as a browser-local report without dataset images."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/results"


def render():
    def rows(path, dataset=None):
        with (DATA / path).open() as f:
            return [
                r
                for r in csv.DictReader(f)
                if (not dataset or r["dataset"] == dataset)
                and r["method"] in ("priority", "micro", "robust")
            ]

    data = {
        "challenge": rows("phase9/verified.csv", "test"),
        "old": [
            r for r in rows("phase85/verified.csv", "test") if r["method"] == "priority"
        ]
        + rows("phase9/regression.csv"),
        "real": [r for r in rows("phase9/real.csv") if r["scope"] == "all"],
    }
    source = Path(__file__).with_name("robust.html").read_text(encoding="utf8")
    return source.replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    (ROOT / "docs/robust.html").write_text(render(), encoding="utf8")
