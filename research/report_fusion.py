"""Build a self-contained, aggregate-only experiment explorer from frozen CSVs."""

import argparse
import csv
import json
from pathlib import Path


def render(results):
    data = {}
    for name in ["scores", "edits", "paired_intervals"]:
        with (results / f"{name}.csv").open(encoding="utf8") as f:
            data[name] = list(csv.DictReader(f))
    template = Path(__file__).with_name("fusion_report.html").read_text(encoding="utf8")
    return template.replace(
        "__REPORT_DATA__", json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("output", type=Path)
    opts = ap.parse_args()
    opts.output.write_text(render(opts.results), encoding="utf8")
