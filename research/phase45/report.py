"""Build a self-contained results page from the archived CSV files."""

import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent / "results/phase45"


def generate():
    data = {}
    for name in ("scores", "edits", "loss", "intervals"):
        with (root / (name + ".csv")).open(encoding="utf8") as f:
            data[name] = list(csv.DictReader(f))
    template = (here / "dashboard.html").read_text(encoding="utf8")
    return template.replace("__JSON__", json.dumps(data).replace("<", "\\u003c"))


if __name__ == "__main__":
    (here.parents[1] / "docs/adaptive.html").write_text(generate(), encoding="utf8")
