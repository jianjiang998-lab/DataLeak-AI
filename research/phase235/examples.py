"""Label an existing offline report after scanning. Never send labels into retrieval."""

import json
import sys
from pathlib import Path

from dataleak.cli import render
from research.phase12.evaluate import load
from research.phase21.evaluate import positions
from research.phase65.evaluate import read, scan, truth


def export(work, caption, path):
    raw = (work / "new/report.html").read_text()
    data = json.loads(
        raw.split('<script type="application/json" id="data">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    rows = read(work / "test")
    pairs = scan(work / "new", rows, "native")
    assert data["pairs"] == list(pairs.values())
    target = truth(rows, 800)
    distances = positions(rows, target, load(work / "geometry.json"), pairs)
    data["benchmarkLabels"] = True
    data["regionLabels"] = caption
    for p in data["pairs"]:
        key = p["a"], p["b"]
        if key in target:
            d = distances[key]
            p["benchmark"] = "true_copy"
            p["positionError"] = d
            p["edit"] = (
                f"面积 {100 * float(rows[key[1]]['area']):.4f}% · 九点误差 {d:.4f}"
            )
        else:
            p["benchmark"] = "false_alarm"
    with path.open("x") as f:
        f.write(render(data))


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
