"""Reaudit field queries and two screenshot groups using the frozen v0.12.0 scanner."""

import sys
from pathlib import Path

from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

OUT = Path(__file__).resolve().parents[1] / "results/phase135"


def audit(work):
    base = work.parent
    groups = [
        ("field", "p11/field", "p11/field95", "robust"),
        ("screens", "p11/screens", "p11/screens95", "robust"),
        ("confirm", "p115/screens", "p115/screens11", "joint"),
    ]
    metrics = []
    details = []
    for dataset, folder, original, mode in groups:
        rows = read(base / folder)
        labels = truth(rows, 1000)
        a = scan(base / original, rows, mode)
        b = scan(work / dataset, rows, "consensus")
        m, d = table(
            dataset, rows, 1000, {mode: set(a), "consensus": set(b)}, ["all", "band"]
        )
        for r in d:
            r["before"] = r.pop(mode)
            r["baseline"] = mode
        metrics.extend(m)
        details.extend(d)
        print(dataset, len(labels), len(set(b) & labels), len(set(b) - labels))
    write_csv(OUT / "verified.csv", metrics)
    write_csv(OUT / "pairs.csv", details)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
