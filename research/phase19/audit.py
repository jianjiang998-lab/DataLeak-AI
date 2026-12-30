"""Compare unedited sources after scoring. Never alter the ID-based ground truth."""

import sys
from pathlib import Path

import cv2

from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase145.audit import support

OUT = Path(__file__).resolve().parents[1] / "results/phase19"
GROUPS = [("p145", 1600), ("p15", 2000), ("p155", 1200), ("p165", 1200)]


def run(base, full=False):
    cv2.setNumThreads(1)
    original = {
        r["source"]: base / "p6/images" / r["path"] for r in read(base / "p6")[:10000]
    }
    audits = []
    groups = GROUPS + ([("p18/panel", 1000)] if full else [])
    for name, n in groups:
        folder = base / name
        rows = read(folder / "test")
        labels = truth(rows, n)
        found = scan(
            folder / "new", rows, "shear" if name.startswith("p18") else "footprint"
        )
        for i, j in sorted(found.keys() - labels):
            m, k, c = support(original[rows[i]["source"]], original[rows[j]["source"]])
            audits.append(
                {
                    "group": name,
                    "g": i,
                    "q": j,
                    "band": rows[j]["band"],
                    "reason": found[i, j].get("review", {}).get("reason") or "regular",
                    "distinctive": m,
                    "inliers": k,
                    "coverage": c,
                }
            )
            print(name, i, j, m, k, c, flush=True)
    if full:
        write_csv(OUT / "audit.csv", audits)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--full" in sys.argv)
