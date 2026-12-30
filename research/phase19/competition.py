"""Audit the cost of suppressing repetitive patterns in existing scanner output."""

import sys
from pathlib import Path

import cv2

from dataleak import evidence, footprint
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth

from .audit import GROUPS, OUT


def evaluate(base):
    cv2.setNumThreads(1)
    metrics = []
    flagged = []
    for tag, n in [*GROUPS, ("p16", 1000), ("p18/panel", 1000)]:
        root = base / tag
        rows = read(root / "test")
        target = truth(rows, n)
        hits = scan(
            root / "new", rows, "shear" if tag.startswith("p18") else "footprint"
        )
        files = paths(root / "test")
        pool = {
            k: p
            for k, p in hits.items()
            if p["kind"] == "tiny" and not p.get("review", {}).get("reason")
        }
        rejected = set()
        for (i, j), p in pool.items():
            a, b = evidence.photo(files[i]), evidence.photo(files[j])
            quad = p["alignment"]["quad"]
            local = footprint.measure(a, b, quad)
            if local[3] >= 0.20:
                continue
            repeat = min(footprint.repetitions(a, b, quad))
            if repeat >= 0.90:
                rejected.add((i, j))
                flagged.append(
                    {
                        "group": tag,
                        "g": i,
                        "q": j,
                        "truth": int((i, j) in target),
                        "detail": round(float(local[3]), 5),
                        "repeat": round(repeat, 5),
                    }
                )
        metrics.append(
            {
                "group": tag,
                "regular_tiny": len(pool),
                "correct": len(target & pool.keys()),
                "wrong": len(pool.keys() - target),
                "lost": len(target & rejected),
                "removed_wrong": len(rejected - target),
            }
        )
        print(metrics[-1], flush=True)
    write_csv(OUT / "competition.csv", metrics)
    write_csv(OUT / "flagged.csv", flagged)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
