"""Supplement only unmatched queries in the saved phase 29 candidate list."""

import sys
from pathlib import Path

import cv2

from research.phase6.prepare import read
from research.phase12.evaluate import load
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth

from .replay import verify


def run(work, out):
    rows = read(work / "test")
    hits = scan(work / "field", rows, "extended")
    gold = truth(rows, 1000)
    covered = {j for i, j in hits}
    proposed = {
        (i, j) for i, j in load(work / "field.json")["entry"] if j not in covered
    }
    files = [work / "test/images" / r["path"] for r in rows]
    cv2.setNumThreads(1)
    matrix = verify(files, proposed, 1000)
    extra = {(int(i), int(j)) for i, j, old, new in matrix if new and not old}
    found = set(hits)
    results = []
    for mode, pairs in [("extended", found), ("supplement", found | extra)]:
        results.append(
            {
                "mode": mode,
                "present": len(gold),
                "absent": 480 - len(gold),
                "checked": 0 if mode == "extended" else len(matrix),
                "correct": len(gold & pairs),
                "wrong": len(pairs - gold),
                "recapture": sum(
                    rows[j]["band"] == "recapture" for i, j in gold & pairs
                ),
            }
        )
    print(results)
    write_csv(out / "field.csv", results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
