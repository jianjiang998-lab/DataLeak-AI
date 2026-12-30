"""Build candidate-only training records from the frozen v0.7 detections."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataleak import priority, retrieval, tiny
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase7.experiment import N, banks
from research.phase65.evaluate import truth


def candidates(folder, root):
    pool, windows = banks(folder, root)
    if folder == root:
        hits = json.loads((folder / "raw.json").read_text())
    else:
        hits = json.loads((root / "hits.json").read_text()) + json.loads(
            (folder / "extra.json").read_text()
        )
    bank = pool | windows.keys()
    pairs = retrieval.select([], [h for h in hits if (h["g"], h["q"]) in bank])
    raw = json.loads((folder / "align.json").read_text())
    covered = {p["b"] for p in pairs}
    return pairs + list(tiny.choose(raw, covered))


def records(old, folder, root):
    import cv2

    gallery = read(old)[:N]
    queries = read(root)
    labels = truth(gallery + queries, N)
    files = paths(old)[:N] + paths(root)

    def pair(p):
        i, j = p["a"], p["b"]
        row = p.get("registration") or p["alignment"]
        stats = (
            priority.evidence(files[i], files[j], row)
            if retrieval.area(row) <= 0.30
            else None
        )
        return {
            "g": i,
            "q": j,
            "label": int((i, j) in labels),
            "kind": p["kind"],
            "stats": stats,
        }

    prev = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(3) as pool:
            return list(pool.map(pair, candidates(folder, root)))
    finally:
        cv2.setNumThreads(prev)


def run(work, old, prev, latest, cohort):
    source = {
        "dev": (latest, prev / "probe"),
        "cal": (latest / "check", latest / "check"),
        "open": (work / "check", work / "check"),
        "blind": (work / "blind", work / "blind"),
    }
    for key in cohort:
        rows = records(old, *source[key])
        (work / ("stats_" + key + ".json")).write_text(json.dumps(rows))
        print(key, len(rows), sum(r["label"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("work", "old", "prev", "latest"):
        p.add_argument(name, type=Path)
    p.add_argument("cohort", nargs="+", choices=("dev", "cal", "open", "blind"))
    a = p.parse_args()
    run(a.work, a.old, a.prev, a.latest, a.cohort)
