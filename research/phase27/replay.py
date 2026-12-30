"""Re-evaluate the changed windows, retaining the original competitors."""

import sys
from pathlib import Path

import cv2
import numpy as np

from dataleak import guard, native, peak
from dataleak.rescue import select
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import positions
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, truth


def replay(b, folder, name, device):
    w = b / folder
    files = paths(w / "test")
    rows = read(w / "test")
    labels = truth(rows, 800)
    geo = load(w / "geometry.json")
    raw = load(w / "new.json")
    entry = set(map(tuple, raw["entry"]))
    prior = set(map(tuple, raw["extra"]))
    ids = sorted({j for i, j in prior})
    values = []
    for size in (192, 156, 238):
        with np.load(b / "p26" / folder / f"{size}.npz") as data:
            assert data["ids"].tolist() == ids
            values.append(data["scores"])
    kept = set(select(values[0], ids, entry, 3))
    changed = kept | set(select(np.maximum.reduce(values), ids, entry | kept, 2))
    novel = changed - prior
    cv2.setNumThreads(1)
    found = native.locate(files, novel, device)
    extra = native.measure(files, native.candidates(files, found, limit=5, starts=4))

    def result(opts):
        records = [
            r
            for r in raw["records"] + extra
            if r[0]["q"] in ids
            and ((r[0]["g"], r[0]["q"]) in entry or (r[0]["g"], r[0]["q"]) in opts)
        ]
        hits = {
            (p["a"], p["b"]): p
            for p in native.decide(records)
            if (p["a"], p["b"]) in opts
            and not guard.ambiguous(files, p)
            and not peak.ambiguous(files, p)
        }
        distances = positions(rows, labels, geo, hits)
        return (
            {k for k, v in distances.items() if v <= 0.10},
            len(hits.keys() - labels),
            sum(v > 0.10 for v in distances.values()),
        )

    a, af, am = result(prior)
    c, cf, cm = result(changed)
    return {
        "dataset": name,
        "new_pairs": len(novel),
        "old_correct": len(a),
        "new_correct": len(c),
        "won": len(c - a),
        "lost": len(a - c),
        "old_fp": af,
        "new_fp": cf,
        "old_misplaced": am,
        "new_misplaced": cm,
    }


if __name__ == "__main__":
    out = []
    for folder, name in [("p235", "coco"), ("p245", "stress"), ("p255", "scenes")]:
        out.append(replay(Path(sys.argv[1]), folder, name, sys.argv[2]))
        print(out[-1], flush=True)
    write_csv(Path(sys.argv[3]), out)
