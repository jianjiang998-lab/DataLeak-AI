"""Rescue candidates outside the original shortlist by dense thumbnail matching."""

import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataleak import native, tiles
from dataleak.rescue import score, select
from research.phase6.dino import paths
from research.phase12.evaluate import load


def run(work, out, device):
    start = perf_counter()
    files = paths(work / "test")
    cv2.setNumThreads(1)
    raw = load(work / "new.json")
    covered = {p["b"] for p in load(work / "new/findings.json")["pairs"]}
    entry = set(map(tuple, raw["entry"]))
    ids = sorted(set(range(800, len(files))) - covered)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "dense.npz").exists():
        scores = score(tiles.load_images(files), 800, ids, device)
        np.savez(out / "dense.npz", scores=scores, ids=ids)
    with np.load(out / "dense.npz") as data:
        scores = data["scores"]
        assert data["ids"].tolist() == ids
    print(work.name, len(ids), "score", perf_counter() - start, flush=True)
    extra = select(scores, ids, entry, 10)
    found = native.locate(files, extra, device)
    rows = native.candidates(files, found, limit=10, starts=4)
    records = native.measure(files, rows)
    (out / "extra.json").write_text(
        json.dumps(
            {"extra": extra, "records": records},
            default=lambda a: a.tolist(),
            allow_nan=False,
        )
    )
    print(work.name, len(records), "total", perf_counter() - start, flush=True)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for name in sys.argv[3:]:
        run(base / name, base / "p23" / name, sys.argv[2])
