"""Run label-blind channel comparisons and record top neighbors."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dataleak.retrieval import POINTS, channels, top

from .dino import paths


def rank(root, device):
    files = paths(root)
    n = sum(p.parent.name == "train" for p in files)
    arrays = {
        k: np.load(root / (k + ".npy"), mmap_mode="r")
        for k in ("global", "dense", *POINTS)
    }
    assert all(len(x) == len(files) for x in arrays.values())
    stats = {}
    results = {}
    t = time.perf_counter()
    for key, matrix in channels(arrays, n, device):
        if not np.isfinite(matrix).all():
            raise ValueError(key)
        ids = top(matrix, 32)
        results[key] = ids
        stats[key] = round(time.perf_counter() - t, 3)
        print(key, stats[key], flush=True)
        del matrix
        t = time.perf_counter()
    np.savez(root / "ranks.npz", **results)
    (root / "ranking.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    rank(a.root, a.device)
