"""Reuse gallery features, then verify the union once under the same rules."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dataleak import budget, geometry, retrieval, tiles
from research.phase6.dino import paths

N = 10000


def rank(root, old, device):
    query = paths(root)
    n = N

    def combine(name, new):
        return np.concatenate([np.load(old / (name + ".npy"), mmap_mode="r")[:n], new])

    t = time.perf_counter()
    rgb = combine("tiles/rgb", tiles.load_images(query))
    tile = budget.compact(tiles.retrieve(rgb, n, device)[0])
    del rgb
    result = {"tile": tile}
    print("tile", time.perf_counter() - t, flush=True)
    arrays = {
        k: combine(k, np.load(root / (k + ".npy"), mmap_mode="r"))
        for k in ["global", "dense", "superpoint", "disk"]
    }
    for k, v in retrieval.channels(arrays, n, device):
        result[k] = budget.compact(v)
        print(k, time.perf_counter() - t, flush=True)
    np.savez(
        root / "neighbors.npz",
        **{k: v[0] for k, v in result.items()},
        **{k + "_scores": v[1] for k, v in result.items()},
    )
    dino = arrays["global"]
    del arrays
    q = len(query)
    points = np.zeros((2 * q, geometry.LIMIT, geometry.WIDTH), np.float32)
    geometry.extract(query, {i: i + q for i in range(q)}, points)
    bank = combine("kp/points", points)
    words = geometry.visual_words(bank, n, device)
    short = geometry.shortlist(words, n, dino)
    (root / "sift.json").write_text(json.dumps(short))
    print("sift", time.perf_counter() - t, flush=True)


def candidates(root):
    with np.load(root / "neighbors.npz") as z:
        ranks = {k: z[k] for k in (*budget.BRANCHES, *retrieval.POINTS)}
        summary = {k: (ranks[k], z[k + "_scores"]) for k in budget.BRANCHES}
    first, extra = retrieval.pools(
        ranks, json.loads((root / "sift.json").read_text()), N
    )
    return {"retrieve": first | extra, "efficient": budget.shortlist(summary, N)}


def verify(root, old):
    pool = set.union(*candidates(root).values())
    files = paths(old)[:N] + paths(root)
    print("union", len(pool), flush=True)
    hits = retrieval.register(files, pool, N, lambda i, n: print(i, n, flush=True))
    (root / "hits.json").write_text(json.dumps(hits))
    print("hits", len(hits))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "old"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    if not a.cached:
        rank(a.root, a.old, a.device)
    verify(a.root, a.old)
