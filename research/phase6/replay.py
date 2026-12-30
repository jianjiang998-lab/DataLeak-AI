"""Reuse image-level features and rebuild the rankings within each old gallery."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.retrieval import POINTS, channels, pools, register, top

from .dino import paths
from .prepare import read


def replay(root, previous, name, device):
    target = root / name
    target.mkdir(exist_ok=True)
    old = previous / name
    idx = {r["rgb"]: i for i, r in enumerate(read(root))}
    rows = read(old)
    ids = [idx[r["rgb"]] for r in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("Repeated source")
    n = sum(r["kind"] == "gallery" for r in rows)
    with np.load(old / "tiles/matrix.npz") as mat:
        if mat["paths"].tolist() != [r["path"] for r in rows]:
            raise ValueError("Path order")
        prior = set(map(tuple, mat["pairs"]))
    arrays = {
        k: np.load(root / (k + ".npy"), mmap_mode="r")[ids]
        for k in ("global", "dense", *POINTS)
    }
    ranks = {k: top(m, 32) for k, m in channels(arrays, n, device)}
    del arrays
    ranks["tile"] = top(np.load(old / "tiles/tiles.npz")["scores"], 32)
    np.savez(target / "ranks.npz", **ranks)
    _, extra = pools(ranks, [], n)
    prior_rows = json.loads((old / "verified.json").read_text())
    new_rows = register(paths(old), extra - prior, n)
    print(name, len(prior), len(extra - prior), len(new_rows), flush=True)
    (target / "hits6.json").write_text(
        json.dumps({"rows": prior_rows + new_rows}, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    for name in ("field", "mixed"):
        replay(a.root, a.previous, name, a.device)
