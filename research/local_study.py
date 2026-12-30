"""Frozen v0.3 versus local alignment. Ground truth is consulted after scoring."""

import argparse
import json
from importlib.resources import files
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.fusion import candidates, score, similarities
from dataleak.local import evidence, thumbnails


def run(root, patch, split, out):
    model = json.loads(files("dataleak").joinpath("fusion.json").read_text())
    t = perf_counter()
    d = np.load(root / f"{split}.npz", allow_pickle=False)
    n = sum(x.startswith("train/") for x in d["paths"])
    din, clip, pix = d["dinov2"], d["clip"], d["pixels"]
    mats = similarities(din[:n], din[n:], clip[:n], clip[n:], (pix[:n], pix[n:]))
    i, j, x = candidates(mats)
    scores = score(x, model)
    base = np.zeros_like(mats[0], bool)
    base[tuple(d["classic"].T)] = True
    base[i, j] |= scores >= model["threshold"]
    remain = ~base[i, j]
    ii, jj = i[remain], j[remain]
    print(split, "remaining", len(ii), flush=True)
    start = perf_counter()
    tokens = np.load(patch / f"{split}.npy", mmap_mode="r")
    images = thumbnails([root / split / p for p in d["paths"]])
    tiles = pix[:, 0].reshape(-1, 16, 16)
    extra = []
    for pos, row in evidence(tiles, images, tokens, ii, jj + n):
        extra.append(dict(a=int(ii[pos]), b=int(jj[pos]), **row))
    elapsed = perf_counter() - start
    np.savez(out / f"{split}.npz", base=base, i=i, j=j)
    info = {
        "split": split,
        "seconds": round(elapsed, 3),
        "global_scoring_s": round(start - t, 3),
        "candidates": len(ii),
        "matches": extra,
    }
    (out / f"{split}.json").write_text(json.dumps(info))
    print(split, len(extra), round(elapsed, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--patches", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("splits", nargs="+")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for split in a.splits:
        run(a.features, a.patches, split, a.out)
