"""Log the second search independently of any labels, including covered queries for ablations."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak import chroma, micro, tiles
from research.phase6.dino import paths
from research.phase7.experiment import N


def search(work, base, device):
    old = base / "p6"
    gallery = np.load(old / "tiles/rgb.npy", mmap_mode="r")[:N]
    for name, root in [("dev", base / "p85/dev"), ("test", work / "test")]:
        folder = work / name
        folder.mkdir(exist_ok=True)
        queries = tiles.load_images(paths(root))
        scores, loc = chroma.bank(
            gallery, queries, device, lambda i, name=name: print(name, i, flush=True)
        )
        np.savez(folder / "chroma.npz", scores=scores, loc=loc)
        extra = micro.windows(scores, loc, N, chroma.K, chroma.ANGLES)
        rows = chroma.align(paths(old)[:N] + paths(root), extra, N)
        (folder / "chroma.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    search(args.work, args.base, args.device)
