import argparse
import json
import time
from pathlib import Path

import numpy as np

from dataleak.retrieval import pools, register, top

from .dino import paths


def inputs(root):
    ranks = dict(np.load(root / "ranks.npz"))
    with np.load(root / "tiles/tiles.npz") as tiles:
        ranks["tile"] = top(tiles["scores"], 32)
        n = len(tiles["scores"])
        if not np.array_equal(tiles["paths"], np.load(root / "kp/paths.npy")):
            raise ValueError("Image order differs")
    shortlist = json.loads((root / "kp/pairs.json").read_text())
    old, extra = pools(ranks, shortlist, n)
    return n, ranks, old, extra


def verify(root):
    files = paths(root)
    n, _, old, extra = inputs(root)
    if [x.relative_to(root / "images").as_posix() for x in files] != np.load(
        root / "kp/paths.npy"
    ).tolist():
        raise ValueError("Rebuild features")
    full = root / "tiles/matrix.npz"
    if full.exists():
        old.update(map(tuple, np.load(full)["pairs"]))
    print(len(old), len(extra), len(old | extra), flush=True)
    t = time.perf_counter()

    def log(i, total):
        print(i, total, round(time.perf_counter() - t, 2), flush=True)

    hits = register(files, old | extra, n, log)
    (root / "hits6.json").write_text(
        json.dumps({"rows": hits, "seconds": time.perf_counter() - t}, allow_nan=False)
    )
    print(len(hits), time.perf_counter() - t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
