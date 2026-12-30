import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.tiles import load_images, retrieve


def run(root, out, device):
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((root / "train").glob("*.jpg")) + sorted(
        (root / "test").glob("*.jpg")
    )
    n = sum(x.parent.name == "train" for x in paths)
    t = perf_counter()
    images = load_images(paths)
    np.save(out / "rgb.npy", images)
    print("tiles loaded", len(paths), round(perf_counter() - t, 2), flush=True)
    scores, loc = retrieve(images, n, device, True)
    np.savez(
        out / "tiles.npz",
        paths=[p.relative_to(root).as_posix() for p in paths],
        scores=scores,
        loc=loc,
        seconds=round(perf_counter() - t, 3),
    )
    print("retrieval", round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run(a.root, a.out, a.device)
