"""Cache the same 10,000 gallery features for both policies, without labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataleak import budget, retrieval, tiles, tiny
from research.phase6.dino import extract, paths
from research.phase65.train import load

N = 10000


def prepare_features(folder, root, old, device, development):
    files = paths(root)
    ratios = []
    for file in files:
        with Image.open(file) as im:
            oriented = ImageOps.exif_transpose(im)
            ratios.append(oriented.width / oriented.height)
    rgb = tiles.load_images(files)
    gallery = np.load(old / "tiles/rgb.npy", mmap_mode="r")[:N]
    s, l = tiny.bank(gallery, rgb, ratios, device)
    np.savez(folder / "mini.npz", scores=s, loc=l)
    del s, l
    if not development:
        extract(root, device)
        scores = tiles.retrieve(np.concatenate([gallery, rgb]), N, device)[0]
        arrays = {
            k: np.concatenate(
                [
                    np.load(old / (k + ".npy"), mmap_mode="r")[:N],
                    np.load(root / (k + ".npy")),
                ]
            )
            for k in ("global", "dense")
        }
        result = budget.summaries(arrays, N, device, scores)
        np.savez(
            root / "neighbors.npz",
            **{k: v[0] for k, v in result.items()},
            **{k + "_scores": v[1] for k, v in result.items()},
        )


def banks(folder, root):
    with np.load(folder / "mini.npz") as z:
        windows = tiny.hypotheses(z["scores"], z["loc"], N)
    return budget.shortlist(load(root), N), windows


def run(folder, root, old, development):
    pool, windows = banks(folder, root)
    files = paths(old)[:N] + paths(root)
    if development:
        from research.phase65.probe import candidates

        pending = windows.keys() - set.union(*candidates(root).values())
        target = "extra.json"
    else:
        pending = pool | windows.keys()
        target = "raw.json"
    reg = retrieval.register(files, pending, N, lambda i, n: print(i, n, flush=True))
    (folder / target).write_text(json.dumps(reg))
    (folder / "align.json").write_text(json.dumps(tiny.align(files, windows, N)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("work", "old", "prev"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    for folder, root, dev in [
        (a.work, a.prev / "probe", True),
        (a.work / "check", a.work / "check", False),
    ]:
        prepare_features(folder, root, a.old, a.device, dev)
        run(folder, root, a.old, dev)
