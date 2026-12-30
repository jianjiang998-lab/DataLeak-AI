import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataleak import micro, tiles, tiny
from research.phase6.dino import paths


def run(work, old, name, learned, device):
    root = work / name
    tag = "micro" if learned else "raw_rgb"
    gallery = np.load(old / "tiles/rgb.npy", mmap_mode="r")[:10000]
    files = paths(root)
    ratios = []
    for file in files:
        with Image.open(file) as img:
            im = ImageOps.exif_transpose(img)
            ratios.append(im.width / im.height)
    rgb = tiles.load_images(files)
    start = time.perf_counter()
    scores, loc = micro.bank(
        gallery,
        rgb,
        ratios,
        device,
        learned,
        lambda i: print(
            name, tag, i, round(time.perf_counter() - start, 2), flush=True
        ),
    )
    print("ranked", time.perf_counter() - start, flush=True)
    np.savez(root / (tag + ".npz"), scores=scores, loc=loc)
    windows = micro.windows(scores, loc, 10000)
    rows = tiny.align(paths(old)[:10000] + files, windows, 10000, micro.GRIDS)
    (root / (tag + ".json")).write_text(json.dumps(rows))
    print("aligned", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    for name, learned in [
        ("dev", True),
        ("dev", False),
        ("test", True),
        ("test", False),
    ]:
        run(a.work, a.old, name, learned, a.device)
