"""Measure isolated window retrieval on fixed images, comparing the same query IDs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from dataleak import cascade, chroma, micro, tiles
from research.phase6.dino import paths
from research.phase45.fit import write_csv


def speed(work, base, device, out):
    g = np.load(base / "p6/tiles/rgb.npy", mmap_mode="r")[:1200]
    queries = paths(base / "p9/test")
    rgb = np.concatenate([g, tiles.load_images(queries)])
    ratios = []
    for file in queries:
        with Image.open(file) as im:
            im = ImageOps.exif_transpose(im)
            ratios.append(im.width / im.height)
    rows = []
    for is_colour, label in [(False, "micro"), (True, "chroma")]:

        def execute(new, amount, colour=is_colour):
            block = rgb[: len(g) + amount]
            if new:
                return cascade.search(
                    block, len(g), ratios[:amount], set(), device, colour
                )
            if colour:
                return chroma.search(block, len(g), set(), device)
            return micro.search(block, len(g), ratios[:amount], device)

        # Warm-up on identical data, then alternate execution order.
        for fast in [False, True]:
            execute(fast, 2)
        for trial in range(2):
            result = {}
            for fast in [False, True] if trial == 0 else [True, False]:
                start = perf_counter()
                result[fast] = execute(fast, len(queries))
                elapsed = round(perf_counter() - start, 4)
                rows.append(
                    {
                        "descriptor": label,
                        "trial": trial,
                        "version": "compact" if fast else "full",
                        "seconds": elapsed,
                        "gallery": len(g),
                        "queries": len(queries),
                        "pairs": len(result[fast]),
                    }
                )
                print(rows[-1], flush=True)
            assert result[True] == result[False], (
                "Mismatch in candidate, location, angle or score"
            )
    write_csv(out / "speed.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    speed(args.work, args.base, args.device, args.work)
