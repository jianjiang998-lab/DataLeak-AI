import argparse
import json
import time
from pathlib import Path

import numpy as np

from dataleak.retrieval import POINTS, K, extract_points

from .dino import paths


def run(root, device, limit):
    files = paths(root)[:limit]
    prefix = "trial_" if limit else ""
    out = {
        k: np.lib.format.open_memmap(
            root / (prefix + k + ".npy"),
            mode="w+",
            dtype=np.float16,
            shape=(len(files), K, v[2]),
        )
        for k, v in POINTS.items()
    }
    t = time.perf_counter()

    def report(n):
        if n % 512 == 0 or n == len(files):
            print(n, round(time.perf_counter() - t, 2), flush=True)

    extract_points(files, out, device, progress=report)
    stats = {"seconds": time.perf_counter() - t, "images": len(files), "device": device}
    for k, v in out.items():
        v.flush()
        stats[k] = round(float((v[:, :, 0] != 0).sum(1).mean()), 2)
    print(stats)
    (root / (prefix + "points.json")).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.root, a.device, a.limit)
