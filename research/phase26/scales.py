"""Fixed-budget multiscale candidate ablation on unresolved queries."""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataleak import rescue, tiles
from research.phase6.dino import paths
from research.phase12.evaluate import load


def collect(work, out, device):
    raw = load(work / "new.json")
    ids = sorted({j for i, j in raw["extra"]})
    rgb = tiles.load_images(paths(work / "test"))
    out.mkdir(parents=True, exist_ok=True)
    for size in (192, 156, 238):
        file = out / f"{size}.npz"
        if file.exists():
            continue
        t = perf_counter()
        batch = (
            rgb
            if size == 192
            else np.stack(
                [
                    cv2.resize(
                        x,
                        (size, size),
                        interpolation=cv2.INTER_AREA if size < 192 else cv2.INTER_CUBIC,
                    )
                    for x in rgb
                ]
            )
        )
        scores = rescue.score(batch, 800, ids, device)
        assert np.isfinite(scores).all()
        np.savez(file, scores=scores, ids=ids)
        if size == 192:
            expected = set(map(tuple, raw["extra"]))
            baseline = set(rescue.select(scores, ids, set(map(tuple, raw["entry"])), 5))
            print("original picks changed", len(baseline - expected), flush=True)
        print(work.name, size, len(ids), round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    b = Path(sys.argv[1])
    for name in sys.argv[3:]:
        collect(b / name, b / "p26" / name, sys.argv[2])
