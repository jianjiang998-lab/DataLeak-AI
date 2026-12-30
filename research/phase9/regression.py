"""Replay the original Phase 8.5 held-out set after enabling the fallback."""

import argparse
import json
from pathlib import Path

from dataleak import chroma, tiles
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan
from research.phase85.evaluate import N, table

from .evaluate import OUT, indices


def regression(work, base, device, out):
    old = base / "p6"
    root = base / "p85"
    rows = read(old)[:N] + read(root / "test")
    files = paths(old)[:N] + paths(root / "test")
    control = scan(root / "full-scan", rows, "micro")
    pending = {j for _, j in control}
    cache = work / "regression.json"
    if not cache.exists():
        extra = chroma.search(tiles.load_images(files), N, pending, device)
        aligned = chroma.align(files, extra, N)
        cache.write_text(json.dumps(aligned))
    found = indices(
        chroma.extend(files, list(control.values()), json.loads(cache.read_text()))
    )
    stats, details = table(
        "regression",
        rows,
        N,
        {"micro": set(control), "robust": set(found)},
        ["all", "band", "kind"],
    )
    write_csv(out / "regression.csv", stats)
    write_csv(out / "regression_pairs.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    regression(args.work, args.base, args.device, args.out)
