import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.geometry import LIMIT, WIDTH, extract


def run(root, out):
    paths = sorted((root / "train").glob("*.jpg")) + sorted(
        (root / "test").glob("*.jpg")
    )
    mirror = {
        i: len(paths) + j
        for j, i in enumerate(i for i, p in enumerate(paths) if p.parent.name == "test")
    }
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "paths.npy", [p.relative_to(root).as_posix() for p in paths])
    data = np.lib.format.open_memmap(
        out / "points.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(paths) + len(mirror), LIMIT, WIDTH),
    )
    t = perf_counter()
    extract(paths, mirror, data)
    data.flush()
    (out / "extract_s.txt").write_text(str(perf_counter() - t))
    print("RootSIFT", data.shape, perf_counter() - t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
