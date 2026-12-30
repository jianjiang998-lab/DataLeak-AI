import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.rectify import run


def match(folder):
    t = perf_counter()
    with np.load(folder / "tiles/matrix.npz") as z:
        paths = [folder / "images" / v for v in z["paths"]]
        n = int(z["n"])
        pairs = z["pairs"]
    rows = run(paths, pairs, n, ablate=True)
    (folder / "verified.json").write_text(json.dumps(rows, allow_nan=False))
    print(folder, len(pairs), len(rows), round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        match(folder)
