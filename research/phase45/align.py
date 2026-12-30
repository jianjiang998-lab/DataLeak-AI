import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataleak.tiles import verify


def run(root):
    cv2.setNumThreads(1)
    with np.load(root / "tiles.npz") as d:
        t = perf_counter()
        data = list(
            verify(np.load(root / "rgb.npy", mmap_mode="r"), d["scores"], d["loc"])
        )
    (root / "aligned.json").write_text(
        json.dumps({"pairs": data, "seconds": round(perf_counter() - t, 3)})
    )
    print(root, len(data), perf_counter() - t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
