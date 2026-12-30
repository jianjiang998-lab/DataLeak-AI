import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from dataleak.angles import search


def ratio(path):
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    return w / h


def run(root, device):
    cv2.setNumThreads(1)
    t = perf_counter()
    with np.load(root / "tiles/matrix.npz") as data:
        n = int(data["n"])
        paths = data["paths"]
    ratios = [ratio(root / "images" / p) for p in paths[n:]]
    images = np.load(root / "tiles/rgb.npy", mmap_mode="r")
    result = list(search(images, n, ratios, device))
    (root / "extra.json").write_text(
        json.dumps({"seconds": round(perf_counter() - t, 3), "hits": result})
    )
    print(root, len(result), round(perf_counter() - t, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run(a.root, a.device)
