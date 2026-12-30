import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.embeddings import encode


def paths(root):
    return sorted((root / "images/train").glob("*.jpg")) + sorted(
        (root / "images/test").glob("*.jpg")
    )


def extract(root, device):
    files = paths(root)
    dense = np.lib.format.open_memmap(
        root / "dense.npy", mode="w+", shape=(len(files), 16, 16, 384), dtype=np.float16
    )
    vectors, stats = encode(files, "dinov2", device=device, dense_sink=dense)
    dense.flush()
    np.save(root / "global.npy", vectors)
    (root / "dino.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    extract(a.root, a.device)
