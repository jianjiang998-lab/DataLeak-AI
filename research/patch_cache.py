"""Compute DINOv2 spatial descriptors for the unchanged v0.3 experiments."""

import argparse
from pathlib import Path

import numpy as np

from dataleak.embeddings import encode


def extract(root, out, split, device, model_dir):
    with np.load(root / f"{split}.npz", allow_pickle=False) as src:
        paths = [root / split / p for p in src["paths"]]
        cols = np.empty((len(paths), 8, 8, 384), np.float16)
        d, stats = encode(
            paths, "dinov2", model_dir=model_dir, device=device, patch_sink=cols
        )
        cosine = np.sum(d * src["dinov2"], axis=1)
        if np.min(cosine) < 0.9999:
            raise ValueError("DINOv2 baseline drift")
    print(split, stats, float(np.min(cosine)), flush=True)
    np.save(out / f"{split}.npy", cols, allow_pickle=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-dir", type=Path, default=Path(".models"))
    ap.add_argument(
        "--splits", nargs="+", default=["dev", "stress", "external", "test"]
    )
    a = ap.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    for key in a.splits:
        extract(a.features, a.out, key, a.device, a.model_dir)
