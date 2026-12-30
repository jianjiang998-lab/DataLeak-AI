"""Learn point correctness using known COCO warps, including mismatched pairs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from dataleak.rectify import FEATURES, candidates, describe

from .prepare import EDITS, alter, decode


def sample(record):
    i, path = record
    rng = np.random.default_rng(5550 + i)
    with Image.open(path) as f:
        img = ImageOps.exif_transpose(f).convert("RGB")
    blob, H = alter(img, EDITS[i % 4], bool(i % 8 < 4), rng, training=True)
    a = describe(img, 768)
    b = describe(decode(blob), 384)
    h, w = a[0].shape
    sx, sy = w / img.width, h / img.height
    scale = np.array([[sx, 0, (sx - 1) * 0.5], [0, sy, (sy - 1) * 0.5], [0, 0, 1]])
    return a, b, scale @ H @ np.linalg.inv(scale)


def dataset(records):
    rows = []
    for i, (a, b, H) in enumerate(records):
        ij, x = candidates(a, b)
        if len(ij):
            truth = cv2.perspectiveTransform(
                a[1][ij[:, 0], :2, None].transpose(0, 2, 1), H
            )[:, 0]
            labels = np.linalg.norm(truth - b[1][ij[:, 1], :2], axis=1) < 4
            rows.append((x, labels))
        _, neg = candidates(a, records[i - 1][1])
        rows.append((neg, np.zeros(len(neg), bool)))
    return tuple(np.concatenate(group) for group in zip(*rows, strict=True))


def train(root, out):
    cv2.setNumThreads(1)
    paths = sorted((root / "augment/images/train").glob("*.jpg"))
    assert len(paths) == 360
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(sample, enumerate(paths)))
    x, y = dataset(records[:300])
    tx, ty = dataset(records[300:])
    norm = StandardScaler().fit(x)
    lr = LogisticRegression(max_iter=500).fit(norm.transform(x), y)
    weights = lr.coef_[0] / norm.scale_
    bias = float(lr.intercept_[0] - weights @ norm.mean_)
    s = tx @ weights + bias
    metrics = {
        "train": len(x),
        "positive": int(y.sum()),
        "dev": len(tx),
        "dev_positive": int(ty.sum()),
        "AP": average_precision_score(ty, s),
        "ratio_AP": average_precision_score(ty, -tx[:, 2]),
    }
    out.mkdir(exist_ok=True, parents=True)
    (out / "correspondence.json").write_text(
        json.dumps(
            {"features": FEATURES, "weights": weights.tolist(), "bias": bias}, indent=2
        )
        + "\n"
    )
    (out / "fit.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("p5", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    train(a.p5, a.out)
