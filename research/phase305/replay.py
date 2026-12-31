"""Replay a fixed thumbnail shortlist. Split by query before scoring outcomes."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from dataleak import rectify, retrieval
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import truth


def descriptor(path):
    with Image.open(path) as im:
        im.draft("L", (96, 96))
        x = np.asarray(
            ImageOps.exif_transpose(im).convert("L").resize((48, 48)), np.float32
        )
    low = cv2.GaussianBlur(x, (0, 0), 2.0)
    v = np.stack((x - low, x - x.mean())).reshape(2, -1)
    return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)).ravel()


def collect(base, work):
    work.mkdir(parents=True, exist_ok=True)
    root = base / "p17/test"
    paths = [root / "images" / r["path"] for r in read(root)]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        features = np.stack(list(pool.map(descriptor, paths)))
    print(features.shape, flush=True)
    scores = features[2000:] @ features[:2000].T
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    proposed = {(int(i), 2000 + j) for j, row in enumerate(ids) for i in row}
    np.save(work / "candidates.npy", ids)
    result = verify(paths, proposed, 2000)
    np.save(work / "pairs.npy", result)


def verify(paths, proposed, gallery):
    model = rectify.model()

    def describe(i):
        with Image.open(paths[i]) as im:
            return rectify.describe(
                ImageOps.exif_transpose(im), 768 if i < gallery else 384
            )

    with ThreadPoolExecutor(3) as pool:
        described = {}
        needed = sorted({v for pair in proposed for v in pair})
        for k, (i, value) in enumerate(
            zip(
                needed,
                pool.map(describe, needed),
                strict=True,
            )
        ):
            described[i] = value
            if k % 400 == 0:
                print("described", k, flush=True)

        def pair(key):
            i, j = key
            a, b = described[i], described[j]
            ij, ft = rectify.candidates(a, b)
            accepted = []
            for ref in [True, False]:
                options = rectify.verify(a, b, model, ij, ft, ref)
                if options:
                    best = max(options, key=lambda x: x["detail"])
                    if retrieval.trusted(best):
                        return key, 1, 1
                keep = (
                    ((ft[:, 2] < 0.8) & (ft[:, 4] > 0))
                    if ref
                    else ft @ model[0] + model[1] >= np.log(0.35 / 0.65)
                )
                for method in ["affine", "perspective"]:
                    row = rectify.project(a, b, ij[keep], method)
                    if (
                        row
                        and 0.85 <= retrieval.area(row) <= 1.15
                        and row["gray"] >= 0.55
                        and row["detail"] >= 0.88
                        and row["inliers"] >= 40
                        and row["spread"] >= 0.15
                    ):
                        accepted.append(row)
                if options:
                    break
            return key, 0, int(bool(accepted))

        results = list(pool.map(pair, sorted(proposed)))
    return np.array([[*k, a, b] for k, a, b in results])


def evaluate(base, work):
    rows = read(base / "p17/test")
    gold = truth(rows, 2000)
    dev = {r["source"] for r in read(base / "p29/test")[1000:]}
    data = np.load(work / "pairs.npy")
    out = []
    for group in ("dev", "remaining"):
        for scope in ("all", "recapture"):
            queries = {
                j
                for j in range(2000, len(rows))
                if (rows[j]["source"] in dev) == (group == "dev")
                and (scope == "all" or rows[j]["band"] == scope)
            }
            targets = {k for k in gold if k[1] in queries}
            for i, mode in enumerate(("original", "supplement")):
                hits = {
                    (int(r[0]), int(r[1])) for r in data if r[1] in queries and r[2 + i]
                }
                out.append(
                    {
                        "panel": group,
                        "scope": scope,
                        "method": mode,
                        "queries": len(queries),
                        "positive": len(targets),
                        "candidates": 3 * len(queries),
                        "correct": len(hits & targets),
                        "wrong": len(hits - targets),
                    }
                )
    write_csv(work / "summary.csv", out)


if __name__ == "__main__":
    base, work = map(Path, sys.argv[1:])
    collect(base, work)
    evaluate(base, work)
