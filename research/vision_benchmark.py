"""Reproduce the local scan benchmark without sending any images to a service."""

import argparse
import csv
import io
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from dataleak.audit import collect, compare
from dataleak.embeddings import MODELS, encode, sha256

if __package__:
    from .experiment import fixture
else:
    from experiment import fixture

CIFAR_SHA = "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"


def photos(root, source, held):
    import pyarrow.parquet as pq

    if sha256(source) != CIFAR_SHA:
        raise ValueError(
            "Wrong CIFAR-10 parquet. See research/VISION.md for the expected download."
        )
    data = pq.read_table(source)
    ids = np.random.default_rng(2026).permutation(len(data))[
        400 * held : 400 * held + 400
    ]
    for split in ["train", "test"]:
        (root / split).mkdir(parents=True)
    labels = []
    for i, idx in enumerate(ids):
        labels.append(data["label"][int(idx)].as_py())
        raw = data["img"][int(idx)].as_py()["bytes"]
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if i >= 300:
            im.save(root / f"test/{i:04}_other.png")
            continue
        im.save(root / f"train/{i:04}.png")
        if i >= 120:
            continue
        method = ("exact", "jpeg", "flip", "color", "crop", "rotate")[i % 6]
        target = root / f"test/{i:04}_{method}.png"
        if method == "exact":
            im.save(target)
        elif method == "jpeg":
            im.save(target.with_suffix(".jpg"), quality=45 if held else 50)
        elif method == "flip":
            ImageOps.mirror(im).save(target)
        elif method == "color":
            ImageEnhance.Color(im).enhance(0.2 if held else 0.3).save(target)
        elif method == "crop":
            box = (2, 3, 28, 29) if held else (4, 2, 31, 29)
            im.crop(box).resize((32, 32), Image.Resampling.BICUBIC).save(target)
        else:
            im.rotate(-16 if held else 15, resample=Image.Resampling.BICUBIC).save(
                target
            )
    return np.asarray(labels)


def optimize(scores, truth, classic):
    """Maximize development F1 including the fixed baseline where requested."""
    eligible = ~classic
    grid = np.arange(500, 1001) / 1000

    def above(values):
        return len(values) - np.searchsorted(np.sort(values.astype(float)), grid)

    tp = above(scores[truth & eligible]) + np.count_nonzero(truth & classic)
    n = above(scores[eligible]) + classic.sum()
    f1 = 2 * tp / (truth.sum() + n)
    return float(grid[np.flatnonzero(f1 == f1.max())[-1]])


def calibrate(dino, clip, truth, base):
    """Count pairs above each threshold pair using cumulative histograms."""
    grid = np.arange(500, 1001) / 1000

    def hits(mask):
        hist = np.histogram2d(
            dino[mask].astype(float),
            clip[mask].astype(float),
            bins=[np.r_[grid, 1.01]] * 2,
        )[0]
        return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]

    tp = hits(truth & ~base) + (truth & base).sum()
    total = hits(~base) + base.sum()
    f = 2 * tp / (truth.sum() + total)
    row, col = np.argwhere(f == f.max())[-1]
    return float(grid[row]), float(grid[col])


def benchmark(root, dataset, held, args, cutoffs, perf, results):
    if dataset == "digits":
        fixture(root, offset=400 * held, held=held)
        from sklearn.datasets import load_digits

        labels = load_digits().target[
            np.random.default_rng(2026).permutation(1797)[400 * held : 400 * held + 400]
        ]
    else:
        labels = photos(root, args.cifar, held)
    phase = ["dev", "eval", "validation"][held]
    t = perf_counter()
    samples, skipped = collect(root)
    assert not skipped and len(samples) == 520
    keys = np.array([int(Path(s.path).stem[:4]) for s in samples])
    assert np.array_equal(keys[:300], np.arange(300))
    truth = keys[:300, None] == keys[None, 300:]
    same = labels[keys[:300, None]] == labels[keys[None, 300:]]
    assert truth.sum() == 120
    base = np.zeros_like(truth)
    for p in compare(samples):
        base[p["a"], p["b"] - 300] = True
    classic_s = perf_counter() - t
    paths = [root / s.path for s in samples]
    scores = {}
    for k in MODELS:
        x, stats = encode(
            paths,
            k,
            model_dir=args.model_dir,
            device=args.device,
            batch_size=args.batch_size,
            download=args.download,
        )
        scores[k] = np.clip(x[:300] @ x[300:].T, -1, 1)
        print(dataset, phase, k, stats, flush=True)
        perf.append(
            dict(
                dataset=dataset,
                split=phase,
                model=k,
                classic_s=round(classic_s, 3),
                **stats,
            )
        )
    scores["both"] = np.minimum(scores["dinov2"], scores["clip"])

    def record(method, hit, threshold):
        tp = int(np.count_nonzero(hit & truth))
        fp = int(np.count_nonzero(hit & ~truth))
        results.append(
            {
                "dataset": dataset,
                "split": phase,
                "method": method,
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": 120 - tp,
                "same_class_fp": int(np.count_nonzero(hit & ~truth & same)),
                "precision": round(tp / max(1, tp + fp), 5),
                "recall": round(tp / 120, 5),
                "f1": round(2 * tp / (120 + tp + fp), 5),
                "added_tp": int(np.count_nonzero(hit & truth & ~base)),
                "added_fp": int(np.count_nonzero(hit & ~truth & ~base)),
            }
        )

    record("classic", base, "")
    for name in ["dinov2", "clip", "both", "hybrid"]:
        score = scores["both" if name == "hybrid" else name].astype(float)
        keep = base if name == "hybrid" else np.zeros_like(base)
        if not held:
            cutoffs[name] = optimize(score, truth, keep)
        record(name, (score >= cutoffs[name]) | keep, cutoffs[name])
    for k in ["dinov2", "clip"]:
        name = "classic_" + k
        if not held:
            cutoffs[name] = optimize(scores[k], truth, base)
        record(name, base | (scores[k].astype(float) >= cutoffs[name]), cutoffs[name])
    if not held:
        cutoffs["joint"] = calibrate(scores["dinov2"], scores["clip"], truth, base)
    d, c = cutoffs["joint"]
    record(
        "joint",
        base
        | ((scores["dinov2"].astype(float) >= d) & (scores["clip"].astype(float) >= c)),
        f"{d:.3f}/{c:.3f}",
    )
    record("hybrid_default", (scores["both"] >= 0.98) | base, 0.98)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/vision"))
    ap.add_argument("--cifar", type=Path, help="Optional verified test parquet")
    ap.add_argument("--device", default="auto", choices=["cpu", "mps", "auto", "cuda"])
    ap.add_argument("--model-dir", type=Path, default=Path(".models"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print(platform.platform(), platform.machine(), flush=True)
    perf, results = [], []
    for dataset in ["digits", "cifar10"] if args.cifar else ["digits"]:
        cutoffs = {}
        for held in range(3 if dataset == "cifar10" else 2):
            with TemporaryDirectory() as tmp:
                benchmark(Path(tmp), dataset, held, args, cutoffs, perf, results)
            for name, rows in [("vision", results), ("speed", perf)]:
                with (args.out / f"{name}.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
