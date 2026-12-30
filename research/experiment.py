"""CPU-scale controlled study. Never use the deliberate contamination outside this experiment."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from dataleak.audit import audit, collect, compare
from dataleak.cli import write_report

SEEDS = (11, 23, 37, 41, 53)
LEVELS = (0, 10, 20, 40)
VARIANTS = ("exact", "jpeg", "flip", "contrast", "crop", "rotate")


def fixture(root, n=300, copies=120, offset=0, held=False):
    """Make a known-provenance gallery plus unrelated queries."""
    x = load_digits().images
    order = np.random.default_rng(2026).permutation(len(x))
    for split in ["train", "test"]:
        (root / split).mkdir(parents=True)
    for i, idx in enumerate(order[offset : offset + n + n // 3]):
        im = Image.fromarray(np.rint(x[idx] * 255 / 16).astype(np.uint8)).resize(
            (96, 96), Image.Resampling.BICUBIC
        )
        if i >= n:
            im.save(root / f"test/{i:04}_other.png")
            continue
        src = root / f"train/{i:04}.png"
        im.save(src)
        if i >= copies:
            continue
        variant = VARIANTS[i % len(VARIANTS)]
        dest = root / f"test/{i:04}_{variant}.png"
        if variant == "exact":
            shutil.copyfile(src, dest)
        elif variant == "jpeg":
            im.save(dest.with_suffix(".jpg"), quality=35 if held else 45)
        elif variant == "flip":
            ImageOps.mirror(im).save(dest)
        elif variant == "contrast":
            ImageEnhance.Contrast(im).enhance(0.8 if held else 0.72).save(dest)
        elif variant == "crop":
            im.crop((5, 5, 91, 91) if held else (6, 6, 90, 90)).resize(im.size).save(
                dest
            )
        else:
            im.rotate(-8 if held else 12, resample=Image.Resampling.BICUBIC).save(dest)


def detection(root, held=False):
    fixture(root, offset=400 if held else 0, held=held)
    samples, skips = collect(root)
    assert not skips
    truth = {
        (i, j): Path(b.path).stem.split("_")[1]
        for i, a in enumerate(samples)
        if a.split == "train"
        for j, b in enumerate(samples)
        if b.split == "test" and Path(a.path).stem == Path(b.path).stem.split("_")[0]
    }
    assert len(truth) == 120
    default = compare(samples)
    runs = {
        "byte_only": [p for p in default if p["kind"] == "exact"],
        "phash": None,
        "verified": compare(samples, 8, 0.90, mirror=False, geometry=False),
        "verified_mirror": compare(samples, 8, 0.90, geometry=False),
        "strict_mirror": compare(samples, geometry=False),
        "multi_view": default,
    }
    # Raw pHash ablation has no correlation gate.
    runs["phash"] = [
        {"a": i, "b": j}
        for i, a in enumerate(samples)
        if a.split == "train"
        for j, b in enumerate(samples)
        if b.split == "test" and np.count_nonzero(a.bits[0] != b.bits[0]) <= 8
    ]
    rows = []
    for name, pairs in runs.items():
        found = {(p["a"], p["b"]) for p in pairs}
        correct = found & truth.keys()
        tp = len(correct)
        groups = Counter(truth[p] for p in correct)
        rows.append(
            dict(
                method=name,
                tp=tp,
                fp=len(found) - tp,
                fn=len(truth) - tp,
                precision=tp / max(len(found), 1),
                recall=tp / len(truth),
                f1=2 * tp / (len(truth) + len(found)),
                **{v: groups[v] for v in VARIANTS},
            )
        )
    return rows


def partitions(y, seed):
    rng = np.random.default_rng(seed)
    ids = np.array([rng.permutation(np.flatnonzero(y == i))[:140] for i in range(10)])
    return ids[:, :60], ids[:, 60:100], ids[:, 100:]


def impact():
    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = []
    for seed in SEEDS:
        train, test, hold = partitions(y, seed)
        for level in LEVELS:
            n = level * test.shape[1] // 100
            contaminated = train.copy()
            contaminated[:, :n] = test[:, :n]
            inds = contaminated.ravel()
            for name, model in [
                ("1-NN", KNeighborsClassifier(n_neighbors=1, algorithm="brute")),
                (
                    "MLP",
                    MLPClassifier(
                        hidden_layer_sizes=(64,),
                        solver="lbfgs",
                        max_iter=600,
                        random_state=seed,
                    ),
                ),
            ]:
                model.fit(x[inds], y[inds])
                score = model.score(x[test.ravel()], y[test.ravel()])
                unseen = model.score(x[hold.ravel()], y[hold.ravel()])
                rows.append(
                    {
                        "seed": seed,
                        "model": name,
                        "overlap_pct": level,
                        "test_accuracy": score,
                        "holdout_accuracy": unseen,
                        "gap_pp": round((score - unseen) * 100, 5),
                    }
                )
    return rows


def summarize(rows):
    summary = []
    for model in ("1-NN", "MLP"):
        group = [r for r in rows if r["model"] == model]
        base = {r["seed"]: r["gap_pp"] for r in group if r["overlap_pct"] == 0}
        for level in LEVELS:
            block = [r for r in group if r["overlap_pct"] == level]
            effect = [r["gap_pp"] - base[r["seed"]] for r in block]
            summary.append(
                {
                    "model": model,
                    "level": level,
                    "test": round(
                        np.mean([r["test_accuracy"] * 100 for r in block]), 3
                    ),
                    "hold": round(
                        np.mean([r["holdout_accuracy"] * 100 for r in block]), 3
                    ),
                    "delta": round(np.mean(effect), 3),
                    "sd": round(np.std(effect, ddof=1), 3),
                }
            )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/study"))
    ap.add_argument(
        "--vision-results",
        type=Path,
        help="Add local dual-encoder scores and vision.csv to the demo",
    )
    ap.add_argument("--model-dir", type=Path, default=Path(".models"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        root = Path(tmp)
        dev = detection(root / "dev")
        det = detection(root / "study", True)
        scores = impact()
        summary = summarize(scores)
        fixture(root / "Digits", n=72, copies=24, offset=800)
        report = audit(
            root / "Digits",
            encoder="both" if args.vision_results else "classic",
            model_dir=args.model_dir,
        )
        if args.vision_results:
            with args.vision_results.open(encoding="utf-8") as f:
                report["visionStudy"] = list(csv.DictReader(f))
        report["study"] = {"detection": det, "summary": summary}
        write_report(report, out / "demo")
    for name, rows in [
        ("development", dev),
        ("detection", det),
        ("impact", scores),
        ("summary", summary),
    ]:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(report["study"], indent=2))


if __name__ == "__main__":
    main()
