"""Prepare disjoint image-copy challenges and cache local feature arrays."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from dataleak.audit import collect, compare
from dataleak.embeddings import encode, sha256

HASHES = {
    "cifar": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    "stl": "298b23e983c755dfba2c69dec181340221deb1a5ad6651990c7c5c559fb892be",
}
SPLITS = ("train", "dev", "test", "external", "stress")
EDITS = ("exact", "jpeg", "mirror", "color", "crop", "rotate", "occlude", "crop_jpeg")
HARD = (
    "mirror_crop",
    "rotate_jpeg",
    "grayscale_crop",
    "blur_jpeg",
    "occlude_mirror",
    "deep_crop",
    "rotate_color",
    "framed",
)
GALLERY = 2000
SOURCES = 2800
COPIES = 800


def edit(im, name, rng):
    size = im.width

    def crop(img, minimum=0.68, maximum=0.92):
        side = round(size * rng.uniform(minimum, maximum))
        x, y = rng.integers(0, size - side + 1, size=2)
        return img.crop((x, y, x + side, y + side)).resize(
            im.size, Image.Resampling.BICUBIC
        )

    if name == "deep_crop":
        im = crop(im, 0.42, 0.65)
    elif "crop" in name:
        im = crop(im)
    if "mirror" in name:
        im = ImageOps.mirror(im)
    if "rotate" in name:
        angle = rng.uniform(8, 24) * rng.choice([-1, 1])
        im = im.rotate(angle, resample=Image.Resampling.BICUBIC)
    if "color" in name:
        im = ImageEnhance.Color(im).enhance(rng.uniform(0, 0.4))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7, 1.2))
    if "occlude" in name:
        im = im.copy()
        side = round(size * rng.uniform(0.25, 0.5))
        x, y = rng.integers(0, size - side + 1, size=2)
        im.paste((128, 128, 128), (int(x), int(y), int(x + side), int(y + side)))
    if name == "grayscale_crop":
        im = ImageOps.grayscale(im).convert("RGB")
    if name == "blur_jpeg":
        im = im.filter(ImageFilter.GaussianBlur(radius=size * 0.022))
    if name == "framed":
        im = ImageOps.expand(im, border=size // 7, fill="white").resize(
            im.size, Image.Resampling.BICUBIC
        )
    return im


def build(root, table, indices, split, seed):
    rng = np.random.default_rng(seed)
    names = HARD if split == "stress" else EDITS
    source = table.column("img" if "img" in table.column_names else "image")
    labels = table.column("label")
    methods = {
        int(i): names[j % 8] for j, i in enumerate(rng.permutation(GALLERY)[:COPIES])
    }
    metadata = {}
    for s in ["train", "test"]:
        (root / s).mkdir(parents=True)
    for i, idx in enumerate(indices):
        im = Image.open(io.BytesIO(source[int(idx)].as_py()["bytes"])).convert("RGB")
        for query in [False, True] if i in methods else [i >= GALLERY]:
            method = methods.get(i, "other") if query else "source"
            folder = "test" if query else "train"
            filename = f"{folder}/{rng.bytes(10).hex()}" + (
                ".jpg" if "jpeg" in method else ".png"
            )
            transformed = edit(im, method, rng)
            if "jpeg" in method:
                transformed.save(root / filename, quality=int(rng.integers(28, 76)))
            else:
                transformed.save(root / filename)
            metadata[filename] = (int(idx), method, labels[int(idx)].as_py())
    return metadata


def unique_ids(table, skip, n):
    # Exclude the 1,200 sources used in phase 2 and any pixel-identical copies.
    source = table.column("img" if "img" in table.column_names else "image")
    chosen, seen = [], set()
    for pos, i in enumerate(np.random.default_rng(2026).permutation(len(table))):
        im = Image.open(io.BytesIO(source[int(i)].as_py()["bytes"])).convert("RGB")
        key = hashlib.sha256(im.tobytes()).digest()
        if pos >= skip and key not in seen:
            chosen.append(i)
        seen.add(key)
        if len(chosen) == n:
            return np.array(chosen)
    raise ValueError("Not enough distinct images.")


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True, type=Path)
    ap.add_argument("--stl", required=True, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-dir", type=Path, default=Path(".models"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    timings = []
    for key, path, splits, skip in [
        ("cifar", args.cifar, SPLITS[:3], 1200),
        ("stl", args.stl, SPLITS[3:], 0),
    ]:
        if sha256(path) != HASHES[key]:
            raise ValueError(f"Wrong {key} parquet")
        table = pq.read_table(path)
        ids = unique_ids(table, skip, SOURCES * len(splits)).reshape(
            len(splits), SOURCES
        )
        for split, indices in zip(splits, ids, strict=True):
            root = args.out / split
            print(split, "generating", flush=True)
            meta = build(root, table, indices, split, 4100 + SPLITS.index(split))
            t = perf_counter()
            items, skips = collect(root)
            assert (
                not skips
                and len(items) == SOURCES + COPIES
                and items[GALLERY].split == "test"
            )
            positives = compare(items)
            pairs = np.array(
                [(p["a"], p["b"] - GALLERY) for p in positives], dtype=np.int32
            ).reshape(-1, 2)
            classic = round(perf_counter() - t, 3)
            src, method, label = zip(*(meta[x.path] for x in items), strict=True)
            vectors = {}
            for model in ("dinov2", "clip"):
                vec, stats = encode(
                    [root / x.path for x in items],
                    model,
                    device=args.device,
                    model_dir=args.model_dir,
                )
                vectors[model] = vec
                print(split, model, stats["images_s"], stats["device"], flush=True)
                timings.append(
                    dict(split=split, model=model, classic_s=classic, **stats)
                )
            np.savez(
                args.out / f"{split}.npz",
                source=src,
                method=method,
                label=label,
                classic=pairs,
                pixels=np.stack([x.pixels for x in items]).astype(np.float32),
                paths=[x.path for x in items],
                **vectors,
            )
            with (args.out / "timings.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(timings[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(timings)


if __name__ == "__main__":
    main()
