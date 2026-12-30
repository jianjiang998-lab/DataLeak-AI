"""Two disjoint crop challenges after the 5,600 previous STL-10 sources."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataleak.audit import collect, compare
from dataleak.embeddings import encode, sha256

if __package__:
    from .prepare_fusion import HASHES, unique_ids
else:
    from prepare_fusion import HASHES, unique_ids

KINDS = ("deep_crop", "crop_jpeg", "mirror_crop", "rectangle")


def build(root, table, ids, ng, npos, seed):
    rng = np.random.default_rng(seed)
    groups = {
        int(idx): KINDS[i % 4] for i, idx in enumerate(rng.permutation(ng)[:npos])
    }
    for s in ["train", "test"]:
        (root / s).mkdir(parents=True)
    records = {}
    for k, idx in enumerate(ids):
        src = table["image"][int(idx)].as_py()["bytes"]
        im = Image.open(io.BytesIO(src)).convert("RGB")
        for query in [False, True] if k in groups else [k >= ng]:
            kind = groups.get(k, "other") if query else "source"
            file = (
                ("test/" if query else "train/")
                + rng.bytes(10).hex()
                + (".jpg" if kind == "crop_jpeg" else ".png")
            )
            box = (-1,) * 4
            part = im
            if kind in KINDS:
                w = round(rng.uniform(0.42, 0.65) * 96)
                h = w
                if kind == "rectangle":
                    h = round(rng.uniform(0.67, 0.90) * 96)
                    if rng.random() < 0.5:
                        w, h = h, w
                x, y = int(rng.integers(0, 97 - w)), int(rng.integers(0, 97 - h))
                box = (x, y, w, h)
                part = im.crop((x, y, x + w, y + h)).resize(
                    im.size, Image.Resampling.BICUBIC
                )
                if kind == "mirror_crop":
                    part = ImageOps.mirror(part)
            if kind == "crop_jpeg":
                part.save(root / file, quality=int(rng.integers(32, 71)))
            else:
                part.save(root / file)
            records[file] = (int(idx), kind, box)
    return records


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--stl", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-dir", type=Path, default=Path(".models"))
    args = ap.parse_args()
    if sha256(args.stl) != HASHES["stl"]:
        raise ValueError("Wrong STL-10 parquet.")
    table = pq.read_table(args.stl)
    ids = unique_ids(table, 0, 7900)[5600:]
    args.out.mkdir(exist_ok=False, parents=True)
    times = {}
    for split, indices, ng, npos, seed in [
        ("pilot", ids[:600], 400, 300, 3551),
        ("fresh", ids[600:], 1200, 1000, 3552),
    ]:
        root = args.out / split
        meta = build(root, table, indices, ng, npos, seed)
        items, skips = collect(root)
        assert not skips and len(items) == len(indices) + npos
        base = compare(items)
        pairs = np.asarray(
            [(p["a"], p["b"] - ng) for p in base], dtype=np.int32
        ).reshape(-1, 2)
        paths = [i.path for i in items]
        source, method, boxes = zip(*(meta[k] for k in paths), strict=True)
        patch = np.empty((len(items), 8, 8, 384), np.float16)
        vectors = {}
        for key in ("dinov2", "clip"):
            vec, stats = encode(
                [root / k for k in paths],
                key,
                device=args.device,
                model_dir=args.model_dir,
                patch_sink=patch,
            )
            times[split + "_" + key] = stats
            print(split, key, stats, flush=True)
            vectors[key] = vec
        np.save(args.out / f"{split}.npy", patch, allow_pickle=False)
        np.savez(
            args.out / f"{split}.npz",
            source=source,
            method=method,
            boxes=boxes,
            classic=pairs,
            pixels=np.stack([i.pixels for i in items]).astype(np.float32),
            paths=paths,
            **vectors,
        )
    (args.out / "times.json").write_text(json.dumps(times, indent=2))


if __name__ == "__main__":
    main()
