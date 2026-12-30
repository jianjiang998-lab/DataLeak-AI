"""Construct the phase 4 audit without using filenames as features."""

import argparse
import csv
import io
import tarfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from dataleak.embeddings import sha256

COCO = {
    "val-00000-of-00002-c4f2e391ee4aba11.parquet": "dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c",
    "val-00001-of-00002-7af5414a3b178949.parquet": "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859",
}
COPY = {
    "strong.tgz": "7852c64aa4a37e8329ce08159fc947c16f09c66737db0a2479a90fc9ae40760c",
    "original.tgz": "8b85b7914fd0145bc258bde3440f6a622243ca91ee085fe2025ce7bdeb0bfb8e",
}
EDITS = ("area05", "area10", "rotate", "perspective", "screen", "flip")
N_GALLERY = 3000
N_COPIES = 1800


def edit(im, kind, rng):
    """Area measured in the original photo before subsequent edits."""
    w, h = im.size
    if kind not in EDITS:
        raise ValueError(kind)
    low, high = {"area05": (0.05, 0.10), "area10": (0.10, 0.20)}.get(kind, (0.20, 0.50))
    scale = rng.uniform(low, high) ** 0.5
    a, b = round(w * scale), round(h * scale)
    x, y = rng.integers(w - a + 1), rng.integers(h - b + 1)
    arr = np.array(
        im.crop((x, y, x + a, y + b)).resize((w, h), Image.Resampling.BICUBIC)
    )
    q = 95
    if kind == "rotate":
        angle = rng.choice([-1, 1]) * rng.uniform(12, 35)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.08)
        arr = cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        q = int(rng.integers(30, 61))
    if kind == "perspective":
        p = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = p + np.float32(rng.uniform(-0.12, 0.12, (4, 2)) * [w, h])
        arr = cv2.warpPerspective(
            arr,
            cv2.getPerspectiveTransform(p, dst),
            (w, h),
            borderMode=cv2.BORDER_REPLICATE,
        )
        arr = np.clip(arr.astype(np.float32) * [1.12, 0.94, 0.82] + 8, 0, 255).astype(
            np.uint8
        )
        q = 65
    if kind == "screen":
        canvas = np.full((h, w, 3), 235, np.uint8)
        l, t = int(0.08 * w), int(0.15 * h)
        canvas[t : h - t, l : w - l] = cv2.resize(
            arr, (w - 2 * l, h - 2 * t), interpolation=cv2.INTER_AREA
        )
        cv2.rectangle(canvas, (0, 0), (w, h // 10), (31, 44, 61), -1)
        cv2.putText(
            canvas,
            "PHOTO",
            (w // 25, h // 14),
            0,
            h / 760,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )
        overlay = canvas.copy()
        cv2.putText(
            overlay,
            "PREVIEW",
            (w // 6, h // 2),
            0,
            w / 210,
            (255, 255, 255),
            max(1, w // 120),
            cv2.LINE_AA,
        )
        arr = cv2.addWeighted(canvas, 0.55, overlay, 0.45, 0)
        q = 55
    if kind == "flip":
        arr = cv2.GaussianBlur(arr[:, ::-1], (5, 5), 1.1)
        q = 50
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return buf.getvalue(), round(a * b / (w * h), 6)


def build(data, out):
    import pyarrow.parquet as pq

    for name, expected in {**COPY, **COCO}.items():
        if sha256(data / name) != expected:
            raise ValueError(f"Wrong input {name}")
    out.mkdir(parents=True, exist_ok=False)
    for split in ["train", "test"]:
        (out / split).mkdir()
    rng = np.random.default_rng(4050)
    rows = []

    def write(split, src, kind, blob, area=""):
        path = f"{split}/{rng.bytes(12).hex()}.jpg"
        (out / path).write_bytes(blob)
        rows.append({"path": path, "source": src, "kind": kind, "area": area})

    for name in COPY:
        original = name == "original.tgz"
        with tarfile.open(data / name) as tf:
            members = sorted(
                [m for m in tf if m.isfile() and m.name.endswith(".jpg")],
                key=lambda m: m.name,
            )
            assert len(members) == (157 if original else 229)
            for m in members:
                src = "copy_" + str(int(Path(m.name).stem) // 100)
                write(
                    "train" if original else "test",
                    src,
                    "gallery" if original else "strong",
                    tf.extractfile(m).read(),
                )
    order = np.random.default_rng(4051).permutation(4952)
    seen = set()
    offset = 0
    for name in COCO:
        table = pq.ParquetFile(data / name)
        for batch in table.iter_batches(batch_size=100, columns=["image"]):
            for val in batch.column(0):
                blob = val.as_py()["bytes"]
                src = f"coco_{offset:04d}"
                slot = int(order[offset])
                offset += 1
                with Image.open(io.BytesIO(blob)) as pic:
                    im = ImageOps.exif_transpose(pic).convert("RGB")
                    import hashlib

                    key = hashlib.sha256(im.tobytes()).digest()
                    if key in seen:
                        raise ValueError(f"Duplicate photo {src}")
                    seen.add(key)
                    if slot >= N_GALLERY:
                        write("test", src, "negative", blob)
                    else:
                        write("train", src, "gallery", blob)
                        if slot < N_COPIES:
                            kind = EDITS[slot % len(EDITS)]
                            write("test", src, kind, *edit(im, kind, rng))
    assert offset == 4952
    rows.sort(key=lambda r: (r["kind"] != "gallery", r["path"]))
    gallery = {r["source"] for r in rows if r["kind"] == "gallery"}
    assert len(gallery) == 3157
    assert all((r["source"] in gallery) == (r["kind"] != "negative") for r in rows)
    with (out / "truth.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "files", len(gallery), "sources in gallery")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.data, args.out)
