"""New source-disjoint crop test. Gallery and query paths contain random ids."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from dataleak.embeddings import sha256

EXPECTED = "7988824fcc230c9c2e827d06d4c3e8c38a4bb568c2a88caa4a36174c35c8c9dc"
KINDS = ("tiny", "small", "medium", "jpeg", "flip", "rotate")


def rgb(img):
    return ImageOps.exif_transpose(img).convert("RGB")


def fingerprint(im):
    return hashlib.sha256(im.tobytes()).digest()


def build(parquet, prior, dst):
    if sha256(parquet) != EXPECTED:
        raise ValueError("Incorrect COCO shard")
    seen = set()
    with (prior / "truth.csv").open() as f:
        for row in csv.DictReader(f):
            if row["kind"] in ("gallery", "negative"):
                with Image.open(prior / row["path"]) as im:
                    seen.add(fingerprint(rgb(im)))
    for split in ["train", "test"]:
        (dst / split).mkdir(parents=True)
    rng = np.random.default_rng(4501)
    plan = rng.permutation(2400)
    rows = []

    def add(src, kind, payload, area="", box=""):
        path = (
            ("train/" if kind == "gallery" else "test/") + rng.bytes(12).hex() + ".jpg"
        )
        (dst / path).write_bytes(payload)
        rows.append([path, src, kind, area, box])

    table = pq.read_table(parquet, columns=["image_id", "image"])
    used = 0
    for i in rng.permutation(len(table)):
        blob = table["image"][int(i)].as_py()["bytes"]
        im = rgb(Image.open(io.BytesIO(blob)))
        key = fingerprint(im)
        if key in seen:
            continue
        seen.add(key)
        source = "train_" + str(table["image_id"][int(i)].as_py())
        slot = plan[used]
        used += 1
        add(source, "gallery" if slot < 1500 else "negative", blob)
        if slot < 1200:
            kind = KINDS[slot % 6]
            lo, hi = {
                "tiny": (0.02, 0.05),
                "medium": (0.10, 0.20),
                "rotate": (0.10, 0.20),
            }.get(kind, (0.05, 0.10))
            scale = rng.uniform(lo, hi) ** 0.5
            w, h = im.size
            a, b = round(w * scale), round(h * scale)
            x, y = rng.integers(w - a + 1), rng.integers(h - b + 1)
            ar = np.asarray(
                im.crop((x, y, x + a, y + b)).resize((w, h), Image.Resampling.BICUBIC)
            )
            quality = 95
            if kind == "jpeg":
                ar = np.clip(
                    ar.astype(np.float32) * [1.13, 0.88, 0.95] + 10, 0, 255
                ).astype(np.uint8)
                quality = int(rng.integers(24, 51))
            if kind == "flip":
                ar = ar[:, ::-1]
                quality = 65
            if kind == "rotate":
                angle = rng.choice([-1, 1]) * rng.uniform(10, 25)
                M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                ar = cv2.warpAffine(ar, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
                quality = 55
            out = io.BytesIO()
            Image.fromarray(ar).save(out, "JPEG", quality=quality)
            add(
                source,
                kind,
                out.getvalue(),
                round(a * b / (w * h), 7),
                " ".join(map(str, [x, y, a, b, w, h])),
            )
        if used == len(plan):
            break
    assert len(rows) == 3600 and len({r[1] for r in rows}) == 2400
    with (dst / "truth.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "source", "kind", "area", "box"])
        writer.writerows(sorted(rows, key=lambda r: (r[2] != "gallery", r[0])))
    print(len(rows), "files from", used, "new photographs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("parquet", "prior", "dst"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    build(a.parquet, a.prior, a.dst)
