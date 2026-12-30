"""Four balanced galleries with fixed, shared transformations and opaque names."""

import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from dataleak.embeddings import sha256

FILES = {
    "flowers": (
        "102flowers.tgz",
        "2d01ecc807db462958cfe3d92f57a8c252b4abd240eb955770201e45f783b246",
    ),
    "textures": (
        "dtd-r1.0.1.tar.gz",
        "e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205",
    ),
}
KINDS = ("plain", "color", "mirror", "rotate", "warp", "stack")
SEEDS = {"augment": 511, "coco": 512, "flowers": 513, "textures": 514}


def decode(blob):
    with Image.open(io.BytesIO(blob)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def altered(im, kind, rng, tiny):
    w, h = im.size
    scale = rng.uniform(*((0.02, 0.05) if tiny else (0.05, 0.10))) ** 0.5
    a, b = round(w * scale), round(h * scale)
    x, y = rng.integers(w - a + 1), rng.integers(h - b + 1)
    crop = im.crop((x, y, x + a, y + b)).resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(crop)
    if kind in ("rotate", "stack"):
        angle = rng.choice([-1, 1]) * rng.uniform(12, 29)
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        arr = cv2.warpAffine(arr, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if kind in ("warp", "stack"):
        pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = pts + np.float32(rng.uniform(-0.085, 0.085, (4, 2)) * [w, h])
        arr = cv2.warpPerspective(
            arr,
            cv2.getPerspectiveTransform(pts, dst),
            (w, h),
            borderMode=cv2.BORDER_REFLECT_101,
        )
    if kind in ("color", "stack"):
        arr = np.clip(arr.astype(np.float32) * [1.18, 0.89, 0.85] + 7, 0, 255).astype(
            np.uint8
        )
    if kind == "mirror":
        arr = cv2.GaussianBlur(arr[:, ::-1], (7, 7), 1.5)
    if kind == "warp":
        cv2.putText(
            arr,
            "sample",
            (w // 6, h // 2),
            0,
            w / 230,
            (255, 255, 255),
            max(1, w // 180),
            cv2.LINE_AA,
        )
    buf = io.BytesIO()
    Image.fromarray(arr).save(
        buf, "JPEG", quality=95 if kind == "plain" else int(rng.integers(30, 56))
    )
    return buf.getvalue(), round(a * b / (w * h), 7)


def sources(name, root, previous, confirm=False):
    rng = np.random.default_rng(SEEDS[name])
    if name in FILES:
        file, digest = FILES[name]
        if sha256(root / file) != digest:
            raise ValueError("Archive checksum mismatch")
        with tarfile.open(root / file) as tar:
            items = sorted(
                [
                    m
                    for m in tar
                    if m.isfile()
                    and m.name.lower().endswith(".jpg")
                    and not Path(m.name).name.startswith(".")
                    and (name == "flowers" or "/images/" in m.name)
                ],
                key=lambda x: x.name,
            )
            start = 650 if confirm else 0
            selection = rng.permutation(len(items))[start : start + 650]
            blobs = {
                i: tar.extractfile(items[i]).read()
                for i in sorted(selection, key=lambda j: items[j].offset)
            }
            for i in selection:
                yield name + "_" + str(i), blobs[i]
    else:
        import pyarrow.parquet as pq

        with (previous / "images/truth.csv").open() as f:
            known = {r["source"] for r in csv.DictReader(f)}
        from research.phase45.holdout import EXPECTED

        shard = previous / "input.parquet"
        if not shard.exists():
            shard = next(previous.glob("train-00000-*.parquet"), shard)
        if sha256(shard) != EXPECTED:
            raise ValueError("Incorrect COCO shard")
        table = pq.read_table(shard, columns=["image_id", "image"])
        for i in rng.permutation(len(table)):
            src = "train_" + str(table["image_id"][int(i)].as_py())
            if (src in known) == (name == "augment"):
                yield src, table["image"][int(i)].as_py()["bytes"]


def build(name, root, previous, confirm=False):
    if confirm and name not in FILES:
        raise ValueError(name)
    dst = (root / "confirm" if confirm else root) / name / "images"
    for s in ["train", "test"]:
        (dst / s).mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(
        5052 if confirm else 5050 if name != "augment" else 5051
    )
    slots = rng.permutation(500)
    rows = []
    seen = set()

    def put(kind, blob, area="", band=""):
        path = (
            ("train/" if kind == "gallery" else "test/") + rng.bytes(12).hex() + ".jpg"
        )
        (dst / path).write_bytes(blob)
        rows.append([path, source, kind, area, band, digest])

    for source, blob in sources(name, root, previous, confirm):
        im = decode(blob)
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen or min(im.size) < 100:
            continue
        slot = int(slots[len(seen)])
        seen.add(digest)
        put("gallery" if slot < 360 else "negative", blob)
        if slot < 300:
            kind = KINDS[slot % 6]
            tiny = (slot // 6) % 2 == 0
            edited, area = altered(im, kind, rng, tiny)
            put(kind, edited, area, "2-5" if tiny else "5-10")
        if len(seen) == 500:
            break
    if len(rows) != 800:
        raise ValueError(f"Unexpected file count {len(rows)}")
    with (dst / "truth.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path", "source", "kind", "area", "band", "rgb"])
        writer.writerows(sorted(rows, key=lambda r: (r[2] != "gallery", r[0])))
    print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SEEDS)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    build(a.name, a.root, a.previous, a.confirm)
