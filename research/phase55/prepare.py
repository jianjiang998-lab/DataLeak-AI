"""Fresh, balanced external galleries. Source identity never enters the matcher."""

import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dataleak.embeddings import sha256
from research.phase5.prepare import FILES, SEEDS, decode

EDITS = ("affine", "perspective", "combined", "recompressed")


def alter(image, kind, tiny, rng, training=False, area_range=None, return_matrix=False):
    w, h = image.size
    side = np.sqrt(
        rng.uniform(*(area_range or ((0.02, 0.05) if tiny else (0.05, 0.10))))
    )
    if training and rng.random() < 0.5:
        side = rng.uniform(0.45, 1.0)
    a, b = round(side * w), round(side * h)
    x, y = rng.integers([w - a + 1, h - b + 1])
    patch = image.crop((x, y, x + a, y + b)).resize((w, h), Image.Resampling.BICUBIC)
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    dst = src.copy()
    if kind in ("affine", "combined"):
        theta = np.deg2rad(rng.choice([-1, 1]) * rng.uniform(9, 32))
        mat = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        shear = rng.choice([-1, 1]) * rng.uniform(0.10, 0.24)
        dst = (dst - 0.5) @ np.array(
            [[rng.uniform(0.81, 1.16), 0], [shear, 1.0]]
        ) @ mat.T + 0.5
    if kind in ("perspective", "combined"):
        dst = dst + rng.uniform(-0.115, 0.115, (4, 2))
    scale = np.array([w - 1, h - 1])
    H = cv2.getPerspectiveTransform(np.float32(src * scale), np.float32(dst * scale))
    im = cv2.warpPerspective(
        np.asarray(patch), H, (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    if kind == "combined":
        im = np.clip(im.astype(np.float32) * [1.16, 0.89, 0.86] + 6, 0, 255).astype(
            np.uint8
        )
    edited = Image.fromarray(im)
    for quality in [83, 57, 37] if kind in ("combined", "recompressed") else [55]:
        buf = io.BytesIO()
        edited.save(buf, "JPEG", quality=quality)
        edited = decode(buf.getvalue())
    if training or return_matrix:
        crop_matrix = np.array(
            [
                [w / a, 0, (0.5 - x) * w / a - 0.5],
                [0, h / b, (0.5 - y) * h / b - 0.5],
                [0, 0, 1],
            ]
        )
        return buf.getvalue(), H @ crop_matrix
    return buf.getvalue(), a * b / (w * h)


class Gallery:
    def __init__(self, folder, seed):
        self.folder = folder / "images"
        for s in ("train", "test"):
            (self.folder / s).mkdir(parents=True, exist_ok=False)
        self.rng = np.random.default_rng(seed)
        self.rows = []

    def put(self, blob, source, kind, area="", band=""):
        dest = "train" if kind == "gallery" else "test"
        path = dest + "/" + self.rng.bytes(12).hex() + ".jpg"
        rgb = hashlib.sha256(decode(blob).tobytes()).hexdigest()
        (self.folder / path).write_bytes(blob)
        self.rows.append(
            {
                "path": path,
                "source": source,
                "kind": kind,
                "area": area,
                "band": band,
                "rgb": rgb,
            }
        )

    def save(self):
        with (self.folder / "truth.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=self.rows[0])
            out.writeheader()
            out.writerows(
                sorted(self.rows, key=lambda r: (r["kind"] != "gallery", r["path"]))
            )
        print(self.folder, len(self.rows), flush=True)


def build(name, root, old):
    seed = SEEDS.get(name, 515)
    rng = np.random.default_rng(seed)
    folder = Gallery(root / name, seed + 5000)
    if name == "pets":
        archive = root / "pets.tar.gz"
        with archive.open("rb") as f:
            if (
                hashlib.sha256(f.read(100_000_000)).hexdigest()
                != "4fbc71e4ba4c6acbcb5b0ea78b4998eaf5fbcdf2b50b1e41a2f9d127a4c71ed2"
            ):
                raise ValueError("Pets archive prefix mismatch")
    else:
        file, digest = FILES[name]
        archive = old / file
        if sha256(archive) != digest:
            raise ValueError("Archive mismatch")
    if name == "pets":
        data = {}
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                if (
                    m.isfile()
                    and m.name.endswith(".jpg")
                    and not Path(m.name).name.startswith(".")
                ):
                    data[len(data)] = tar.extractfile(m).read()
                if len(data) == 800:
                    break
        select = rng.permutation(len(data))
    else:
        with tarfile.open(archive) as tar:
            items = sorted(
                [
                    m
                    for m in tar
                    if m.isfile()
                    and m.name.lower().endswith(".jpg")
                    and not Path(m.name).name.startswith(".")
                    and (name != "textures" or "/images/" in m.name)
                ],
                key=lambda m: m.name,
            )
            start = 1300
            select = rng.permutation(len(items))[start : start + 800]
            data = {
                i: tar.extractfile(items[i]).read()
                for i in sorted(select, key=lambda i: items[i].offset)
            }
    slots = rng.permutation(720)
    seen = set()
    for i in select:
        blob = data[i]
        try:
            im = decode(blob)
        except OSError:
            continue
        rgb = hashlib.sha256(im.tobytes()).hexdigest()
        if rgb in seen or min(im.size) < 145 or not blob.startswith(b"\xff\xd8"):
            continue
        slot = int(slots[len(seen)])
        seen.add(rgb)
        source = f"{name}_{i}"
        folder.put(blob, source, "gallery" if slot < 600 else "negative")
        if slot < 400:
            kind = EDITS[slot // 100]
            tiny = slot % 2 == 0
            query, area = alter(im, kind, tiny, rng)
            folder.put(query, source, kind, area, "2-5" if tiny else "5-10")
        if len(seen) == 720:
            break
    if len(seen) != 720:
        raise ValueError(len(seen))
    folder.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["flowers", "textures", "pets"])
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    a = p.parse_args()
    build(a.name, a.root, a.old)
