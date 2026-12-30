"""Build a fixed 10k retrieval gallery, with new and historical queries separated."""

import argparse
import csv
import hashlib
import tarfile
from pathlib import Path

import numpy as np

from research.phase55.prepare import EDITS, FILES, Gallery, alter, decode, sha256


def read(path):
    with (path / "images/truth.csv").open() as f:
        return list(csv.DictReader(f))


def build(root, old, prev):
    used = set()
    for folder in [
        old / g for g in ["flowers", "textures", "confirm/flowers", "confirm/textures"]
    ] + [prev / g for g in ["field", "mixed", "textures", "flowers", "pets"]]:
        used.update(
            r["rgb"] for r in read(folder) if r["kind"] in ("gallery", "negative")
        )
    gallery = Gallery(root, 6012)
    for tag in ["mixed", "field"]:
        for row in read(prev / tag):
            gallery.put(
                (prev / tag / "images" / row["path"]).read_bytes(),
                row["source"],
                row["kind"],
                row["area"],
                row["band"],
            )
            gallery.rows[-1]["block"] = tag
    rng = np.random.default_rng(6306)
    slots = rng.permutation(8240)
    k = 0
    for name in ("textures", "flowers"):
        file, digest = FILES[name]
        if sha256(old / file) != digest:
            raise ValueError(file)
        with tarfile.open(old / file) as tar:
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
            for i in sorted(range(len(items)), key=lambda i: items[i].offset):
                blob = tar.extractfile(items[i]).read()
                image = decode(blob)
                rgb = hashlib.sha256(image.tobytes()).hexdigest()
                if rgb in used:
                    continue
                used.add(rgb)
                slot = slots[k]
                k += 1
                source = f"{name}_{i}"
                gallery.put(blob, source, "gallery" if slot < 8200 else "negative")
                gallery.rows[-1]["block"] = "fresh"
                if slot < 400:
                    kind = EDITS[slot // 100]
                    tiny = slot % 2 == 0
                    query, area = alter(image, kind, tiny, rng)
                    gallery.put(query, source, kind, area, "2-5" if tiny else "5-10")
                    gallery.rows[-1]["block"] = "fresh"
                if k == len(slots):
                    break
        print(name, k, flush=True)
    if k != len(slots):
        raise ValueError(k)
    gallery.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["root", "old", "prev"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.root, a.old, a.prev)
