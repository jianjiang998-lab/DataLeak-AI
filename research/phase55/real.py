"""Pair downloaded public examples by file ID, then add unused distractors."""

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from dataleak.embeddings import sha256

from .prepare import FILES, SEEDS, Gallery


def build(root, old):
    data = root / "real"
    gallery = Gallery(root / "field", 5588)
    rows = []

    def add(source, kind, a, b, url):
        if not a.is_file() or not b.is_file() or sha256(a) == sha256(b):
            raise ValueError(source)
        gallery.put(a.read_bytes(), source, "gallery")
        gallery.put(b.read_bytes(), source, kind)
        with Image.open(a) as im, Image.open(b) as query:
            rows.append(
                {
                    "source": source,
                    "kind": kind,
                    "reference": a.name,
                    "query": b.name,
                    "link": url,
                    "reference_sha": sha256(a),
                    "query_sha": sha256(b),
                    "different_quantization": im.quantization != query.quantization,
                }
            )

    for a in sorted(data.glob("FB_*.jpg")):
        add(
            a.stem,
            "shared",
            a,
            data / a.name.replace("FB_", "FB-TW-FB_"),
            "https://loki.disi.unitn.it/~rvsmud/",
        )
    for a in sorted(data.glob("*_gt.jpg")):
        add(
            "uhdm_" + a.stem,
            "recapture",
            a,
            data / a.name.replace("_gt", "_moire"),
            "https://huggingface.co/datasets/leegwang/uhdm",
        )
    for info in sorted((root / "social").glob("*.json")):
        meta = json.loads(info.read_text())
        add(
            "flickr_" + info.stem,
            "screenshot",
            info.with_suffix(".jpg"),
            info.with_name(info.stem + "-screen.jpg"),
            meta["post"],
        )
        rows[-1]["image_url"] = meta["image"]
    if len(rows) != 94:
        raise ValueError(f"Expected 94 paired sources, got {len(rows)}")
    (root / "field/sources.json").write_text(json.dumps(rows, indent=2) + "\n")
    for name in ("flowers", "textures"):
        rng = np.random.default_rng(SEEDS[name])
        archive = old / FILES[name][0]
        if sha256(archive) != FILES[name][1]:
            raise ValueError("Archive mismatch")
        with tarfile.open(archive) as tar:
            files = sorted(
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
            ids = rng.permutation(len(files))[2100:2413]
            for j in sorted(range(len(ids)), key=lambda j: files[ids[j]].offset):
                i = ids[j]
                gallery.put(
                    tar.extractfile(files[i]).read(),
                    f"{name}_{i}",
                    "gallery" if j < 253 else "negative",
                )
    gallery.save()
    print(
        "Distinct quantization",
        sum(r["different_quantization"] for r in rows if r["kind"] == "shared"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    a = p.parse_args()
    build(a.root, a.old)
