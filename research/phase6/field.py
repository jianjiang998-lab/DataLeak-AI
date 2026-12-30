"""Source-held-out V-SMUD validation on a different sharing chain."""

import argparse
import hashlib
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

from research.phase55.prepare import Gallery

from .prepare import read

PARTS = {
    "FB": (
        16922919,
        41537408,
        "74ea4ef9e131f38f6437e4b94d70cb220ba920726b17b84ce20861f587a97ce9",
    ),
    "FB-FL-TW": (
        1387079987,
        1400397648,
        "067d4b460abd72f6e081c4fc43ad452134a033b86278d13227365ffb35fa8d96",
    ),
}

CONFIRM = {
    "FB": (
        41537409,
        68648812,
        "b3bc7c510946f193acc56cd9910467b6f3a66645a7d88e58313b7e5a85aeefac",
    ),
    "FB-TW-FB": (
        1578847085,
        1589230371,
        "348dfa080a4dc029f8c3dd2a9d33715bb1956a123202e6cbe55ca5ae6c6b35d3",
    ),
}


def decode_part(root, name, parts):
    start, end, digest = parts[name]
    path = root / f"{start}-{end}.bin"
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-filesize",
                str(end - start + 1),
                "-r",
                f"{start}-{end}",
                "https://loki.disi.unitn.it/~rvsmud/D2-release.zip",
                "-o",
                str(path),
            ],
            check=True,
        )
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError("Archive block mismatch")
    offset = 0
    photos = {}
    while offset < len(buf):
        if buf[offset : offset + 4] != b"PK\x03\x04":
            raise ValueError(offset)
        n, m = struct.unpack_from("<HH", buf, offset + 26)
        key = Path(buf[offset + 30 : offset + 30 + n].decode()).stem
        begin = offset + 30 + n + m
        decoder = zlib.decompressobj(-15)
        photos[key] = decoder.decompress(buf[begin:])
        if not decoder.eof:
            raise ValueError("Incomplete JPEG")
        offset = len(buf) - len(decoder.unused_data)
        if buf[offset : offset + 4] == b"PK\x07\x08":
            offset += 16
    if len(photos) != 72:
        raise ValueError("Missing samples")
    return photos


HOLDOUT = {
    "FB": (
        68648813,
        93830893,
        "25723c6c962f57f51a9ac1992824a2efb2ac67ddc87df79498d6be22481d8600",
    ),
    "FB-TW-FB": (
        1589230372,
        1598247049,
        "b879c52bd2f5fc8d889c8eba2772fa283712b29b11fa771fa7c3918dc7ca3b42",
    ),
}


def build(root, confirm, holdout=False):
    parts = HOLDOUT if holdout else CONFIRM if confirm else PARTS
    a, b = [decode_part(root, name, parts) for name in parts]
    if a.keys() != b.keys():
        raise ValueError("Pair IDs differ")
    g = (
        Gallery(root / "holdout", 6021)
        if holdout
        else Gallery(
            root / ("confirm" if confirm else "social"), 6020 if confirm else 6019
        )
    )
    for i, key in enumerate(sorted(a)):
        if i % 3:
            g.put(a[key], key, "gallery")
        g.put(b[key], key, "shared" if i % 3 else "negative")
    rows = read(root)
    positive = {r["source"] for r in rows if r["kind"] != "gallery"}
    free = [r for r in rows if r["block"] == "fresh" and r["source"] not in positive]
    if confirm or holdout:
        taken = {r["source"] for r in read(root / "social")}
        if holdout:
            taken.update(r["source"] for r in read(root / "confirm"))
        free = [r for r in free if r["source"] not in taken]
    for i, j in enumerate(
        np.random.default_rng(6102 if holdout else 6101 if confirm else 6100).choice(
            len(free), 648, replace=False
        )
    ):
        r = free[j]
        g.put(
            (root / "images" / r["path"]).read_bytes(),
            r["source"],
            "gallery" if i < 552 else "negative",
        )
    sources = {}
    for row in g.rows:
        if sources.setdefault(row["rgb"], row["source"]) != row["source"]:
            raise ValueError("Repeated source")
    print("Same pixels within source", len(g.rows) - len(sources), flush=True)
    g.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    build(a.root, a.confirm, a.holdout)
