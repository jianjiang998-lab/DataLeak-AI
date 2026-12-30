"""Validate the pinned archive ranges and build a held-out real panel."""

import argparse
import hashlib
import json
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.download import URLS
from research.phase55.prepare import Gallery


def extract(work, confirm):
    return extract_ranges(
        work,
        Path(__file__).with_name("confirm.json" if confirm else "ranges.json"),
        216 if confirm else 288,
    )


def extract_ranges(work, manifest, expected, platform="FB"):
    grouped = {}
    for p in json.loads(manifest.read_text()):
        path = work / p["file"]
        recapture = path.name.startswith("uhdm_")
        if not path.exists():
            start, size = p["start"], p["length"]
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "120",
                    "--retry",
                    "2",
                    "--max-filesize",
                    str(size),
                    "-r",
                    f"{start}-{start + size - 1}",
                    URLS["recapture" if recapture else "shared"],
                    "-o",
                    str(path),
                ],
                check=True,
            )
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != p["sha"]:
            raise ValueError(path)
        for name, offset, length, crc in p["members"]:
            a, b = struct.unpack_from("<HH", raw, offset + 26)
            start = offset + 30 + a + b
            if Path(raw[offset + 30 : offset + 30 + a].decode()).name != name:
                raise ValueError(name)
            blob = zlib.decompress(raw[start : start + length], -15)
            if zlib.crc32(blob) != crc:
                raise ValueError(name)
            if recapture:
                key = "uhdm_" + name.split("_")[0]
                tag = "reference" if "_gt" in name else "recapture"
            else:
                key = platform + "_" + Path(name).stem
                tag = "reference" if path.name.startswith(platform + "_") else "shared"
            if tag in grouped.setdefault(key, {}):
                raise ValueError(key)
            grouped[key][tag] = blob
    assert len(grouped) == expected and all(len(v) == 2 for v in grouped.values())
    return grouped


def build(work, old, confirm=False):
    data = extract(work, confirm)
    history = [
        r for name in ("", "social", "confirm", "holdout") for r in read(old / name)
    ]
    if confirm:
        history += read(work / "real") + read(work / "screens")
    seen = {r["source"] for r in history}
    if any(k in seen or k + "_gt" in seen for k in data):
        raise ValueError("Old source in new panel")
    panel = Gallery(
        work / ("confirm" if confirm else "real"), 8503 if confirm else 8502
    )
    step = 2 if confirm else 3
    known = {r["rgb"] for r in history}
    for i, (key, pair) in enumerate(sorted(data.items())):
        if i % step:
            panel.put(pair["reference"], key, "gallery")
        kind = "shared" if key.startswith("FB_") else "recapture"
        panel.put(pair[kind], key, kind if i % step else "absent", band=kind)
    assert not known.intersection(r["rgb"] for r in panel.rows)
    used = {
        x["source"] for x in history[10000:] + read(work / "dev") + read(work / "test")
    }
    free = [
        r for r in history[:10000] if r["block"] == "fresh" and r["source"] not in used
    ]
    np.random.default_rng(8511).shuffle(free)
    for r in free[: 1000 - sum(r["kind"] == "gallery" for r in panel.rows)]:
        panel.put((old / "images" / r["path"]).read_bytes(), r["source"], "gallery")
    pixels = {}
    for r in panel.rows:
        if pixels.setdefault(r["rgb"], r["source"]) != r["source"]:
            raise ValueError(r["source"])
    print("identical RGB within source", len(panel.rows) - len(pixels), flush=True)
    panel.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    build(a.work, a.old, a.confirm)
