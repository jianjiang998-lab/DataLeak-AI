"""One crop per new source. Negative sources receive the same edit distribution."""

import argparse
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from research.phase6.prepare import read
from research.phase55.prepare import FILES, Gallery, alter, decode, sha256

BANDS = {"0.15-0.5": (0.0015, 0.005), "0.8-2": (0.008, 0.02), "2-5": (0.02, 0.05)}


def prepare(work, base, *, seed=11006, positive=240, absent=72, extra=(), gallery=0):
    history = [
        row
        for name in (
            "p6",
            "p6/social",
            "p6/confirm",
            "p6/holdout",
            "p65/probe",
            "p65/screens",
            "p7/check",
            "p75/check",
            "p75/blind",
            "p85/dev",
            "p85/test",
            "p9/test",
            *extra,
        )
        for row in read(base / name)
    ]
    past = {r["source"] for r in history[10000:]}
    known = {r["source"] for r in history}
    pixels = {r["rgb"] for r in history}
    groups = [Gallery(work / "test", seed)]
    rng = np.random.default_rng(seed + 3)

    def put(g, idx, blob, source):
        band = list(BANDS)[idx % 3]
        kind = "combined" if idx % 2 == 0 else "shifted"
        query, area = alter(decode(blob), "combined", True, rng, area_range=BANDS[band])
        if kind == "shifted":
            im = decode(query)
            pixels_arr = np.asarray(im).astype(np.float32)
            # Vary white balance independently, then simulate resampling for a narrow post.
            pixels_arr = np.clip((pixels_arr - 6) / [1.16, 0.89, 0.86], 0, 255)
            x = np.clip(
                255
                * (pixels_arr / 255) ** rng.uniform(0.78, 1.24)
                * rng.uniform(0.72, 1.25, (1, 1, 3))
                + rng.uniform(-10, 10),
                0,
                255,
            )
            shape = (round(300 * rng.uniform(0.81, 1.21)), 300)
            buf = io.BytesIO()
            Image.fromarray(x.astype(np.uint8)).resize(
                shape, Image.Resampling.LANCZOS
            ).save(buf, "JPEG", quality=int(rng.integers(38, 72)))
            query = buf.getvalue()
        g.put(query, source, kind, area, band)
        assert g.rows[-1]["rgb"] not in pixels
        pixels.add(g.rows[-1]["rgb"])

    for name in ("flowers", "textures"):
        free = [
            r
            for r in history[:10000]
            if r["block"] == "fresh"
            and r["source"].startswith(name + "_")
            and r["source"] not in past
        ]
        rng.shuffle(free)
        for j, g in enumerate(groups):
            for idx, r in enumerate(free[positive * j : positive * (j + 1)]):
                put(g, idx, (base / "p6/images" / r["path"]).read_bytes(), r["source"])
        archive, digest = FILES[name]
        path = base / "p5" / archive
        if sha256(path) != digest:
            raise ValueError(archive)
        with tarfile.open(path) as tar:
            files = sorted(
                [
                    m
                    for m in tar
                    if m.isfile()
                    and m.name.lower().endswith(".jpg")
                    and not Path(m.name).name.startswith(".")
                    and (name != "textures" or "/images/" in m.name)
                ],
                key=lambda x: x.name,
            )
            picks = [
                i for i in rng.permutation(len(files)) if f"{name}_{i}" not in known
            ][: max(180, absent * 2)]
            chosen = []
            for i in sorted(picks, key=lambda i: files[i].offset):
                blob = tar.extractfile(files[i]).read()
                image = decode(blob)
                key = hashlib.sha256(image.tobytes()).hexdigest()
                if key in pixels or min(image.size) < 145:
                    continue
                pixels.add(key)
                chosen.append((blob, f"{name}_{i}"))
            rng.shuffle(chosen)
            for j, g in enumerate(groups):
                for idx, (blob, source) in enumerate(
                    chosen[j * absent : (j + 1) * absent]
                ):
                    put(g, idx, blob, source)
    assert len({r["source"] for g in groups for r in g.rows}) == 2 * (positive + absent)
    for g in groups:
        if gallery:
            targets = {r["source"] for r in g.rows}
            chosen = [r for r in history[:10000] if r["source"] in targets]
            assert len(chosen) == 2 * positive
            others = [
                r
                for r in history[:10000]
                if r["source"] not in targets and r["block"] == "fresh"
            ]
            rng.shuffle(others)
            for r in chosen + others[: gallery - len(chosen)]:
                g.put(
                    (base / "p6/images" / r["path"]).read_bytes(),
                    r["source"],
                    "gallery",
                )
            assert len(g.rows) == gallery + 2 * (positive + absent)
        g.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    prepare(a.work, a.base)
