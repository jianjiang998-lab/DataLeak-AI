"""Second evaluation with unseen query sources on the same gallery."""

import argparse
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import EDITS, Gallery, alter, decode


def prepare(root, old, prev, pets):
    rows = read(old)
    seen = {
        x["source"]
        for x in rows[10000:]
        + read(prev / "probe")
        + read(prev / "screens")
        + read(old / "holdout")
        + read(old / "confirm")
        + read(old / "social")
    }
    fresh = [
        r for r in rows[:10000] if r["block"] == "fresh" and r["source"] not in seen
    ]
    rng = np.random.default_rng(701)
    rng.shuffle(fresh)
    gallery = Gallery(root, 702)
    for i, r in enumerate(fresh[:600]):
        image = decode((old / "images" / r["path"]).read_bytes())
        fraction = 1.0
        if i < 200:
            w, h = image.size
            a, b = round(0.63246 * w), round(0.63246 * h)
            x, y = rng.integers([w - a + 1, h - b + 1])
            image = image.crop((x, y, x + a, y + b)).resize((w, h))
            fraction = a * b / (w * h)
        kind = EDITS[i % 4]
        query, area = alter(image, kind, i < 400, rng)
        gallery.put(
            query,
            r["source"],
            kind,
            fraction * area,
            ["0.8-2", "2-5", "5-10"][i // 200],
        )
    seen.update(r["source"] for r in rows)
    for r in read(pets):
        if r["kind"] == "gallery" and r["source"] not in seen:
            gallery.put(
                (pets / "images" / r["path"]).read_bytes(), r["source"], "negative"
            )
            if len(gallery.rows) == 680:
                break
    assert len(gallery.rows) == 680
    assert (
        len({x["rgb"] for x in gallery.rows + rows + read(prev / "probe")})
        == len(gallery.rows) + len(rows) + 680
    )
    gallery.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "old", "prev", "pets"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.root, a.old, a.prev, a.pets)
