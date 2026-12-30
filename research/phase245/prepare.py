"""A new COCO split, balanced for particularly smooth patches and source absence."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase21.prepare import BANDS, inverse_normalized
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    prior = read(base / "p235/test")
    used = {r["source"] for r in prior}
    pixels = {r["rgb"] for r in prior}
    pool = read(base / "p4")
    used.update(r["source"] for r in pool if r["kind"] not in ("gallery", "negative"))
    pool = [
        r for r in pool if r["source"].startswith("coco_") and r["source"] not in used
    ]
    rng = np.random.default_rng(245019)
    rng.shuffle(pool)
    chosen = [r for r in pool if r["kind"] == "negative"][:720] + [
        r for r in pool if r["kind"] == "gallery"
    ][:440]
    g = Gallery(work / "test", 245020)
    geo = {}
    for i, r in enumerate(chosen):
        key = r["source"]
        data = (base / "p4/images" / r["path"]).read_bytes()
        if i < 360 or i >= 720:
            g.put(data, key, "gallery")
        if i >= 720:
            continue
        im = decode(data)
        band = list(BANDS)[i % 3]
        lo, hi = BANDS[band]
        opts = []
        for _ in range(60):
            state = copy.deepcopy(rng)
            q, area = alter(im, "combined", True, rng, area_range=(lo, hi))
            if not lo <= area < hi:
                continue
            x = np.asarray(decode(q).convert("L").resize((64, 64)))[12:52, 12:52]
            if x.std() < 1:
                continue
            opts.append((x.std(), q, state, area))
            if len(opts) == (3 if i % 2 else 1):
                break
        assert len(opts) == (3 if i % 2 else 1)
        _, q, state, area = min(opts, key=lambda a: a[0])
        other, H = alter(
            im, "combined", True, state, area_range=(lo, hi), return_matrix=True
        )
        assert q == other
        g.put(q, key, "smooth" if i % 2 else "combined", area, band)
        geo[key] = inverse_normalized(im.size, H).tolist()
    assert len(geo) == 720
    assert len(g.rows) == len({r["rgb"] for r in g.rows} - pixels) == 1520
    g.save()
    (work / "geometry.json").write_text(json.dumps(geo))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
