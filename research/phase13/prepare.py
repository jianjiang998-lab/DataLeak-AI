"""Texture-only open-set panel. Source files are reused only as historical gallery items."""

import sys
from pathlib import Path

import numpy as np

from research.phase11.prepare import BANDS
from research.phase11.real import history, read
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    past = history(base) + [
        r for name in ["p11/test", "p115/test", "p12/test"] for r in read(base / name)
    ]
    used = {r["source"] for r in past if r["kind"] != "gallery"}
    pool = [r for r in past[:10000] if r["source"].startswith("textures_")]
    free = [r for r in pool if r["source"] not in used]
    rng = np.random.default_rng(13007)
    rng.shuffle(free)
    assert len(free) >= 360
    selection = free[:360]
    keys = {r["source"] for r in selection}
    assert len(keys) == 360
    other = [r for r in pool if r["source"] not in keys]
    rng.shuffle(other)
    g = Gallery(work / "test", 13008)
    for i, r in enumerate(selection + other[:880]):
        blob = (base / "p6/images" / r["path"]).read_bytes()
        if i < 120 or i >= 360:
            g.put(blob, r["source"], "gallery")
        if i < 360:
            band = list(BANDS)[i % 3]
            kind = "combined" if i % 2 else "affine"
            query, area = alter(decode(blob), kind, True, rng, area_range=BANDS[band])
            g.put(query, r["source"], kind, area, band)
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == 1360
    g.save()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
