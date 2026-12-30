"""Unseen query sources for paired evaluation. Both sides of the open set use identical edits."""

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from research.phase11.prepare import BANDS
from research.phase11.real import history, read
from research.phase55.prepare import Gallery, alter, decode


def make(work, base, seed=14507, texture=192, flowers=96, n=1600, extra=()):
    past = history(base) + [
        r
        for k in ["p11/test", "p115/test", "p12/test", "p13/test", *extra]
        for r in read(base / k)
    ]
    used = {r["source"] for r in past if r["kind"] != "gallery"}
    pixels = {r["rgb"] for r in past}
    rng = np.random.default_rng(seed)
    g = Gallery(work / "test", seed + 1)
    for name, count in [("textures", texture), ("flowers", flowers)]:
        pool = [r for r in past[:10000] if r["source"].startswith(name + "_")]
        free = [r for r in pool if r["source"] not in used]
        rng.shuffle(free)
        assert len(free) >= count * 2 and count % 6 == 0
        chosen = free[: count * 2]
        ids = {r["source"] for r in chosen}
        other = [r for r in pool if r["source"] not in ids]
        rng.shuffle(other)
        for i, r in enumerate(
            chosen + other[: round(n * count / (texture + flowers)) - count]
        ):
            data = (base / "p6/images" / r["path"]).read_bytes()
            if i < count or i >= count * 2:
                g.put(data, r["source"], "gallery")
            if i >= count * 2:
                continue
            band = list(BANDS)[i % 3]
            kind = "combined" if i % 2 else "reshared"
            q, area = alter(decode(data), "combined", True, rng, area_range=BANDS[band])
            if kind == "reshared":
                im = decode(q)
                x = np.asarray(im, dtype=np.float32)
                x = np.clip(
                    x * rng.uniform(0.72, 1.26, (1, 1, 3)) + rng.uniform(-12, 12),
                    0,
                    255,
                )
                buf = io.BytesIO()
                Image.fromarray(x.astype(np.uint8)).resize(
                    (int(rng.integers(245, 369)), 300), Image.Resampling.LANCZOS
                ).save(buf, "JPEG", quality=int(rng.integers(39, 72)))
                q = buf.getvalue()
            g.put(q, r["source"], kind, area, band)
            assert g.rows[-1]["rgb"] not in pixels
            pixels.add(g.rows[-1]["rgb"])
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == n + 2 * (texture + flowers)
    g.save()


if __name__ == "__main__":
    make(Path(sys.argv[1]), Path(sys.argv[2]))
