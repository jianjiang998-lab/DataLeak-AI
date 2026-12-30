"""Stress weak texture with a matched distribution of present and absent sources."""

import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from research.phase6.prepare import read
from research.phase21.prepare import BANDS, inverse_normalized
from research.phase55.prepare import Gallery, alter, decode


def encode(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def build(work, base):
    original = base / "p17/test"
    rows = read(original)
    lookup = {r["source"]: r["band"] for r in rows[2000:]}
    rng = np.random.default_rng(22019)
    g = Gallery(work / "test", 22020)
    geometry = {}
    rejected = 0
    for kind, count in [("transfer", 216), ("screens", 144), ("recapture", 120)]:
        pool = [r for r in rows[:2000] if lookup.get(r["source"]) == kind]
        rng.shuffle(pool)
        for index, r in enumerate(pool[:count]):
            key = r["source"]
            im = decode((original / "images" / r["path"]).read_bytes())
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            blob = encode(im, 95)
            im = decode(blob)
            if index < count // 2:
                g.put(blob, key, "gallery")
            band = list(BANDS)[index % 3]
            smooth = index % 2
            options = []
            for _ in range(60):
                q, H = alter(
                    im,
                    "combined",
                    True,
                    rng,
                    area_range=BANDS[band],
                    return_matrix=True,
                )
                x = np.asarray(decode(q).convert("L").resize((64, 64)))[12:52, 12:52]
                if x.std() < 1:
                    rejected += 1
                    continue
                options.append((x.std(), q, H))
                if len(options) == (3 if smooth else 1):
                    break
            assert len(options) == (3 if smooth else 1)
            _, q, H = min(options, key=lambda p: p[0])
            geometry[key] = inverse_normalized(im.size, H).tolist()
            g.put(q, key, kind + ("_smooth" if smooth else "_random"), band=band)
    distractors = [r for r in rows[:2000] if r["source"] not in lookup]
    rng.shuffle(distractors)
    for r in distractors[:560]:
        g.put((original / "images" / r["path"]).read_bytes(), r["source"], "gallery")
    assert len(geometry) == 480
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == 1280
    print("Rejected near-constant windows", rejected, flush=True)
    g.save()
    (work / "geometry.json").write_text(json.dumps(geometry))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
