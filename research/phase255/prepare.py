"""New crops from historical scene references disjoint from the phase 22 panel."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase21.prepare import BANDS, inverse_normalized
from research.phase22.prepare import encode
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    original = base / "p17/test"
    previous = read(base / "p22/test")
    used = {r["source"] for r in previous}
    pixels = {r["rgb"] for r in previous}
    rows = read(original)
    lookup = {r["source"]: r["band"] for r in rows[2000:]}
    pool = [r for r in rows[:2000] if r["source"] not in used]
    rng = np.random.default_rng(255019)
    rng.shuffle(pool)
    g = Gallery(work / "test", 255020)
    geo = {}
    for kind, count in [("transfer", 114), ("screens", 60), ("recapture", 66)]:
        candidates = [r for r in pool if lookup.get(r["source"]) == kind]
        i = 0
        for r in candidates:
            key = r["source"]
            im = decode((original / "images" / r["path"]).read_bytes())
            im.thumbnail((768, 768))
            blob = encode(im, 95)
            im = decode(blob)
            band = list(BANDS)[i % 3]
            lo, hi = BANDS[band]
            for _ in range(80):
                state = copy.deepcopy(rng)
                q, area = alter(im, "combined", True, rng, area_range=(lo, hi))
                if (
                    lo <= area < hi
                    and np.asarray(decode(q).convert("L").resize((64, 64)))[
                        12:-12, 12:-12
                    ].std()
                    >= 1
                ):
                    break
            else:
                print("No qualifying window", key, flush=True)
                continue
            if i < count // 2:
                g.put(blob, key, "gallery")
            i += 1
            other, H = alter(
                im, "combined", True, state, area_range=(lo, hi), return_matrix=True
            )
            assert q == other
            geo[key] = inverse_normalized(im.size, H).tolist()
            g.put(q, key, kind, area, band)
            if i == count:
                break
        assert i == count
    distractors = [r for r in pool if r["source"] not in lookup]
    for r in distractors[:680]:
        g.put((original / "images" / r["path"]).read_bytes(), r["source"], "gallery")
    assert len(geo) == 240
    assert len(g.rows) == len({r["rgb"] for r in g.rows} - pixels) == 1040
    g.save()
    (work / "geometry.json").write_text(json.dumps(geo))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
