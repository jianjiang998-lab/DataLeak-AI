"""Re-use historical COCO images disjoint from our three scale-search panels."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase21.prepare import BANDS, inverse_normalized
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    previous = [
        r
        for k in ("p235", "p245", "p255", "p21", "p22")
        for r in read(base / k / "test")
    ]
    used = {r["source"] for r in previous}
    pixels = {r["rgb"] for r in previous}
    pool = read(base / "p4")
    excluded = set(used)
    used.update(r["source"] for r in pool if r["kind"] not in ("gallery", "negative"))
    chosen = [
        r
        for r in pool
        if r["kind"] == "gallery"
        and r["source"].startswith("coco_")
        and r["source"] not in used
    ]
    rng = np.random.default_rng(280001)
    rng.shuffle(chosen)
    # Fill the gallery from older originals, never using them for new queries.
    chosen.extend(
        r
        for r in pool
        if r["kind"] == "gallery"
        and r["source"].startswith("coco_")
        and r["source"] not in excluded
        and r["source"] in used
    )
    used = excluded
    gallery = Gallery(work / "test", 280002)
    geo = {}
    kept = 0
    for r in chosen:
        if r["source"] in used:
            continue
        key = r["source"]
        blob = (base / "p4/images" / r["path"]).read_bytes()
        digest = hashlib.sha256(decode(blob).tobytes()).hexdigest()
        if digest in pixels:
            continue
        if kept < 240:
            im = decode(blob)
            band = list(BANDS)[kept % 3]
            lo, hi = BANDS[band]
            for _ in range(60):
                state = copy.deepcopy(rng)
                q, area = alter(im, "combined", True, rng, area_range=(lo, hi))
                if lo <= area < hi:
                    break
            else:
                continue
            other, H = alter(
                im, "combined", True, state, area_range=(lo, hi), return_matrix=True
            )
            assert q == other
            gallery.put(q, key, "combined", area, band)
            geo[key] = inverse_normalized(im.size, H).tolist()
        if kept < 120 or kept >= 240:
            gallery.put(blob, key, "gallery")
        used.add(key)
        pixels.add(digest)
        kept += 1
        if kept == 920:
            break
    assert len(geo) == 240
    assert (
        len(gallery.rows)
        == len({r["rgb"] for r in gallery.rows} - {r["rgb"] for r in previous})
        == 1040
    )
    gallery.save()
    (work / "geometry.json").write_text(json.dumps(geo))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
