"""COCO photos from the historical negative pool, with area bands enforced after rounding to pixels."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase11.real import history
from research.phase21.prepare import BANDS, inverse_normalized
from research.phase55.prepare import Gallery, alter, decode


def build(work, base):
    past = history(base) + [
        r
        for k in [
            "p5/flowers",
            "p5/confirm/flowers",
            "p55/flowers",
            "p55/mixed",
            "p55/field",
            "p11/test",
            "p115/test",
            "p12/test",
            "p13/test",
            "p145/test",
            "p15/test",
            "p155/test",
            "p165/test",
            "p18/panel/test",
            "p20/test",
            "p21/test",
            "p22/test",
        ]
        for r in read(base / k)
    ]
    keys = {r["source"] for r in past}
    pixels = {r["rgb"] for r in past}
    rng = np.random.default_rng(235012)
    chosen = [
        r
        for r in read(base / "p4")
        if r["kind"] == "negative"
        and r["source"].startswith("coco_")
        and r["source"] not in keys
    ]
    rng.shuffle(chosen)
    print(len(chosen), "available", flush=True)
    g = Gallery(work / "test", 235013)
    geometry = {}
    kept = 0
    for item in chosen:
        blob = (base / "p4/images" / item["path"]).read_bytes()
        im = decode(blob)
        dig = hashlib.sha256(im.tobytes()).hexdigest()
        if dig in pixels:
            continue
        pixels.add(dig)
        key = item["source"]
        if kept < 240 or kept >= 480:
            g.put(blob, key, "gallery")
        if kept < 480:
            band = list(BANDS)[kept % 3]
            lo, hi = BANDS[band]
            for _ in range(40):
                state = copy.deepcopy(rng)
                q, area = alter(im, "combined", True, rng, area_range=(lo, hi))
                if lo <= area < hi:
                    break
            else:
                raise ValueError(key)
            other, H = alter(
                im, "combined", True, state, area_range=(lo, hi), return_matrix=True
            )
            assert q == other
            g.put(q, key, "combined", area, band)
            assert g.rows[-1]["rgb"] not in pixels
            pixels.add(g.rows[-1]["rgb"])
            geometry[key] = inverse_normalized(im.size, H).tolist()
        kept += 1
        if kept == 1040:
            break
    assert len(g.rows) == len({r["rgb"] for r in g.rows}) == 1280
    g.save()
    (work / "geometry.json").write_text(json.dumps(geometry))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
