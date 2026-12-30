"""Recombine original files in a common gallery, deduplicating normalized scenes."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase11.real import history
from research.phase55.prepare import Gallery, decode
from research.phase85.screens import verify

SETS = (
    "p85/real",
    "p85/confirm",
    "p11/field",
    "p85/screens",
    "p11/screens",
    "p115/screens",
)


def scene(s):
    return (
        s.removeprefix("TW_")
        .removeprefix("FL_")
        .removeprefix("FB_")
        .removesuffix("_gt")
    )


def leftovers(base):
    past = history(base) + [r for name in SETS for r in read(base / name)]
    keys = {scene(r["source"]) for r in past}
    pixels = {r["rgb"] for r in past}
    extra = []
    for name in ("p85", "p11", "p115"):
        for f in sorted((base / name / "screen").glob("*/*.json")):
            key = "flickr_" + f.stem
            if key in keys:
                continue
            a, b = f.with_suffix(".jpg"), f.with_name(f.stem + "-screen.jpg")
            if not a.exists() or not b.exists():
                continue
            ref, shot = decode(a.read_bytes()), decode(b.read_bytes())
            digests = {hashlib.sha256(im.tobytes()).hexdigest() for im in (ref, shot)}
            if digests & pixels or len(digests) != 2:
                continue
            box = json.loads(f.read_text())["box"]
            if (
                min(box["x"], box["y"]) < 0
                or box["x"] + box["width"] > shot.width
                or box["y"] + box["height"] > shot.height
            ):
                continue
            if not verify(ref, shot, box) > 0.90:
                continue
            extra.append([name, f.parent.name, f.stem])
            pixels.update(digests)
            keys.add(key)
    return extra


def build(work, base):
    groups = Gallery(work / "test", 17004)
    seen = set()

    def add(key, band, q, ref=None):
        if key in seen:
            return
        seen.add(key)
        if ref:
            groups.put(ref.read_bytes(), key, "gallery")
        groups.put(q.read_bytes(), key, "present" if ref else "absent", band=band)

    for tag in SETS:
        data = read(base / tag)
        folder = base / tag / "images"
        refs = {r["source"]: folder / r["path"] for r in data[:1000]}
        for r in data[1000:]:
            s = r["source"]
            assert (s in refs) == (r["kind"] != "absent")
            label = {
                "FB": "transfer",
                "TW": "transfer",
                "FL": "transfer",
                "uhdm": "recapture",
                "flickr": "screens",
            }[s.split("_")[0]]
            add(scene(s), label, folder / r["path"], refs.get(s))
    extra = json.loads(Path(__file__).with_name("screens.json").read_text())
    for i, (tag, account, k) in enumerate(extra):
        root = base / tag / "screen" / account
        a, b = root / (k + ".jpg"), root / (k + "-screen.jpg")
        box = json.loads((root / (k + ".json")).read_text())["box"]
        assert verify(decode(a.read_bytes()), decode(b.read_bytes()), box) > 0.90
        add("flickr_" + k, "extra", b, a if i % 3 else None)
    print(Counter((r["band"], r["kind"]) for r in groups.rows), flush=True)
    pool = [
        r
        for r in read(base / "p6")[:10000]
        if r["source"].split("_")[0] in ("flowers", "textures")
    ]
    np.random.default_rng(17005).shuffle(pool)
    for r in pool[: 2000 - sum(r["kind"] == "gallery" for r in groups.rows)]:
        groups.put(
            (base / "p6/images" / r["path"]).read_bytes(), r["source"], "gallery"
        )
    pixels = {}
    for r in groups.rows:
        assert pixels.setdefault(r["rgb"], r["source"]) == r["source"], r["source"]
    groups.save()


if __name__ == "__main__":
    work, base = map(Path, sys.argv[1:3])
    if "--select" in sys.argv:
        data = leftovers(base)
        print("extra", len(data))
        Path(__file__).with_name("screens.json").write_text(
            json.dumps(data, indent=2) + "\n"
        )
    else:
        build(work, base)
