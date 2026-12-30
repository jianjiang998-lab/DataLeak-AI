"""Capture public signed-out views, check the central region and blind the scanner."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import Gallery, decode

ACCOUNTS = {
    "nasa2explore": (1280, 900),
    "nasawebbtelescope": (930, 1050),
    "usdagov": (1440, 900),
    "biodivlibrary": (960, 850),
}


def verify(ref, screen, box):
    x, y, w, h = (round(box[key]) for key in ("x", "y", "width", "height"))
    a = cv2.resize(np.asarray(ref.convert("L")), (w, h), interpolation=cv2.INTER_AREA)
    b = np.asarray(screen.convert("L"))[y : y + h, x : x + w]
    assert a.shape == b.shape
    crop = np.s_[h // 6 : -h // 6, w // 6 : -w // 6]
    return float(np.corrcoef(a[crop].ravel(), b[crop].ravel())[0, 1])


def build(work, old, fetch):
    root = work / "screen"
    sources = json.loads(Path(__file__).with_name("posts.json").read_text())
    records = []
    for name, size in ACCOUNTS.items():
        folder = root / name
        if fetch:
            from research.phase55.capture import capture

            capture(
                folder,
                sources[name],
                dict(zip(["width", "height"], size)),
                f"https://www.flickr.com/photos/{name}/",
            )
        for i, key in enumerate(sources[name]):
            meta = json.loads((folder / (key + ".json")).read_text())
            ref = (folder / (key + ".jpg")).read_bytes()
            screen = (folder / (key + "-screen.jpg")).read_bytes()
            assert decode(screen).size == size and "/" + key + "_" in meta["image"]
            quality = verify(decode(ref), decode(screen), meta["box"])
            if not quality > 0.9:
                raise ValueError((key, quality))
            records.append((i, key, name, ref, screen, quality))
    print(len(records), min(r[-1] for r in records))
    panel = Gallery(work / "screens", 8522)
    for i, key, name, ref, screen, _ in records:
        if i % 3:
            panel.put(ref, "flickr_" + key, "gallery")
        panel.put(
            screen, "flickr_" + key, "screenshot" if i % 3 else "absent", band=name
        )
    used = {r["source"] for k in ["real", "dev", "test"] for r in read(work / k)}
    free = [
        r
        for r in read(old)[:10000]
        if r["block"] == "fresh" and r["source"] not in used
    ]
    np.random.default_rng(8513).shuffle(free)
    for r in free[:936]:
        panel.put((old / "images" / r["path"]).read_bytes(), r["source"], "gallery")
    assert len({r["rgb"] for r in panel.rows}) == len(panel.rows) == 1096
    panel.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    build(a.work, a.old, a.fetch)
