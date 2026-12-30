"""New crop queries and a held-out screenshot panel with absent sources."""

import argparse
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import EDITS, Gallery, alter, decode

ACCOUNTS = ("nasahqphoto", "europeanspaceagency")


def prepare(root, old, pets):
    rows = read(old)
    previous = {r["source"] for r in rows[10000:]}
    fresh = [
        r for r in rows[:10000] if r["block"] == "fresh" and r["source"] not in previous
    ]
    rng = np.random.default_rng(6502)
    rng.shuffle(fresh)
    probe = Gallery(root / "probe", 6503)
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
        probe.put(
            query,
            r["source"],
            kind,
            fraction * area,
            ["0.8-2", "2-5", "5-10"][i // 200],
        )
    used = {r["rgb"] for r in rows}
    keys = {r["source"] for r in rows}
    for r in read(pets):
        if r["kind"] == "gallery" and r["source"] not in keys and r["rgb"] not in used:
            probe.put(
                (pets / "images" / r["path"]).read_bytes(), r["source"], "negative"
            )
            if len(probe.rows) == 680:
                break
    assert len(probe.rows) == 680
    probe.save()
    panel = Gallery(root / "screens", 6504)
    for name in ACCOUNTS:
        files = sorted((root / name).glob("*.json"))
        assert len(files) == 16
        for i, file in enumerate(files):
            key = file.stem
            if i % 4:
                panel.put(file.with_suffix(".jpg").read_bytes(), key, "gallery")
            panel.put(
                file.with_name(key + "-screen.jpg").read_bytes(),
                key,
                "screenshot" if i % 4 else "absent",
                band=name,
            )
    for i, r in enumerate(fresh[600:1288]):
        panel.put(
            (old / "images" / r["path"]).read_bytes(),
            r["source"],
            "gallery" if i < 576 else "negative",
        )
    assert len({r["rgb"] for r in panel.rows}) == len(panel.rows)
    panel.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "old", "pets"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prepare(args.root, args.old, args.pets)
