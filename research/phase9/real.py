"""Use an independent UHDM range and deliberately include competing gallery images."""

import argparse
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import Gallery
from research.phase85.real import extract_ranges
from research.phase85.sources import canonical


def build(work, base):
    data = extract_ranges(
        base / "p85", Path(__file__).with_name("validation.json"), 144
    )
    old = base / "p6"
    past = [
        r
        for tag in (
            "p6",
            "p6/social",
            "p6/holdout",
            "p6/confirm",
            "p65/probe",
            "p65/screens",
            "p7/check",
            "p75/check",
            "p75/blind",
            "p85/dev",
            "p85/test",
            "p85/real",
            "p85/screens",
            "p85/confirm",
        )
        for r in read(base / tag)
    ] + read(work / "test")
    seen = {canonical(r["source"]) for r in past}
    if set(data) & seen:
        raise ValueError("Source overlap")
    pixels = {r["rgb"] for r in past}
    panel = Gallery(work / "validation", 9012)
    for i, (key, images) in enumerate(sorted(data.items())):
        if i % 3:
            panel.put(images["reference"], key, "gallery")
        panel.put(
            images["recapture"],
            key,
            "recapture" if i % 3 else "absent",
            band="recapture",
        )
    assert not pixels.intersection(r["rgb"] for r in panel.rows)
    used = {r["source"] for r in past[10000:] if r["kind"] != "gallery"}
    free = [
        r
        for r in read(old)[:10000]
        if r["block"] == "fresh" and r["source"] not in used
    ]
    np.random.default_rng(9020).shuffle(free)
    for r in free[:904]:
        panel.put((old / "images" / r["path"]).read_bytes(), r["source"], "gallery")
    assert len(panel.rows) == 1144 and len({r["rgb"] for r in panel.rows}) == 1144
    panel.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    build(a.work, a.base)
