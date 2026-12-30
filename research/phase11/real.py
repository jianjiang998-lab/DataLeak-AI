"""New UHDM references plus transfers of known scenes and verified signed-out screenshots."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase55.prepare import Gallery, decode
from research.phase85.real import extract_ranges
from research.phase85.screens import verify
from research.phase85.sources import canonical


def history(base):
    return [
        r
        for t in (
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
            "p9/test",
            "p9/validation",
        )
        for r in read(base / t)
    ]


def complete(work, base, panel, past, seed):
    used = {
        r["source"]
        for r in past[10000:] + read(work / "test")
        if r["kind"] != "gallery"
    }
    free = [
        r for r in past[:10000] if r["block"] == "fresh" and r["source"] not in used
    ]
    np.random.default_rng(seed).shuffle(free)
    for r in free[: 1000 - sum(r["kind"] == "gallery" for r in panel.rows)]:
        panel.put((base / "p6/images" / r["path"]).read_bytes(), r["source"], "gallery")
    pixels = {}
    for r in panel.rows:
        if pixels.setdefault(r["rgb"], r["source"]) != r["source"]:
            raise ValueError(r["source"])
    print("same RGB", len(panel.rows) - len(pixels), flush=True)
    assert sum(r["kind"] == "gallery" for r in panel.rows) == 1000
    panel.save()


def build(work, base):
    past = history(base)
    seen = {canonical(r["source"]) for r in past}
    old = {r["rgb"] for r in past}
    panel = Gallery(work / "field", 11001)
    keys = set()
    for platform, count in [("TW", 192), ("FL", 192), ("UHDM", 72)]:
        dataset = extract_ranges(
            work, Path(__file__).with_name(platform.lower() + ".json"), count, platform
        )
        kind = "recapture" if platform == "UHDM" else "shared"
        duplicates = 0
        for i, (key, images) in enumerate(sorted(dataset.items())):
            stem = key.removeprefix(platform + "_")
            if stem in keys:
                raise ValueError("Repeated scene")
            keys.add(stem)
            duplicates += int(stem in seen)
            if i % 3:
                panel.put(images["reference"], key, "gallery")
            panel.put(images[kind], key, kind if i % 3 else "absent", band=platform)
        if platform == "UHDM":
            assert not duplicates
        print(platform, len(dataset), duplicates, "known scene ids", flush=True)
    print("existing RGB", sum(r["rgb"] in old for r in panel.rows), flush=True)
    complete(work, base, panel, past, 11012)


def screens(work, base, fetch):
    past = history(base)
    keys = {canonical(r["source"]) for r in past}
    panel = Gallery(work / "screens", 11002)
    for account, block in json.loads(
        Path(__file__).with_name("posts.json").read_text()
    ).items():
        folder = work / "screen" / account
        if fetch:
            from research.phase55.capture import capture

            capture(
                folder,
                block["ids"],
                dict(zip(["width", "height"], block["size"], strict=True)),
                f"https://www.flickr.com/photos/{account}/",
            )
        for i, key in enumerate(block["ids"]):
            if key in keys:
                raise ValueError("Repeated post")
            keys.add(key)
            meta = json.loads((folder / (key + ".json")).read_text())
            ref = (folder / (key + ".jpg")).read_bytes()
            shot = (folder / (key + "-screen.jpg")).read_bytes()
            assert (
                list(decode(shot).size) == block["size"]
                and "/" + key + "_" in meta["image"]
            )
            assert verify(decode(ref), decode(shot), meta["box"]) > 0.90
            if i % 3:
                panel.put(ref, "flickr_" + key, "gallery")
            panel.put(
                shot, "flickr_" + key, "screenshot" if i % 3 else "absent", band=account
            )
    assert not {r["rgb"] for r in panel.rows} & {r["rgb"] for r in past}
    complete(work, base, panel, past + read(work / "field"), 11013)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--screens", action="store_true")
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.screens:
        screens(a.work, a.base, a.fetch)
    else:
        build(a.work, a.base)
