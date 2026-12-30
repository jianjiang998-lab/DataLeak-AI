"""Obtain historical photometric evidence for second-stage calibration."""

import argparse
import json
from pathlib import Path

import cv2

from dataleak import micro
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase65.evaluate import truth


def run(base, work):
    cv2.setNumThreads(1)
    old = base / "p6"
    for split, folder in [
        ("train", base / "p85/dev"),
        ("stress", base / "p9/test"),
        ("validation", base / "p85/test"),
    ]:
        files = paths(old)[:10000] + paths(folder)
        labels = truth(read(old)[:10000] + read(folder), 10000)
        hits = []
        for name in ["align", "micro", "chroma"]:
            p = folder / (name + ".json")
            if name == "chroma" and split == "train":
                p = base / "p9/dev/chroma.json"
            if not p.exists():
                continue
            rows = json.loads(p.read_text())
            for r, s in micro.check(files, rows, set()):
                hits.append(
                    {
                        "row": r,
                        "stats": s,
                        "truth": int((r["g"], r["q"]) in labels),
                        "channel": name,
                    }
                )
        print(split, len(hits), sum(x["truth"] for x in hits), flush=True)
        (work / (split + ".json")).write_text(json.dumps(hits))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    run(a.base, a.work)
