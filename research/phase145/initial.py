"""Recompute first tiny proposals, including those skipped after another early hit."""

import json
import sys
from pathlib import Path

from PIL import Image

from dataleak import tiles, tiny
from research.phase6.dino import paths


def rebuild(work, name, device="mps"):
    n = 1000 if name == "dev" else 1600
    root = (work.parent / "p13" if name == "dev" else work) / "test"
    files = paths(root)
    rgb = tiles.load_images(files)
    ratios = []
    for f in files[n:]:
        with Image.open(f) as im:
            ratios.append(im.width / im.height)
    small = tiny.search(rgb, n, ratios, device)
    data = json.loads((work / (name + ".json")).read_text())
    first = {(i, j) for i, j, *_ in data["windows"][0]}
    assert first <= small.keys()
    print(name, len(first), len(small), flush=True)
    (work / (name + "-initial.json")).write_text(json.dumps(sorted(small)))


if __name__ == "__main__":
    for name in ["dev", "ref"]:
        rebuild(Path(sys.argv[1]), name)
