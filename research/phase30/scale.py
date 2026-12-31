"""Reproducible I/O and exact-match scale check with distinct tiny PNGs."""

import json
import sys
from pathlib import Path

from PIL import Image


def create(root):
    root.mkdir(parents=True, exist_ok=False)
    for i in range(100000):
        split = "train" if i < 80000 else "val" if i < 90000 else "test"
        dest = root / split / str(i // 1000)
        if i % 1000 == 0:
            dest.mkdir(parents=True)
        value = (
            i - 80000
            if 80000 <= i < 80025
            else i - 90000 + 25
            if 90000 <= i < 90075
            else i
        )
        color = tuple(value.to_bytes(3, "big"))
        Image.new("RGB", (16, 16), color).save(dest / f"{i:05d}.png", compress_level=1)


def verify(report):
    data = json.loads((report / "findings.json").read_text())
    assert len(data["images"]) == 100000 and not data["skipped"]
    assert data["settings"]["encoder"] == "exact"
    assert len(data["pairs"]) == 100

    def index(i):
        return int(Path(data["images"][i]["path"]).stem)

    actual = {
        (index(p["a"]), index(p["b"])) for p in data["pairs"] if p["kind"] == "exact"
    }
    assert actual == {(i, 80000 + i if i < 25 else 90000 + i - 25) for i in range(100)}
    print("100,000 files and all 100 exact matches verified")


if __name__ == "__main__":
    {"create": create, "verify": verify}[sys.argv[1]](Path(sys.argv[2]))
