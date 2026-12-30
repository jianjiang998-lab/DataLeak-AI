"""Audit exact source reuse across the development pool and all tests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps


def originals(path):
    with (path / "images/truth.csv").open() as f:
        for r in csv.DictReader(f):
            if r["kind"] not in ("gallery", "negative"):
                continue
            with Image.open(path / "images" / r["path"]) as im:
                yield hashlib.sha256(
                    ImageOps.exif_transpose(im).convert("RGB").tobytes()
                ).hexdigest()


def check(p4, p45, root, confirm=False):
    prior = set(originals(p4)) | set(originals(p45))
    assert set(originals(root / "augment")) <= prior
    result = {"development_unique_rgb": len(prior)}
    for name in ("coco", "flowers", "textures"):
        keys = set(originals(root / name))
        if len(keys) != 500 or keys & prior:
            raise ValueError("Duplicate source in " + name)
        prior.update(keys)
        result[name] = len(keys)
    if confirm:
        for name in ("flowers", "textures"):
            keys = set(originals(root / "confirm" / name))
            if len(keys) != 500 or keys & prior:
                raise ValueError("Repeated confirmation sources")
            prior.update(keys)
            result["confirm_" + name] = len(keys)
    (root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("p4", "p45", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    check(a.p4, a.p45, a.root, a.confirm)
