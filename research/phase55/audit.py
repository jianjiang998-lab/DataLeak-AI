"""Check decoded original pixels against earlier training and evaluation pools."""

import argparse
import csv
import json
from pathlib import Path

from research.phase5.check_sources import originals


def audit(p4, p45, old, root):
    seen = set(originals(p4)) | set(originals(p45))
    for group in ["coco", "flowers", "textures", "confirm/flowers", "confirm/textures"]:
        seen.update(originals(old / group))
    counts = {"prior": len(seen)}
    for group in ["flowers", "textures", "pets", "field", "mixed"]:
        folder = root / group
        ids = list(originals(folder))
        with (folder / "images/truth.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = {r["rgb"] for r in rows if r["kind"] in ("gallery", "negative")}
        if set(ids) != expected or len(ids) != len(set(ids)) or set(ids) & seen:
            raise ValueError((group, len(ids), len(set(ids)), len(set(ids) & seen)))
        seen.update(ids)
        counts[group] = len(ids)
    (root / "audit.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("p4", "p45", "old", "root"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    audit(a.p4, a.p45, a.old, a.root)
