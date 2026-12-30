import argparse
import json
from pathlib import Path

from .prepare import read


def audit(root, old):
    main = read(root)
    training = {r["rgb"] for r in read(old / "augment")}
    assert not training.intersection(r["rgb"] for r in main)
    assert len({r["rgb"] for r in main}) == len(main)
    previous = {r["rgb"] for r in main if r["block"] != "fresh"} | training
    summary = {
        "gallery": sum(r["kind"] == "gallery" for r in main),
        "unique": len(main),
    }
    for group in ("social", "confirm", "holdout"):
        rows = read(root / group)
        mapping = {}
        for r in rows:
            if mapping.setdefault(r["rgb"], r["source"]) != r["source"]:
                raise ValueError("Source repeated under a second label")
        if previous.intersection(mapping):
            raise ValueError("Unexpected shared image")
        previous.update(mapping)
        summary[group] = {
            "relations": sum(r["kind"] == "shared" for r in rows),
            "identical_pixels": len(rows) - len(mapping),
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.old), indent=2))
