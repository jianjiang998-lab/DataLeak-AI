"""Check normalized source IDs across historical and new queries, including absent sources."""

import argparse
from pathlib import Path

from research.phase6.prepare import read


def canonical(name):
    return name.removeprefix("FB_").removeprefix("flickr_").removesuffix("_gt")


def validate(base, work):
    history = (
        "p6",
        "p6/social",
        "p6/confirm",
        "p6/holdout",
        "p65/probe",
        "p65/screens",
        "p7/check",
        "p75/check",
        "p75/blind",
    )
    seen = {
        canonical(r["source"])
        for tag in history
        for r in read(base / tag)
        if r["kind"] != "gallery"
    }
    for tag, total in (
        ("dev", 624),
        ("test", 624),
        ("real", 288),
        ("screens", 96),
        ("confirm", 216),
    ):
        rows = [r for r in read(work / tag) if r["kind"] != "gallery"]
        ids = {canonical(r["source"]) for r in rows}
        if len(rows) != total or len(ids) != total or ids & seen:
            raise ValueError(f"Duplicate or unexpected query in {tag}")
        print(tag, len(ids))
        seen.update(ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    validate(args.base, args.work)
