"""Independent screenshot confirmation on posts never used in Phase 11."""

import argparse
import functools
import json
import operator
from pathlib import Path

from research.phase11.real import (
    Gallery,
    canonical,
    complete,
    decode,
    history,
    read,
    verify,
)


def build(work, base, fetch=False):
    past = history(base) + functools.reduce(
        operator.iadd,
        [read(base / "p11" / name) for name in ("screens", "field", "test")],
        [],
    )
    keys = {canonical(r["source"]) for r in past}
    pixels = {r["rgb"] for r in past}
    panel = Gallery(work / "screens", 11502)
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
            assert key not in keys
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
    assert len(panel.rows) == 105
    assert not {r["rgb"] for r in panel.rows} & pixels
    complete(work, base, panel, past, 11513)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    build(a.work, a.base, a.fetch)
