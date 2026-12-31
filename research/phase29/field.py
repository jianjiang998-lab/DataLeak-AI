"""Build a fixed-size regression panel without transforming any image."""

import shutil
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import truth


def prepare(base, work):
    original = base / "p17/test"
    rows = read(original)
    rng = np.random.default_rng(290001)
    queries = []
    for scene in ["transfer", "recapture", "screens"]:
        for kind, size in [("present", 100), ("absent", 60)]:
            pool = [
                r
                for r in rows[2000:]
                if r["kind"] == kind
                and (
                    r["band"] == scene or (scene == "screens" and r["band"] == "extra")
                )
            ]
            rng.shuffle(pool)
            assert len(pool) >= size
            queries.extend(pool[:size])
    ids = {r["source"] for r in queries}
    assert len(ids) == 480
    required = [r for r in rows[:2000] if r["source"] in ids]
    distractors = [r for r in rows[:2000] if r["source"] not in ids]
    rng.shuffle(distractors)
    assert len(required) == 300
    selected = sorted(
        required + distractors[:700] + queries,
        key=lambda r: (r["kind"] != "gallery", r["path"]),
    )
    assert len(truth(selected, 1000)) == 300
    dest = work / "test/images"
    dest.mkdir(parents=True, exist_ok=False)
    for split in ["train", "test"]:
        (dest / split).mkdir()
    for row in selected:
        shutil.copyfile(original / "images" / row["path"], dest / row["path"])
    write_csv(dest / "truth.csv", selected)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
