"""Reproduce the old queries with geometric labels, plus a disjoint blinded test."""

import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.phase6.prepare import read
from research.phase20 import prepare as earlier
from research.phase145 import prepare as source

BANDS = {
    "0.10-0.13": (0.001, 0.0013),
    "0.13-0.16": (0.0013, 0.0016),
    "0.16-0.20": (0.0016, 0.002),
}


def inverse_normalized(size, transform):
    # PIL resize is centred on half pixels. Normalized coordinates also survive reshares.
    w, h = size
    frame = np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1.0]])
    return np.linalg.inv(frame) @ np.linalg.inv(transform) @ frame


def geometry(build, work, base):
    original = source.alter
    put = source.Gallery.put
    stack = []
    labels = {}

    def record(im, kind, tiny, rng, **kwargs):
        blob, H = original(
            im, kind, tiny, copy.deepcopy(rng), **kwargs, return_matrix=True
        )
        q, area = original(im, kind, tiny, rng, **kwargs)
        assert blob == q
        stack.append(inverse_normalized(im.size, H).tolist())
        return q, area

    def collect(self, blob, key, kind, *a, **kw):
        if kind != "gallery":
            assert key not in labels
            labels[key] = stack.pop()
        put(self, blob, key, kind, *a, **kw)

    with (
        patch.object(source, "alter", record),
        patch.object(source.Gallery, "put", collect),
    ):
        build(work, base)
    assert not stack
    (work / "geometry.json").write_text(json.dumps(labels))


def fresh(work, base):
    with patch.object(source, "BANDS", BANDS):
        source.make(
            work,
            base,
            seed=21047,
            texture=0,
            flowers=240,
            n=800,
            extra=(
                "p145/test",
                "p15/test",
                "p155/test",
                "p165/test",
                "p18/panel/test",
                "p20/test",
            ),
        )


def run(work, base):
    geometry(earlier.build, work / "historical", base)
    assert read(work / "historical/test") == read(base / "p20/test")
    geometry(fresh, work, base)
    ids = {r["source"] for r in read(work / "test")[800:]}
    assert len(ids) == 480 and not ids & {
        r["source"] for r in read(base / "p20/test")[800:]
    }


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
