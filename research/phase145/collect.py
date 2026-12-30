"""Save unlabeled features for development and held-out replay."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from dataleak import agreement, footprint, priority, verifier
from research.phase6.dino import paths


def inputs(base, work, name):
    if name in ("dev", "ref"):
        root = base / "p13" if name == "dev" else work
        records = json.loads((work / (name + ".json")).read_text())["checks"]
    else:
        root = base / name
        records = json.loads((root / "checked.json").read_text())
    return root, [(p["row"], p["stats"]) for p in records]


def collect(work, name):
    cv2.setNumThreads(1)
    root, records = inputs(work.parent, work, name)
    files = paths(root / "test")
    local = footprint.batch(files, records)
    z = agreement.logits(files, records)
    w = verifier.logits(records)
    margins = priority.score([s for r, s in records], priority.model())
    np.savez(
        work / (name + ".npz"), local=local, agreement=z, verifier=w, margin=margins
    )
    print(name, local.shape, flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        collect(Path(sys.argv[1]), name)
