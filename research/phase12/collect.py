import json
import sys
from pathlib import Path

import cv2
import numpy as np

from dataleak.evidence import batch
from research.phase6.dino import paths

if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path(sys.argv[1])
    records = json.loads((root / "checked.json").read_text())
    f = batch(paths(root / "test"), [x["row"] for x in records])
    print(f.shape, np.isfinite(f).all())
    np.save(root / "evidence.npy", f)
