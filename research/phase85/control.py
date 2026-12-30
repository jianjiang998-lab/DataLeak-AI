"""Run with v0.8.0 on PYTHONPATH. The gallery features are fixed across cohorts."""

import argparse
from pathlib import Path

from research.phase7.experiment import prepare_features, run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("gallery", type=Path)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    for name in ("dev", "test"):
        root = args.work / name
        prepare_features(root, root, args.gallery, args.device, False)
        run(root, root, args.gallery, False)
