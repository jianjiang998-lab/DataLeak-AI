"""Run the locked v0.7 candidate and verification procedures on both open panels."""

import argparse
from pathlib import Path

from research.phase7.experiment import prepare_features, run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    for key in ("check", "blind"):
        root = args.work / key
        prepare_features(root, root, args.old, args.device, False)
        run(root, root, args.old, False)
