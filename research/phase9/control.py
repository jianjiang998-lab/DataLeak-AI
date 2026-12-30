"""Replay Phase 8.5 on a new combined-edit set from the same 10k gallery."""

import argparse
from pathlib import Path

from research.phase7.experiment import prepare_features, run
from research.phase85.search import run as retrieve

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    folder = a.work / "test"
    prepare_features(folder, folder, a.old, a.device, False)
    retrieve(a.work, a.old, "test", True, a.device)
    run(folder, folder, a.old, False)
