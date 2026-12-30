"""Compare the two complete CLI reports against the Phase 9 replay."""

import argparse
from pathlib import Path

from research.phase85.reconcile import compare

from .evaluate import OUT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    args = p.parse_args()
    compare(
        args.work,
        args.old,
        OUT,
        [("micro", "full85", "full85.log"), ("robust", "full90", "full90.log")],
    )
