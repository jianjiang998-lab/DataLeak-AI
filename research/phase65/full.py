"""Stage separate copies for the independent, end-to-end CLI run."""

import argparse
import shutil
from pathlib import Path


def stage(probe, old, folder):
    for split, source in (("train", old), ("test", probe)):
        shutil.copytree(source / "images" / split, folder / split)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("probe", "old", "folder"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    stage(args.probe, args.old, args.folder)
