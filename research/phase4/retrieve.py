"""Create one shortlist for both matchers. No access to truth.csv."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz, save_npz

from dataleak.geometry import shortlist, visual_words


def retrieve(kp, base, device):
    paths = np.load(kp / "paths.npy")
    n = sum(x.startswith("train/") for x in paths)
    if not (kp / "words.npz").exists():
        data = np.load(kp / "points.npy", mmap_mode="r")
        t = perf_counter()
        words = visual_words(data, n, device)
        save_npz(kp / "words.npz", words)
        (kp / "words_s.txt").write_text(str(perf_counter() - t))
        print(words.shape, perf_counter() - t, flush=True)
    if base:
        assert np.array_equal(paths, np.load(base / "paths.npy"))
        words = load_npz(kp / "words.npz")
        dino = np.load(base / "dinov2.npy")
        t = perf_counter()
        pairs = shortlist(words, n, dino)
        (kp / "shortlist_s.txt").write_text(str(perf_counter() - t))
        (kp / "pairs.json").write_text(json.dumps(pairs))
        print("candidates", len(pairs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kp", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    retrieve(args.kp, args.base, args.device)
