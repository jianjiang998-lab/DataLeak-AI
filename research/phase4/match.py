"""SIFT ratio matching or the official LightGlue SIFT checkpoint on identical inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataleak.embeddings import sha256
from dataleak.geometry import check_geometry, ratio_pairs, sample_pairs

HASH = "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0"


def lightglue(samples, device, batch=12):
    import torch
    from lightglue import LightGlue

    ckpt = Path(torch.hub.get_dir()) / "checkpoints/sift_lightglue_v0-1_arxiv.pth"
    if not ckpt.is_file() or sha256(ckpt) != HASH:
        raise ValueError(
            "Missing or incorrect SIFT LightGlue checkpoint. See research/PHASE4.md."
        )
    model = (
        LightGlue(
            features="sift", flash=False, depth_confidence=-1, width_confidence=-1
        )
        .eval()
        .to(device)
    )

    def pack(rows):
        v = torch.from_numpy(np.stack(rows)).to(device)
        return {
            "keypoints": v[:, :, :2],
            "image_size": v[:, 0, 4:6],
            "scales": v[:, :, 2],
            "oris": v[:, :, 3],
            "descriptors": v[:, :, 6:],
        }

    groups = defaultdict(list)
    for a, b, info in samples:
        if min(len(a), len(b)) < 8:
            yield {**info, **check_geometry(a, b, [])}
        else:
            groups[len(a), len(b)].append((a, b, info))
    done = 0
    for key, group in sorted(groups.items(), key=lambda x: -len(x[1])):
        for start in range(0, len(group), batch):
            chunk = group[start : start + batch]
            x, y, _ = zip(*chunk, strict=True)
            with torch.inference_mode():
                matches = (
                    model({"image0": pack(x), "image1": pack(y)})["matches0"]
                    .cpu()
                    .numpy()
                )
            for (a, b, info), ids in zip(chunk, matches, strict=True):
                ok = np.flatnonzero(ids >= 0)
                indices = np.column_stack((ok, ids[ok]))
                yield {**info, **check_geometry(a, b, indices)}
            done += len(chunk)
            if done // 1000 != (done - len(chunk)) // 1000:
                print("LightGlue", done, key, flush=True)


def run(kp, mode, device):
    t = perf_counter()
    cv2.setNumThreads(1)
    paths = np.load(kp / "paths.npy")
    n = sum(x.startswith("train/") for x in paths)
    data = np.load(kp / "points.npy", mmap_mode="r")
    pairs = json.loads((kp / "pairs.json").read_text())
    samples = sample_pairs(data, pairs, n, len(paths))
    if mode == "sift":
        rows = [
            {**meta, **check_geometry(a, b, ratio_pairs(a, b))}
            for a, b, meta in samples
        ]
    else:
        rows = list(lightglue(samples, device))
    assert len(rows) == len(pairs)
    elapsed = round(perf_counter() - t, 3)
    (kp / f"{mode}.json").write_text(json.dumps({"seconds": elapsed, "rows": rows}))
    print(mode, len(rows), elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kp", type=Path)
    p.add_argument("mode", choices=["sift", "lightglue"])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    run(args.kp, args.mode, args.device)
