"""Compare the crop-specific DINOv2 projection to the existing descriptor at equal K."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from dataleak.retrieval import top

from .token import network


@torch.inference_mode()
def rank(base, work, device):
    model = network()
    with np.load(work / "token/token.npz", allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()})
        mean, scale = [torch.tensor(z[k], device=device) for k in ["mean", "scale"]]
    model.eval().to(device)
    dtype = torch.float32 if device == "cpu" else torch.float16

    def descriptors(a):
        x = torch.tensor(a, dtype=torch.float32, device=device)
        return normalize(model(((x - mean) / scale).clamp(-5, 5)), dim=-1).to(dtype)

    gallery = np.load(base / "p6/dense.npy", mmap_mode="r")[:10000]
    for split in ("dev", "test"):
        root = work / split
        q = np.load(root / "dense.npy", mmap_mode="r")
        target = descriptors(q[:, 3:13, 3:13].mean((1, 2), dtype=np.float32))
        scores = np.empty((len(gallery), len(q)), np.float32)
        for start in range(0, len(gallery), 64):
            feat = descriptors(gallery[start : start + 64]).view(-1, 64)
            block = (target @ feat.T).view(len(q), -1, 256).amax(-1)
            scores[start : start + 64] = block.T.float().cpu().numpy()
        np.save(root / "projected.npy", top(scores, 32))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    rank(a.base, a.work, a.device)
