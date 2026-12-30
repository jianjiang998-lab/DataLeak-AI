"""Train a local projection with known crop geometry, without any phase 6 labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataleak.embeddings import encode
from research.phase55.prepare import EDITS, alter


def prepare(old, dest, device):
    files = sorted((old / "augment/images/train").glob("*.jpg"))
    if len(files) != 360:
        raise ValueError("Expected the 360 previous COCO gallery sources")
    dest.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(6001)
    paths = []
    coords = []
    for i, path in enumerate(files):
        with Image.open(path) as f:
            im = ImageOps.exif_transpose(f).convert("RGB")
        paths.append(path)
        points = []
        for j in range(4):
            blob, H = alter(im, EDITS[j], bool((i + j) % 2), rng, training=True)
            out = dest / f"{i:04}_{j}.jpg"
            out.write_bytes(blob)
            paths.append(out)
            # Query grid centres mapped back to the uncropped source.
            a = np.arange(2, 14, 3) + 0.5
            xy = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2) / 16
            uv = (
                np.c_[xy * np.asarray(im.size) - 0.5, np.ones(len(xy))]
                @ np.linalg.inv(H).T
            )
            points.append(((uv[:, :2] / uv[:, 2:] + 0.5) / im.size) * 16 - 0.5)
        coords.append(points)
    np.save(dest / "coords.npy", np.stack(coords))
    sink = np.lib.format.open_memmap(
        dest / "features.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(paths), 16, 16, 384),
    )
    _, meta = encode(paths, "dinov2", device=device, dense_sink=sink)
    sink.flush()
    print(meta, flush=True)


def train(dest):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(6001)
    torch.set_num_threads(2)
    X = np.load(dest / "features.npy", mmap_mode="r").reshape(360, 5, 16, 16, 384)
    pos = np.load(dest / "coords.npy")
    u, v = np.rint(pos).astype(int).transpose(3, 0, 1, 2)
    ids, j, k = np.where((u >= 0) & (u < 16) & (v >= 0) & (v < 16))
    a = torch.tensor(X[ids, 0, v[ids, j, k], u[ids, j, k]], dtype=torch.float32)
    b = torch.tensor(
        X[ids, j + 1, 2 + 3 * (k // 4), 2 + 3 * (k % 4)], dtype=torch.float32
    )
    # Feature statistics are estimated using training sources only.
    split = int((ids < 300).sum())
    mean = torch.cat((a[:split], b[:split])).mean(0)
    scale = torch.cat((a[:split], b[:split])).std(0).clamp_min(0.1)
    a, b = [((z - mean) / scale).clamp(-5, 5) for z in (a, b)]
    net = nn.Sequential(nn.Linear(384, 160), nn.GELU(), nn.Linear(160, 64))
    optim = torch.optim.AdamW(net.parameters(), lr=0.0015)

    def scores(sel):
        f = F.normalize(net(a[sel]), dim=1)
        g = F.normalize(net(b[sel]), dim=1)
        return f @ g.T / 0.085

    metrics = []
    best_score = -1
    first = np.searchsorted(ids, np.arange(361))

    def epoch_indices(start, end):
        # Each batch uses distinct sources, avoiding other positives as negatives.
        indices = torch.as_tensor(first[start:end])
        sizes = torch.as_tensor(np.diff(first)[start:end])
        return indices + (torch.rand(len(indices)) * sizes).long()

    val = [epoch_indices(300, 360) for _ in range(24)]
    for epoch in range(20):
        net.train()
        losses = []
        for step in range(32):
            sel = epoch_indices(0, 300)
            logits = scores(sel)
            loss = (
                F.cross_entropy(logits, torch.arange(300))
                + F.cross_entropy(logits.T, torch.arange(300))
            ) * 0.5
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            accuracy = np.mean(
                [
                    float((scores(sel).argmax(0) == torch.arange(60)).float().mean())
                    for sel in val
                ]
            )
        if accuracy > best_score:
            best_score, best_epoch = accuracy, epoch + 1
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        metrics.append(
            {"epoch": epoch + 1, "loss": float(np.mean(losses)), "dev_top1": accuracy}
        )
        print(metrics[-1], flush=True)
    arrays = {"mean": mean.numpy(), "scale": scale.numpy()}
    arrays.update({k: v.detach().numpy() for k, v in best.items()})
    np.savez_compressed(dest / "local_descriptor.npz", **arrays)
    (dest / "fit.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "train": split,
                "dev": len(ids) - split,
                "history": metrics,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    if not a.cached:
        prepare(a.old, a.dest, a.device)
    train(a.dest)
