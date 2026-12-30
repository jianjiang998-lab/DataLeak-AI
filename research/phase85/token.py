"""Test a scale-specific DINOv2 projection trained with local and image-level losses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataleak.embeddings import encode
from research.phase55.prepare import EDITS, alter, decode

from .prepare import BANDS


def prepare(base, work, device):
    target = work / "token"
    target.mkdir(exist_ok=True)
    rng = np.random.default_rng(8519)
    src = sorted((base / "p5/augment/images/train").glob("*.jpg"))
    paths = []
    coords = []
    for i, file in enumerate(src):
        image = decode(file.read_bytes())
        for j in range(8):
            blob, H = alter(
                image,
                EDITS[j % 4],
                True,
                rng,
                area_range=list(BANDS.values())[(i + j) % 3],
                return_matrix=True,
            )
            p = target / f"{i:04}_{j}.jpg"
            p.write_bytes(blob)
            paths.append(p)
            centre = np.array([*(np.array(image.size) * 0.5 - 0.5), 1.0])
            uv = np.linalg.solve(H, centre)
            coords.append(((uv[:2] / uv[2] + 0.5) / image.size) * 2 - 1)
    np.save(target / "xy.npy", np.array(coords))
    sink = np.lib.format.open_memmap(
        target / "query.npy",
        mode="w+",
        shape=(len(paths), 16, 16, 384),
        dtype=np.float16,
    )
    _, meta = encode(paths, "dinov2", device=device, dense_sink=sink)
    sink.flush()
    print(meta, flush=True)


def network():
    return nn.Sequential(nn.Linear(384, 160), nn.GELU(), nn.Linear(160, 64))


def train(base, work):
    folder = work / "token"
    torch.set_num_threads(2)
    torch.manual_seed(8506)
    gallery = torch.tensor(
        np.load(base / "p6/train/features.npy", mmap_mode="r")[::5], dtype=torch.float32
    )
    xy = torch.tensor(
        np.load(folder / "xy.npy").reshape(360, 8, 1, 2), dtype=torch.float32
    )
    target = (
        F.grid_sample(
            gallery.movedim(3, 1), xy, padding_mode="border", align_corners=False
        )
        .squeeze(-1)
        .transpose(1, 2)
    )
    query = torch.from_numpy(
        np.load(folder / "query.npy", mmap_mode="r")[:, 3:13, 3:13]
        .mean((1, 2), dtype=np.float32)
        .reshape(360, 8, 384)
    )
    anchors = target[:300].reshape(-1, 384)
    probes = query[:300].reshape(-1, 384)
    mean = torch.cat([anchors, probes]).mean(0)
    scale = torch.cat([anchors, probes]).std(0).clamp_min(0.1)
    gallery, target, query = [
        ((x - mean) / scale).clamp(-5, 5) for x in [gallery, target, query]
    ]
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)

    def project(x):
        return F.normalize(model(x), dim=-1)

    def test():
        with torch.no_grad():
            a = project(gallery[300:]).reshape(60 * 256, 64)
            q = project(query[300:]).reshape(-1, 64)
            rankings = (q @ a.T).view(480, 60, 256).amax(-1).topk(8).indices
            return [
                round(
                    float(
                        (
                            rankings[:, :k]
                            == torch.arange(60).repeat_interleave(8)[:, None]
                        )
                        .any(1)
                        .float()
                        .mean()
                    ),
                    6,
                )
                for k in (1, 8)
            ]

    logs = []
    best = -1
    ids = torch.arange(300)
    for epoch in range(16):
        losses = []
        for _ in range(28):
            j = torch.randint(8, (300,))
            a = project(target[ids, j])
            q = project(query[ids, j])
            z = (a @ q.T) / 0.065
            # Additional local distractors from each source. Same-source windows are masked.
            candidates = gallery[:300].view(300, 256, 384)[
                ids, torch.randint(256, (300,))
            ]
            distractor = project(candidates) @ q.T / 0.065
            distractor = distractor.masked_fill(torch.eye(300, dtype=torch.bool), -1e4)
            loss = 0.5 * (
                F.cross_entropy(z, ids)
                + F.cross_entropy(torch.cat([z, distractor]).T, ids)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        acc = test()
        logs.append(
            {
                "epoch": epoch + 1,
                "loss": round(float(np.mean(losses)), 6),
                "top1": acc[0],
                "top8": acc[1],
            }
        )
        print(logs[-1], flush=True)
        if acc[1] > best:
            best = acc[1]
            selected = epoch + 1
            np.savez_compressed(
                folder / "token.npz",
                mean=mean.numpy(),
                scale=scale.numpy(),
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
    (folder / "fit.json").write_text(
        json.dumps({"selected": selected, "history": logs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    prepare(a.base, a.work, a.device)
    train(a.base, a.work)
