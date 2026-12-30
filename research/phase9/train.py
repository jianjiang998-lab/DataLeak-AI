"""Contrastive training on local crops of independent COCO images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from dataleak.chroma import network, normalize_rgb


def generate(folder, work):
    paths = sorted((folder / "augment/images/train").glob("*.jpg"))
    if len(paths) != 360:
        raise ValueError("Unexpected number of sources")
    rng = np.random.default_rng(9001)
    pairs = np.empty((360, 320, 2, 16, 3), np.float32)
    uv = np.stack(
        np.meshgrid((np.arange(24) + 0.5) / 24 - 0.5, (np.arange(24) + 0.5) / 24 - 0.5),
        axis=-1,
    )
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            image = np.asarray(
                ImageOps.exif_transpose(im)
                .convert("RGB")
                .resize((384, 384), Image.Resampling.LANCZOS)
            )
        size = rng.uniform(18, 74, (320, 1, 1, 1))
        centre = rng.uniform(0.5, 383.5, (320, 1, 1, 2))
        angle = rng.uniform(-0.22, 0.22, (320, 1, 1, 1))
        mat = np.concatenate(
            [np.cos(angle), np.sin(angle), -np.sin(angle), np.cos(angle)], -1
        ).reshape(320, 2, 2)
        mat = mat * rng.uniform(0.85, 1.16, (320, 1, 2)) + rng.normal(
            0, 0.066, (320, 2, 2)
        )
        aug = (uv.reshape(1, 576, 2) @ mat).reshape(320, 24, 24, 2) + rng.uniform(
            -0.115, 0.115, (320, 1, 1, 2)
        )
        aug /= 1 + (uv * rng.uniform(-0.14, 0.14, (320, 1, 1, 2))).sum(
            -1, keepdims=True
        )
        for j, grid in enumerate([uv, aug]):
            coords = (centre + size * grid).reshape(-1, 24, 2).astype(np.float32)
            patch = cv2.remap(
                image, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            pairs[i, :, j] = cv2.resize(
                patch, (4, 4 * 320), interpolation=cv2.INTER_AREA
            ).reshape(320, 16, 3)
        pairs[i, :, 1] = np.clip(
            pairs[i, :, 1] * rng.uniform(0.72, 1.28, (320, 1, 3))
            + rng.uniform(-10, 10, (320, 1, 1))
            + rng.normal(0, 2, (320, 16, 3)),
            0,
            255,
        )
    np.save(work / "patches.npy", pairs)


def train(work):
    torch.manual_seed(9001)
    torch.set_num_threads(2)
    x = normalize_rgb(torch.from_numpy(np.load(work / "patches.npy")))
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)

    def forward(x):
        return F.normalize(net(x), dim=-1)

    val = x[300:].flatten(0, 1)
    ids = torch.randperm(len(val))[:1600]

    def metrics(desc):
        pred = torch.cat(
            [(q @ desc[:, 0].T).topk(8, dim=1).indices for q in desc[ids, 1].split(128)]
        )
        return [
            round(float((pred[:, :k] == ids[:, None]).any(1).float().mean()), 6)
            for k in (1, 8)
        ]

    raw = metrics(val)
    print("raw", raw, flush=True)
    log = []
    best = -1
    for epoch in range(30):
        losses = []
        for _ in range(64):
            # One positive per source. Other sources and their hardest views are negatives.
            a, b = forward(
                x[torch.arange(300), torch.randint(x.shape[1], (300,))]
            ).unbind(1)
            # Mine the most similar wrong source in each direction for a margin loss.
            logits = a @ b.T / 0.043
            y = torch.arange(300)
            loss = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
            wrong = logits.masked_fill(torch.eye(300, dtype=torch.bool), -1e4)
            neg = torch.maximum(wrong.max(0).values, wrong.max(1).values)
            loss = loss + 0.18 * F.relu(neg - logits.diagonal() + 1.25).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            top1, top8 = metrics(forward(val))
        log.append(
            {
                "epoch": epoch + 1,
                "loss": round(float(np.mean(losses)), 6),
                "top1": top1,
                "top8": top8,
            }
        )
        print(log[-1], flush=True)
        if top8 > best:
            best = top8
            chosen = epoch + 1
            np.savez_compressed(
                work / "chroma.npz",
                **{k: v.detach().numpy() for k, v in net.state_dict().items()},
            )
    (work / "fit.json").write_text(
        json.dumps(
            {
                "train": 96000,
                "validation": len(val),
                "queries": len(ids),
                "raw": raw,
                "selected": chosen,
                "history": log,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    generate(args.source, args.work)
    train(args.work)
