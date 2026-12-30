"""Train a small pair scorer on out-of-gallery negatives and confusable candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.phase10.ranking import extract


def train(base, out):
    torch.set_num_threads(2)
    rows, targets, pairs, x = extract(base, "dev")
    ids = pairs[:, 1]
    positives = targets[ids] == pairs[:, 0]

    def fit(mask):
        torch.manual_seed(11021)
        mu = x[mask].mean(0)
        scale = np.maximum(x[mask].std(0), 1.0e-3)
        features = torch.tensor(np.clip((x - mu) / scale, -6, 6), dtype=torch.float32)
        labels = torch.tensor(positives, dtype=torch.float32)
        model = nn.Sequential(
            nn.Linear(31, 32), nn.ReLU(), nn.Linear(32, 12), nn.ReLU(), nn.Linear(12, 1)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
        idx = torch.tensor(np.where(mask)[0])
        for epoch in range(16):
            for batch in idx[torch.randperm(len(idx))].split(1024):
                logits = model(features[batch]).flatten()
                loss = F.binary_cross_entropy_with_logits(
                    logits, labels[batch], pos_weight=torch.tensor(6.0)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        values = model(features).detach().flatten().numpy()
        weights = {
            "mean": mu.tolist(),
            "scale": scale.tolist(),
            "layers": [
                [l.weight.detach().numpy().T.tolist(), l.bias.detach().tolist()]
                for l in model
                if isinstance(l, nn.Linear)
            ],
        }
        return values, weights

    from sklearn.model_selection import StratifiedKFold

    from research.phase10.ranking import fit as linear

    groups = [
        r["kind"] + r["band"] + str(t >= 0) for r, t in zip(rows, targets, strict=True)
    ]
    values = np.zeros(len(x))
    projection = np.zeros(len(x))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=10501).split(
        targets, groups
    ):
        mask = np.isin(ids, a)
        values[~mask] = fit(mask)[0][~mask]
        w = linear(x[mask, :28], positives[mask])
        projection[~mask] = x[~mask, :28] @ w["weight"] + w["bias"]
    metrics = {}
    offsets = np.searchsorted(ids, np.arange(len(rows) + 1))
    for name, s in [
        ("linear", projection),
        ("mlp", values),
        ("both", values + projection),
    ]:
        ranks = []
        for j in np.where(targets >= 0)[0]:
            a, b = offsets[j : j + 2]
            order = np.argsort(-s[a:b], kind="stable")
            pos = np.flatnonzero(positives[a:b][order])
            ranks.append(int(pos[0]) + 1 if len(pos) else 999)
        metrics[name] = [int((np.array(ranks) <= k).sum()) for k in (1, 4, 8, 12, 20)]
    print(metrics, flush=True)
    net = fit(np.ones(len(x), dtype=bool))[1]
    frozen = json.loads(
        (Path(__file__).resolve().parents[1] / "results/phase10/rank.json").read_text()
    )
    (out / "joint.json").write_text(
        json.dumps(
            {"network": net, "scores": frozen["models"]["scores"]},
            separators=(",", ":"),
        )
        + "\n"
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "pairs": len(ids),
                "positive": int(positives.sum()),
                "queries": len(rows),
                "k": [1, 4, 8, 12, 20],
                "folds": metrics,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    train(args.base, args.out)
