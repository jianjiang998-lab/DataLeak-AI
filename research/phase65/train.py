import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from dataleak.budget import BRANCHES, features, order, predict, summaries
from research.phase6.prepare import read


def load(root):
    z = np.load(root / "neighbors.npz")
    return {k: (z[k], z[k + "_scores"]) for k in BRANCHES}


def cache(old, root, device):
    arrays = {
        k: np.load(old / (k + ".npy"), mmap_mode="r") for k in ("dense", "global")
    }
    tile = np.load(old / "tiles/tiles.npz")["scores"]
    result = summaries(arrays, 10000, device, tile)
    np.savez(
        root / "neighbors.npz",
        **{k: v[0] for k, v in result.items()},
        **{k + "_scores": v[1] for k, v in result.items()},
    )


def train(old, root):
    rows = read(old)
    source = [r["source"] for r in rows]
    pool = load(root)
    pairs, x = features(pool)
    target = np.array([source[i] == source[10000 + j] for i, j in pairs])
    train = np.array([rows[10000 + j]["block"] in ("mixed", "field") for i, j in pairs])
    scaler = StandardScaler().fit(x[train])
    net = MLPClassifier(
        hidden_layer_sizes=(32, 12),
        alpha=0.015,
        random_state=6501,
        max_iter=48,
        batch_size=1024,
        tol=0.0002,
    )
    net.fit(scaler.transform(x[train]).astype(float), target[train])
    data = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "layers": [
            (a.tolist(), b.tolist())
            for a, b in zip(net.coefs_, net.intercepts_, strict=True)
        ],
    }
    np.testing.assert_allclose(
        predict(x[::47], data),
        net.predict_proba(scaler.transform(x[::47]).astype(float))[:, 1],
        atol=1e-5,
    )
    (root / "ranker.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print("trained", int(train.sum()), int(target[train].sum()), net.n_iter_)
    lookup = {k: i for i, k in enumerate(source[:10000])}
    for group in ["mixed", "field", "fresh"]:
        sums = np.zeros((9, 2), int)
        for q, idx, p in order(pool, data):
            if rows[10000 + q]["block"] != group:
                continue
            ref = lookup.get(source[10000 + q], -1)
            for i, k in enumerate(
                [
                    1,
                    2,
                    4,
                    6,
                    8,
                    12,
                    16,
                    max(2, min(16, int((p > 0.01).sum()))),
                    max(3, min(16, int((p > 0.002).sum()))),
                ]
            ):
                sums[i] += [int(ref in idx[:k]), k]
        print(group, sums.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    if not a.cached:
        cache(a.old, a.root, a.device)
    train(a.old, a.root)
