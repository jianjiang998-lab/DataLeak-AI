"""Rank a shared pool of local candidates at fixed image budgets."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from dataleak import chroma, micro, retrieval, tiny
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import truth

N = 10000
K = 32


def local(folder, name, grids, angles, zoom):
    with np.load(folder / (name + ".npz")) as z:
        scores = z["scores"]
        where = z["loc"]
    vals = scores.max(1)
    rank = retrieval.top(vals, K)
    table = np.array(
        [tiny.position(i, grids) for i in range(sum((w - 3) ** 2 for w in grids))]
    )

    def lookup(g, q):
        turn = scores[g, :, q].argmax(1)
        win = where[g, turn, q]
        size, x, y = table[win].T
        return np.column_stack(
            [(x + 2) / size, (y + 2) / size, zoom * 4 / size, np.array(angles)[turn]]
        )

    return rank, vals, lookup


def extract(base, split):
    folder = base / "p9" / split
    root = base / "p85/dev" if split == "dev" else folder
    a = local(root, "micro", micro.GRIDS, micro.ANGLES, 1.06)
    b = local(folder, "chroma", chroma.GRIDS, chroma.ANGLES, chroma.ZOOM)
    rows = read(root)
    labels = truth(read(base / "p6")[:N] + rows, N)
    targets = np.full(len(rows), -1, int)
    for i, j in labels:
        targets[j - N] = i
    ranks = [a[0], b[0]]
    with np.load(root / "neighbors.npz") as z:
        ranks.extend([z[branch] for branch in ("global", "tile", "trained", "patch")])
    fields = []
    groups = []
    for j in range(len(rows)):
        gallery = np.unique(np.r_[ranks[0][j], ranks[1][j]])
        groups.append(np.column_stack([gallery, np.full(len(gallery), j)]))
        feat = []
        for r in ranks:
            matches = gallery[:, None] == r[j]
            ids = np.where(matches.any(1), matches.argmax(1), K)
            feat.extend([1 / (1 + ids), np.log1p(ids), ids < K])
        fields.append(np.column_stack(feat))
    pairs = np.concatenate(groups)
    g, q = pairs.T
    more = []
    coords = []
    for rank, vals, lookup in (a, b):
        v = vals[g, q]
        best = vals[rank[q, 0], q]
        low = vals[rank[q, -1], q]
        more.extend(
            [
                v,
                best - v,
                v - low,
                (v - low) / np.maximum(0.002, best - low),
                best - low,
            ]
        )
        coords.append(lookup(g, q))
    x, y = coords
    sep = np.linalg.norm(x[:, :2] - y[:, :2], axis=1) / np.sqrt(x[:, 2] * y[:, 2])
    more.extend(
        [np.log1p(sep), np.abs(np.log(x[:, 2] / y[:, 2])), abs(x[:, 3] - y[:, 3])]
    )
    features = np.column_stack([np.concatenate(fields), *more])
    return rows, targets, pairs, features


def fit(x, y):
    from inspect import signature

    from sklearn.linear_model import LogisticRegression

    options = (
        {"alpha": 5.0}
        if "alpha" in signature(LogisticRegression).parameters
        else {"C": 0.2}
    )
    net = LogisticRegression(**options, max_iter=500).fit(x, y)
    return {"weight": net.coef_[0].tolist(), "bias": float(net.intercept_[0])}


def evaluate(base, out):
    out.mkdir(exist_ok=True, parents=True)
    _, labels, pairs, features = extract(base, "dev")
    g, q = pairs.T
    y = g == labels[q]
    weights = {
        name: fit(features[:, :d], y) for name, d in [("scores", 28), ("layout", 31)]
    }
    (out / "rank.json").write_text(
        json.dumps(
            {"pairs": len(y), "positives": int(y.sum()), "models": weights}, indent=2
        )
        + "\n"
    )
    rows, t, pairs, x = extract(base, "test")
    g, q = pairs.T
    scores = {
        "micro": x[:, 0],
        "chroma": x[:, 3],
        "rrf": 1 / (np.exp(x[:, 1]) + 9) + 1 / (np.exp(x[:, 4]) + 9),
    }
    for name, w in weights.items():
        scores[name] = x[:, : len(w["weight"])] @ np.array(w["weight"]) + w["bias"]
    details = []
    bounds = np.r_[0, np.where(np.diff(q))[0] + 1, len(q)]
    for j, (a, b) in enumerate(itertools.pairwise(bounds)):
        if t[j] < 0:
            continue
        line = {"query": j, "kind": rows[j]["kind"], "band": rows[j]["band"]}
        for name, v in scores.items():
            order = np.argsort(-v[a:b], kind="stable")
            pos = np.where(g[a:b][order] == t[j])[0]
            line[name] = int(pos[0] + 1) if len(pos) else 0
        details.append(line)
    assert len(details) == 480
    metrics = []
    for scope in ("all", "combined", "shifted", "0.25-0.75", "0.8-2", "2-5"):
        sub = [r for r in details if scope in ("all", r["kind"], r["band"])]
        for name in scores:
            record = {"scope": scope, "method": name, "queries": len(sub)}
            for k in (1, 4, 8, 12):
                record["top" + str(k)] = sum(0 < r[name] <= k for r in sub)
            metrics.append(record)
    write_csv(out / "ranks.csv", details)
    write_csv(out / "metrics.csv", metrics)
    rng = np.random.default_rng(10013)
    intervals = []
    for a, b in [("chroma", "rrf"), ("rrf", "scores"), ("scores", "layout")]:
        for k in [1, 8, 12]:
            delta = np.array([int(0 < r[b] <= k) - int(0 < r[a] <= k) for r in details])
            x = rng.choice(delta, (5000, len(delta))).mean(1)
            lo, hi = np.quantile(x, [0.025, 0.975])
            intervals.append(
                {
                    "from": a,
                    "to": b,
                    "k": k,
                    "gain": round(delta.mean(), 6),
                    "low": round(float(lo), 6),
                    "high": round(float(hi), 6),
                }
            )
    write_csv(out / "intervals.csv", intervals)
    print(metrics[:5])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    evaluate(a.base, a.out)
