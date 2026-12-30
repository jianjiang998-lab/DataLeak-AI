"""Source-isolated supervised fitting. External tests are not loaded here."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.adaptive import BASE, GLUE, NAMES, PATCH, predict
from research.phase45.fit import load, metrics, split_sources, write_csv

SEEDS = (5101, 5102, 5103)
RUNS = (
    "primary",
    "uniform",
    "random",
    "small_net",
    "small_data",
    "no_compound",
    "no_glue",
    "no_tiles",
    "no_sift",
    "no_global",
)
DROP = {"no_glue": GLUE, "no_tiles": PATCH, "no_sift": BASE[7:], "no_global": BASE[:7]}


def weights(scores, labels, policy, rng):
    """Mine the top 2% of training negatives. Positives are never mined."""
    ids = np.flatnonzero(~labels)
    k = min(len(ids), max(1, len(ids) // 50))
    w = np.ones(len(scores), np.float32)
    if policy == "uniform":
        return w, np.array([], int)
    chosen = (
        rng.choice(ids, k, replace=False)
        if policy == "random"
        else ids[np.argsort(-scores[ids], kind="stable")[:k]]
    )
    w[chosen] = 3
    return w, chosen


def fit_one(x, y, dev, dy, variant, seed):
    import torch
    from torch import nn

    names = [k for k in NAMES if k not in DROP.get(variant, ())]
    ix = [NAMES.index(k) for k in names]
    x = x[:, ix]
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.05)
    inputs = torch.from_numpy((x - mean) / scale)
    target = torch.from_numpy(y.astype(np.float32))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    h1, h2 = (32, 12) if variant == "small_net" else (64, 24)
    model = nn.Sequential(
        nn.Linear(len(ix), h1),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(h1, h2),
        nn.ReLU(),
        nn.Linear(h2, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.005)
    w = torch.ones(len(y))
    logs = []
    mined = set()
    for epoch in range(1, 25):
        if epoch in (5, 9, 13, 17, 21):
            model.eval()
            with torch.no_grad():
                scores = model(inputs).flatten().numpy()
            raw, chosen = weights(scores, y, variant, rng)
            w = torch.from_numpy(raw)
            mined.update(chosen.tolist())
            logs.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch,
                    "count": len(chosen),
                    "distinct": len(mined),
                    "mean_score": round(
                        float(torch.sigmoid(torch.from_numpy(scores[chosen])).mean()), 6
                    )
                    if len(chosen)
                    else 0,
                }
            )
        model.train()
        for ids in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(inputs[ids]).flatten(), target[ids], weight=w[ids]
            )
            loss.backward()
            opt.step()
    packed = {
        "features": names,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "layers": [
            {"weights": a.weight.detach().tolist(), "bias": a.bias.detach().tolist()}
            for a in model
            if isinstance(a, nn.Linear)
        ],
    }
    values = predict(dev, packed)
    model.eval()
    with torch.no_grad():
        pt = torch.sigmoid(
            model(torch.from_numpy((dev[:, ix] - mean) / scale)).flatten()
        ).numpy()
    np.testing.assert_allclose(pt, values, atol=3e-6)

    # Select on the fixed development candidates, before opening test labels.
    def objective(t):
        hit = values >= t
        return (
            int((hit & dy).sum()) >= max(10, 0.985 * int(hit.sum())),
            2 * int((hit & dy).sum()) / (int(hit.sum()) + int(dy.sum())),
            t,
        )

    packed["threshold"] = float(max(map(objective, np.arange(1, 200) / 200))[2])
    return packed, values, logs, sorted(mined)


def run(p4, p45, root, dest):
    t = perf_counter()
    import torch

    torch.set_num_threads(2)
    a = load(p45 / "old", p4 / "images")
    b = load(p45 / "new", p45 / "images")
    c = load(root / "augment/tiles", root / "augment/images")
    train, dev, _ = split_sources(a["src"], a["pairs"])
    assert set(a["src"][a["pairs"][dev]].ravel()).isdisjoint(
        set(a["src"][a["pairs"][train]].ravel()) | set(b["src"]) | set(c["src"])
    )
    assert set(c["src"]).issubset(b["src"])

    def join(field):
        return np.concatenate([a[field][train], b[field], c[field]])

    x, y, pool = map(join, ["x", "y", "pool"])
    ids = join("pairs")
    dest.mkdir(parents=True, exist_ok=False)
    devscores = []
    logs = []
    models = {}
    mined = []
    for variant in RUNS:
        mask = np.ones(len(y), bool)
        cal = dev.copy()
        if variant == "small_data":
            mask[int(train.sum()) :] = False
        if variant == "no_compound":
            mask[-len(c["y"]) :] = False
        if variant == "no_tiles":
            mask &= pool
            cal &= a["pool"]
        for seed in SEEDS:
            packed, values, history, hard = fit_one(
                x[mask], y[mask], a["x"][cal], a["y"][cal], variant, seed
            )
            logs.extend(history)
            models[f"{variant}_{seed}"] = packed
            if variant == "primary" and seed == SEEDS[0]:
                for index in hard:
                    assert not y[index]
                    block = (
                        "phase4"
                        if index < train.sum()
                        else (
                            "phase45"
                            if index < train.sum() + len(b["y"])
                            else "augment"
                        )
                    )
                    g, q = ids[index]
                    mined.append({"block": block, "gallery": g, "query": q})
            devscores.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "pairs": int(mask.sum()),
                    "positives": int(y[mask].sum()),
                    "threshold": packed["threshold"],
                    **metrics(values >= packed["threshold"], a["y"][cal], 715),
                }
            )
        print(variant, devscores[-3], round(perf_counter() - t, 1), flush=True)
    write_csv(dest / "development.csv", devscores)
    write_csv(dest / "mining.csv", logs)
    write_csv(dest / "hard_pairs.csv", mined)
    (dest / "models.json").write_text(json.dumps(models, separators=(",", ":")))
    (dest / "primary.json").write_text(
        json.dumps(models["primary_5101"], separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("p4", "p45", "root", "dest"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.p4, a.p45, a.root, a.dest)
