"""Train and choose operating points on the archived development data only."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.adaptive import BASE, GLUE, NAMES, PATCH, predict

VARIANTS = {"no_tiles": BASE + GLUE, "lite": BASE + PATCH, "full": NAMES}
SEED = 4517


def write_csv(file, rows):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(folder, root):
    z = dict(np.load(folder / "matrix.npz"))
    with (root / "truth.csv").open() as f:
        records = list(csv.DictReader(f))
    if [r["path"] for r in records] != z["paths"].tolist():
        raise ValueError("Features and metadata differ")
    src = np.array([r["source"] for r in records])
    g, q = z["pairs"].T
    z.update(rows=records, src=src, y=src[g] == src[q])
    return z


def split_sources(src, pairs):
    # The unsupervised retrieval index is shared. No labelled pair spans partitions.
    ids = np.random.default_rng(SEED).permutation(np.unique(src))
    fit = ids[: int(0.65 * len(ids))]
    flags = np.isin(src, fit)[pairs]
    return flags.all(axis=1), (~flags).all(axis=1), set(fit)


def metrics(pred, y, total):
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": total - tp,
        "precision": round(tp / max(tp + fp, 1), 6),
        "recall": round(tp / max(total, 1), 6),
        "f1": round(2 * tp / max(total + tp + fp, 1), 6),
    }


def choose(scores, y):
    candidates = []
    for t in np.arange(1, 200) / 200:
        m = metrics(scores >= t, y, int(y.sum()))
        if m["precision"] >= 0.985 and m["tp"] >= 10:
            candidates.append((m["f1"], t))
    if not candidates:
        raise ValueError("No development threshold meets the precision constraint")
    return float(max(candidates)[1])


def fit(x, y, train, dev, variant):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    names = VARIANTS[variant]
    m = x[:, [NAMES.index(k) for k in names]]
    mean = m[train].mean(0)
    scale = np.maximum(m[train].std(0), 0.05)
    v = torch.from_numpy((m - mean) / scale)
    target = torch.from_numpy(y.astype(np.float32))
    model = nn.Sequential(
        nn.Linear(len(names), 32),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(32, 12),
        nn.ReLU(),
        nn.Linear(12, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.005)
    loss = nn.BCEWithLogitsLoss()
    ids = torch.from_numpy(np.flatnonzero(train))
    history = []
    for epoch in range(1, 41):
        model.train()
        for idx in ids[torch.randperm(len(ids))].split(256):
            opt.zero_grad()
            err = loss(model(v[idx]).flatten(), target[idx])
            err.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(v).flatten()
            history.append(
                {
                    "model": variant,
                    "epoch": epoch,
                    "train_loss": float(loss(logits[train], target[train])),
                    "dev_loss": float(loss(logits[dev], target[dev])),
                }
            )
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
    pred = predict(x, packed)
    np.testing.assert_allclose(pred, torch.sigmoid(logits).numpy(), atol=2e-6)
    packed["threshold"] = choose(pred[dev], y[dev])
    packed["parameters"] = sum(a.numel() for a in model.parameters())
    return packed, history


def train_models(folder, root, out):
    t = perf_counter()
    data = load(folder, root)
    src = data["src"]
    train, dev, ids = split_sources(src, data["pairs"])
    assert set(src[data["pairs"][train]].ravel()).isdisjoint(
        src[data["pairs"][dev]].ravel()
    )
    assert len(np.unique(src)) == 5109
    out.mkdir(exist_ok=False, parents=True)
    write_csv(
        out / "split.csv",
        [{"source": s, "split": "fit" if s in ids else "dev"} for s in np.unique(src)],
    )
    n = int(data["n"])
    positives = int((np.isin(src[n:], src[:n]) & ~np.isin(src[n:], list(ids))).sum())
    history = []
    models = {}
    summary = {
        "seed": SEED,
        "fit_sources": len(ids),
        "dev_sources": len(set(src) - ids),
        "dev_positives": positives,
    }
    for name, mask in [("fit", train), ("dev", dev)]:
        summary[name + "_pairs"] = int(mask.sum())
        summary[name + "_true"] = int(data["y"][mask].sum())
    devscores = []
    for variant in VARIANTS:
        allowed = data["pool"] if variant == "no_tiles" else np.ones(len(train), bool)
        model, hist = fit(data["x"], data["y"], train & allowed, dev & allowed, variant)
        history += hist
        pred = (predict(data["x"], model) >= model["threshold"]) & allowed
        models[variant] = model
        devscores.append(
            {
                "name": variant,
                "threshold": model["threshold"],
                **metrics(pred & dev, data["y"], positives),
            }
        )
    options = []
    for k in (8, 10, 12, 16, 20, 24):
        score = metrics(data["gate" + str(k)] & dev, data["y"], positives)
        options.append((score["f1"], k))
        devscores.append({"name": "gated", "threshold": k, **score})
    summary["min_inliers"] = max(options)[1]
    write_csv(out / "loss.csv", history)
    write_csv(out / "calibration.csv", devscores)
    summary["training_s"] = round(perf_counter() - t, 3)
    (out / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "models.json").write_text(json.dumps(models, separators=(",", ":")) + "\n")
    print(summary, devscores[:3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("folder", "images", "out"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    train_models(a.folder, a.images, a.out)
