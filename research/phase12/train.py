"""Query-grouped training of a residual checker after registration."""

import json
import sys
from pathlib import Path

import numpy as np

from dataleak import verifier
from research.phase6.prepare import read
from research.phase10.ranking import fit
from research.phase65.evaluate import truth


def features(records, evidence):
    check = [(r["row"], r["stats"]) for r in records]
    extra = np.asarray(
        [
            [
                np.clip(r.get("joint_logit") if r.get("joint_rank") else -6, -8, 8),
                1 / (r.get("joint_rank") or 64),
                np.log(max(0.001, 1.005 - r["tile"])),
                np.log(max(0.001, 1.005 - s[26])),
                np.log(max(0.001, 1.005 - s[28])),
                np.log1p(s[30]),
                np.log1p(s[32]),
                min(s[35], s[36]),
            ]
            for r, s in check
        ]
    )
    return np.column_stack([verifier.logits(check), extra, evidence])


def inputs(work, n):
    records = json.loads((work / "checked.json").read_text())
    labels = truth(read(work / "test"), n)
    pairs = [(r["row"]["g"], r["row"]["q"]) for r in records]
    y = np.asarray([pair in labels for pair in pairs])
    x = features(records, np.load(work / "evidence.npy"))
    return x, y, pairs


def train(work, out):
    from sklearn.model_selection import GroupKFold

    x, y, pairs = inputs(work, 2000)
    print(x.shape, y.sum())

    def model(ids):
        mu = x[ids].mean(0)
        scale = np.maximum(1e-4, x[ids].std(0))
        z = np.clip((x - mu) / scale, -6, 6)
        params = fit(z[ids], y[ids])
        params.update(mean=mu.tolist(), scale=scale.tolist())
        return params, z @ params["weight"] + params["bias"]

    cv = np.zeros(len(x))
    for a, b in GroupKFold(n_splits=5).split(x, y, [j for i, j in pairs]):
        cv[b] = model(a)[1][b]
    summary = []
    for name, pred in [("previous", x[:, 0]), ("new", cv)]:
        for t in [-2, -1, 0, 0.5, 1, 1.5, 2, 3, 4, 5]:
            hits = {pair for pair, z in zip(pairs, pred, strict=True) if z >= t}
            good = {pair for pair, v in zip(pairs, y, strict=True) if v}
            print(name, t, len(hits & good), len(hits - good))
            summary.append(
                {
                    "method": name,
                    "threshold": t,
                    "tp": len(hits & good),
                    "fp": len(hits - good),
                }
            )
    (out / "model.json").write_text(json.dumps(model(np.arange(len(x)))[0]) + "\n")
    (out / "cv.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.save(out / "cv.npy", cv)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))
