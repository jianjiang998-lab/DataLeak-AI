"""Learn a calibrated ordering of local alignments without using retrieval scores."""

import functools
import json
import operator
from pathlib import Path

import numpy as np

from dataleak import priority
from research.phase10.ranking import fit


def features(rows):
    stats = priority.features([r["stats"] for r in rows])
    local = np.array(
        [[r["row"][k] for k in ("gray", "detail", "outer", "contrast")] for r in rows]
    )
    corr = np.log(np.maximum(1.005 - local[:, :3], 0.001))
    return np.column_stack([stats, corr, np.log1p(local[:, 3])])


def score(records, model):
    x = features(records)
    return ((x - model["mean"]) / model["std"]) @ model["weight"] + model["bias"]


def summarize(records, z, t):
    winners = {}
    for r, s in zip(records, z, strict=True):
        if s < t:
            continue
        q, i = r["row"]["q"], r["row"]["g"]
        per = winners.setdefault(q, {})
        if i not in per or per[i][0] < s:
            per[i] = (s, r["truth"])
    tp = fp = 0
    for item in winners.values():
        values = sorted(item.values(), reverse=True)
        if len(values) > 1 and values[0][0] - values[1][0] < 0.85:
            continue
        tp += values[0][1]
        fp += 1 - values[0][1]
    return tp, fp


def train(work):
    train = functools.reduce(
        operator.iadd,
        [
            json.loads((work / (name + ".json")).read_text())
            for name in ["train", "stress"]
        ],
        [],
    )
    x = features(train)
    y = np.array([r["truth"] for r in train])
    mu = x.mean(0)
    sig = np.maximum(x.std(0), 1e-6)
    model = fit((x - mu) / sig, y)
    model.update(mean=mu.tolist(), std=sig.tolist())
    valid = json.loads((work / "validation.json").read_text())
    z = score(valid, model)
    net = {
        "train": len(train),
        "positive": int(y.sum()),
        "validation": len(valid),
        "sweep": [],
    }
    for t in [-2, -1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]:
        tp, fp = summarize(valid, z, t)
        net["sweep"].append({"threshold": t, "tp": tp, "fp": fp})
        print(t, tp, fp)
    (work / "model.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    (work / "fit.json").write_text(json.dumps(net, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    train(Path(sys.argv[1]))
