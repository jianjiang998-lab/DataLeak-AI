"""Train resolution-dependent evidence on former test panels, exclude phase 14.5."""

import json
import sys
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase10.ranking import fit
from research.phase65.evaluate import scan, truth

from .collect import inputs


def data(work, name):
    n = {"p115": 2000, "p12": 3000, "p125": 1500, "dev": 1000, "ref": 1600}[name]
    root, records = inputs(work.parent, work, name)
    z = dict(np.load(work / (name + ".npz")))
    rows = read(root / "test")
    target = truth(rows, n)
    pairs = [(r["g"], r["q"]) for r, s in records]
    y = np.array([pair in target for pair in pairs])
    x = np.column_stack([z["local"], z["agreement"], z["margin"], z["verifier"]])
    return x, y, pairs, records


def train(work):
    x, y, _, _ = data(work, "p12")
    mu = x.mean(0)
    sigma = np.maximum(x.std(0), 1e-4)
    model = fit(np.clip((x - mu) / sigma, -6, 6), y)
    model.update(mean=mu.tolist(), scale=sigma.tolist())
    (work / "footprint.json").write_text(
        json.dumps(model, separators=(",", ":")) + "\n"
    )
    print(x.shape, y.sum())
    for name in ["dev", "p125"]:
        a, _b, pairs, _records = data(work, name)
        pred = np.clip((a - mu) / sigma, -6, 6) @ model["weight"] + model["bias"]
        root = work.parent / ("p13" if name == "dev" else name)
        n = 1000 if name == "dev" else 1500
        rows = read(root / "test")
        labels = truth(rows, n)
        old = set(
            scan(root / ("consensus" if name == "dev" else "new"), rows, "consensus")
        )
        best = {}
        for i, k in enumerate(pairs):
            if k not in best or pred[best[k]] < pred[i]:
                best[k] = i
        print(
            name,
            "FP",
            [(k, round(pred[best[k]], 2)) for k in old - labels if k in best],
        )
        print(
            "TP",
            np.round(
                np.quantile(
                    [pred[best[k]] for k in old & labels if k in best], [0, 0.1, 0.5, 1]
                ),
                2,
            ),
        )
        print(
            "FN",
            sorted(
                np.round([pred[best[k]] for k in labels - old if k in best], 2),
                reverse=True,
            )[:20],
        )
        for t in [-1, 0, 0.5, 1, 1.5, 2, 3]:
            extra = {
                k
                for k, i in best.items()
                if k[1] not in {j for g, j in old} and pred[i] >= t
            }
            print(t, len(extra & labels), len(extra - labels))


if __name__ == "__main__":
    train(Path(sys.argv[1]))
