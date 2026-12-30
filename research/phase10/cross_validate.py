"""Estimate ranking gains with source-disjoint folds of the development queries."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from research.phase45.fit import write_csv

from .ranking import extract, fit


def validate(base, out):
    rows, targets, pairs, x = extract(base, "dev")
    ids = pairs[:, 1]
    truth = pairs[:, 0] == targets[ids]
    assert len({r["source"] for r in rows}) == len(rows)
    groups = [
        r["kind"] + r["band"] + str(t >= 0) for r, t in zip(rows, targets, strict=True)
    ]
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=10501)
    results = []
    bounds = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    for fold, (train, test) in enumerate(splits.split(targets, groups), 1):
        valid = np.isin(ids, train)
        scores = {"rrf": 1 / (np.exp(x[:, 1]) + 9) + 1 / (np.exp(x[:, 4]) + 9)}
        for method, d in (("local", 6), ("scores", 28), ("layout", 31)):
            model = fit(x[valid, :d], truth[valid])
            scores[method] = x[:, :d] @ model["weight"] + model["bias"]
        for j in test:
            if targets[j] < 0:
                continue
            a, b = bounds[j : j + 2]
            row = {"query": int(j), "fold": fold, "band": rows[j]["band"]}
            for method, s in scores.items():
                idx = np.argsort(-s[a:b], kind="stable")
                hit = np.flatnonzero(truth[a:b][idx])
                row[method] = int(hit[0] + 1) if hit.size else 0
            results.append(row)
    assert len({r["query"] for r in results}) == len(results) == 480
    write_csv(out / "fold_ranks.csv", results)
    records = []
    for f, method in itertools.product(range(6), scores):
        subset = [r[method] for r in results if not f or r["fold"] == f]
        records.append(
            {
                "fold": f or "all",
                "method": method,
                "total": len(subset),
                **{"top" + str(k): sum(0 < i <= k for i in subset) for k in (1, 4, 8)},
            }
        )
    write_csv(out / "folds.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    validate(a.base, a.out)
