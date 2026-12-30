"""Fit the verification margin on historic v0.7 matches only."""

import argparse
import json
from inspect import signature
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataleak.priority import features, score


def train(work):
    rows = [
        p
        for key in ("dev", "cal")
        for p in json.loads((work / ("stats_" + key + ".json")).read_text())
        if p["stats"]
    ]
    x = np.array([r["stats"] for r in rows])
    y = np.array([r["label"] for r in rows], bool)
    z = features(x)
    scaler = StandardScaler().fit(z)
    kwargs = (
        {"alpha": 5.0}
        if "alpha" in signature(LogisticRegression).parameters
        else {"C": 0.2}
    )
    net = LogisticRegression(class_weight="balanced", max_iter=500, **kwargs).fit(
        scaler.transform(z), y
    )
    weight = net.coef_[0] / scaler.scale_
    data = {
        "weights": weight.tolist(),
        "bias": float(net.intercept_[0] - weight @ scaler.mean_),
        "threshold": -1.0,
    }
    np.testing.assert_allclose(
        score(x, data), net.decision_function(scaler.transform(z)), atol=1e-8
    )
    (work / "priority.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(len(rows), int(y.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    train(p.parse_args().work)
