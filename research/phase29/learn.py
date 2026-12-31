"""Learn a second opinion from aligned crops, without candidate IDs or labels at inference."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier

from dataleak import guard, peak
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.diagnose import error
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, scan, truth

OUT = Path(__file__).resolve().parents[1] / "results/phase29"
COLUMNS = ("tile", "gray", "detail", "outer", "contrast", "ring", "ring_gray")


def features(records):
    return np.array(
        [[*[r[k] for k in COLUMNS], *s, *f, *repeat] for r, s, f, repeat in records],
        float,
    ).reshape(-1, 61)


def predict(records, model):
    x = np.clip((features(records) - model["mean"]) / model["scale"], -6, 6)
    for i, (weights, bias) in enumerate(
        zip(model["weights"], model["bias"], strict=True)
    ):
        if i:
            x = np.maximum(x, 0)
        x = x @ weights + bias
    return x.ravel()


def extract(folder, trace):
    rows = read(folder / "test")
    labels = truth(rows, 800)
    geometry = load(folder / "geometry.json")
    records = load(folder / (trace + ".json"))["records"]

    def good(r):
        return (r["g"], r["q"]) in labels and error(
            r["quad"], np.asarray(geometry[rows[r["q"]]["source"]])
        ) <= 0.10

    target = np.array([good(r) for r, *_ in records])
    return rows, records, target


def train(groups):
    X = np.vstack([features(records) for _, records, _ in groups])
    y = np.concatenate([target for _, _, target in groups])
    mean = X.mean(0)
    scale = np.maximum(X.std(0), 1e-5)
    z = np.clip((X - mean) / scale, -6, 6)
    print("train", X.shape, y.sum(), flush=True)
    result = {}
    for name, estimator in [
        ("linear", LogisticRegression(max_iter=1000)),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(24,),
                activation="relu",
                random_state=290002,
                alpha=0.05,
                max_iter=300,
                batch_size=128,
            ),
        ),
    ]:
        estimator.fit(z, y)
        if name == "linear":
            weights, bias = [estimator.coef_.T], [estimator.intercept_]
        else:
            weights, bias = estimator.coefs_, estimator.intercepts_
        model = {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "weights": [w.tolist() for w in weights],
            "bias": [b.tolist() for b in bias],
        }
        score = predict([r for _, records, _ in groups for r in records], model)
        np.testing.assert_allclose(
            1 / (1 + np.exp(-np.clip(score, -50, 50))),
            estimator.predict_proba(z)[:, 1],
            atol=1e-8,
        )
        result[name] = model
    return result


def additions(files, records, scores, covered, minimum):
    best = {}
    for idx, (r, *_) in enumerate(records):
        j = r["q"]
        if j in covered or not np.isfinite(scores[idx]) or scores[idx] < minimum:
            continue
        if j not in best or scores[idx] > scores[best[j]]:
            best[j] = idx
    for idx in best.values():
        r = records[idx][0]
        pair = {
            "a": r["g"],
            "b": r["q"],
            "kind": "tiny",
            "alignment": r,
            "review": {"reason": "native"},
        }
        if not guard.ambiguous(files, pair) and not peak.ambiguous(files, pair):
            yield idx


def study(base, out):
    training = [extract(base / name, "new") for name in ["p235", "p245"]]
    models = train(training)
    out.mkdir(exist_ok=True, parents=True)
    for name, model in models.items():
        (out / (name + ".json")).write_text(
            json.dumps(model, allow_nan=False, separators=(",", ":")) + "\n"
        )

    def identities(rows):
        return {r["source"] for r in rows}, {r["rgb"] for r in rows}

    sources, pixels = identities(training[0][0] + training[1][0])
    results = []
    for folder, dataset in [("p255", "scenes"), ("p28", "coco")]:
        work = base / folder
        rows, records, y = extract(work, "new")
        keys, digests = identities(rows)
        assert not keys & sources and not pixels & digests
        hits = scan(work / "new", rows, "native" if folder == "p255" else "extended")
        labels = truth(rows, 800)
        covered = {j for _, j in hits}
        files = paths(work / "test")
        for name, model in models.items():
            scores = predict(records, model)
            ap = average_precision_score(y, scores)
            for minimum in [0, 1, 2]:
                idx = list(additions(files, records, scores, covered, minimum))
                wrong = sum(
                    (records[i][0]["g"], records[i][0]["q"]) not in labels for i in idx
                )
                correct = int(y[idx].sum())
                results.append(
                    {
                        "panel": dataset,
                        "model": name,
                        "threshold": minimum,
                        "windows": len(y),
                        "positive": int(y.sum()),
                        "ap": round(float(ap), 6),
                        "added": len(idx),
                        "localized": correct,
                        "wrong": wrong,
                        "misplaced": len(idx) - wrong - correct,
                    }
                )
                print(results[-1], flush=True)
    write_csv(out / "transfer.csv", results)


if __name__ == "__main__":
    study(*map(Path, sys.argv[1:]))
