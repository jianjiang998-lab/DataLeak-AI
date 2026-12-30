"""Locked evaluation on a disjoint shard. Does not select parameters."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dataleak.adaptive import predict

if __package__:
    from .fit import load, metrics, write_csv
else:
    from fit import load, metrics, write_csv

KINDS = ["tiny", "small", "medium", "jpeg", "flip", "rotate"]


def run(data, folder, fitted, out):
    z = load(folder, data / "images")

    def read(path):
        return json.loads(path.read_text())

    models = read(fitted / "models.json")
    training = read(fitted / "training.json")
    with (fitted / "split.csv").open() as f:
        assert {r["source"] for r in csv.DictReader(f)}.isdisjoint(z["src"])
    out.mkdir(exist_ok=True, parents=True)
    level = training["min_inliers"]
    n = int(z["n"])
    ids = z["src"]
    gallery = {src: i for i, src in enumerate(ids[:n])}
    truth = {(gallery[src], j + n) for j, src in enumerate(ids[n:]) if src in gallery}
    assert len(truth) == 1200 and len(ids) == 3600
    y = z["y"]
    kinds = np.array([r["kind"] for r in z["rows"]])
    _g, q = z["pairs"].T
    methods = {
        "v4": z["v4"],
        "lg8": z["lg8"],
        "v4_lg": z["v4"] | z["lg8"],
        "gated": z[f"gate{level}"],
        "fixed": z["fixed"],
    }
    values = {}
    for name, model in models.items():
        probs = predict(z["x"], model)
        mask = probs >= model["threshold"]
        if name == "no_tiles":
            mask &= z["pool"]
        methods[name] = mask | z["exact"]
        values[name] = probs
    edits = []
    summary = []
    totals = {}
    for method, pred in methods.items():
        result = metrics(pred, y, len(truth))
        summary.append(
            {
                "method": method,
                **result,
                "negative_queries": len(
                    set(q[pred & (kinds[q] == "negative")].tolist())
                ),
                "gained": int((pred & ~z["v4"] & y).sum()),
                "lost": int((z["v4"] & ~pred & y).sum()),
            }
        )
        for kind in KINDS:
            target = kinds[q] == kind
            total = int((kinds == kind).sum())
            edits.append(
                {
                    "method": method,
                    "kind": kind,
                    "positive": total,
                    **metrics(pred & target, y, total),
                    "v4_pool": int((y & z["pool"] & target).sum()),
                    "tile_pool": int((y & z["tile_pool"] & target).sum()),
                    "union": int((target & y).sum()),
                }
            )
        totals[method] = (
            np.bincount(q[pred & y] - n, minlength=len(ids) - n),
            np.bincount(q[pred] - n, minlength=len(ids) - n),
        )
    # One held-out query per source. Paired nonparametric query bootstrap.
    index = np.random.default_rng(4530).integers(
        0, len(ids) - n, (2000, len(ids) - n), dtype=np.int32
    )
    actual = (kinds[n:] != "negative")[index].sum(1)
    f1 = {
        m: 2 * a[index].sum(1) / (actual + b[index].sum(1))
        for m, (a, b) in totals.items()
    }
    intervals = []
    for ref in ["v4", "no_tiles", "lite", "fixed"]:
        lo, hi = np.quantile(f1["full"] - f1[ref], [0.025, 0.975])
        intervals.append(
            {"reference": ref, "low": round(float(lo), 6), "high": round(float(hi), 6)}
        )
    write_csv(out / "scores.csv", summary)
    write_csv(out / "edits.csv", edits)
    write_csv(out / "intervals.csv", intervals)
    hits = {tuple(p): i for i, p in enumerate(z["pairs"])}
    pairs = truth | {
        tuple(p) for p in z["pairs"][np.logical_or.reduce(list(methods.values()))]
    }
    details = []
    for a, b in sorted(pairs):
        i = hits.get((a, b))
        details.append(
            {
                "g": a,
                "q": b,
                "source": ids[b],
                "gallery": ids[a],
                "kind": kinds[b],
                "area": z["rows"][b]["area"],
                "positive": int((a, b) in truth),
                "in_old": int(i is not None and z["pool"][i]),
                "in_tiles": int(i is not None and z["tile_pool"][i]),
                "score": "" if i is None else round(float(values["full"][i]), 7),
                **{
                    name: int(i is not None and arr[i]) for name, arr in methods.items()
                },
            }
        )
    write_csv(out / "pairs.csv", details)
    meta = {
        "files": len(ids),
        "gallery": n,
        "queries": len(ids) - n,
        "positive": len(truth),
        "checks": int(z["checks"]),
        "gated": int(z["gated"]),
        "v4_pool": int((z["pool"] & y).sum()),
        "tiles": int((z["tile_pool"] & y).sum()),
        "union": int(y.sum()),
        "v4_s": read(data / "base/timing.json")["total_s"],
        "tile_s": float(np.load(folder / "tiles.npz")["seconds"]),
        "align_s": read(folder / "aligned.json")["seconds"],
        "lg_s": read(data / "kp/lightglue.json")["seconds"],
    }
    (out / "test.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "folder", "fitted", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.data, a.folder, a.fitted, a.out)
