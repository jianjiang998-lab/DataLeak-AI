"""Compare fixed candidate methods separately from full scanner output."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dataleak import budget, retrieval
from research.phase6.evaluate import summary
from research.phase6.prepare import read
from research.phase45.fit import write_csv

from .probe import N, candidates
from .train import load

DATA = Path(__file__).resolve().parents[1] / "results"
METHODS = ("retrieve", "efficient")


def truth(rows, n):
    index = {r["source"]: i for i, r in enumerate(rows[:n])}
    assert len(index) == n
    return {
        (index[r["source"]], q)
        for q, r in enumerate(rows[n:], n)
        if r["source"] in index
    }


def scan(folder, rows, mode):
    data = json.loads((folder / "findings.json").read_text())
    assert [item["path"] for item in data["images"]] == [r["path"] for r in rows]
    assert not data["skipped"] and data["settings"]["encoder"] == mode
    pairs = {(p["a"], p["b"]): p for p in data["pairs"]}
    assert len(pairs) == len(data["pairs"])
    return pairs


def panel(name, rows, n, methods):
    labels = truth(rows, n)
    results = []
    pairs = []
    for method, found in methods.items():
        results.append(summary(name, method, set(found), labels))
    for i, j in sorted(labels.union(*methods.values())):
        pairs.append(
            {
                "scope": name,
                "g": i,
                "q": j,
                "kind": rows[j]["kind"],
                "truth": int((i, j) in labels),
                **{key: int((i, j) in vals) for key, vals in methods.items()},
            }
        )
    return results, pairs


def intervals(rows):
    rng = np.random.default_rng(6509)
    diff = np.array(
        [
            [
                int(r["efficient_found"]) - int(r["retrieve_found"]),
                int(r["efficient_tp"]) - int(r["retrieve_tp"]),
            ]
            for r in rows
            if r["kind"] != "negative"
        ]
    )
    means = diff[rng.integers(len(diff), size=(5000, len(diff)))].mean(1)
    return {
        k: np.round(np.quantile(means[:, j], [0.025, 0.975]), 6).tolist()
        for j, k in enumerate(("candidate", "verified"))
    }


def probe_results(root, old, out):
    gallery = read(old)
    queries = read(root / "probe")
    assert len({r["rgb"] for r in gallery + queries}) == len(gallery) + len(queries)
    assert not {r["source"] for r in queries} & {r["source"] for r in gallery[N:]}
    rows = gallery[:N] + queries
    targets = truth(rows, N)
    assert len(targets) == 600 and len(queries) == 680
    proposals = candidates(root / "probe")
    hits = json.loads((root / "probe/hits.json").read_text())
    counts = {}
    for name, pool in proposals.items():
        keep = [h for h in hits if (h["g"], h["q"]) in pool]
        pred = {(p["a"], p["b"]) for p in retrieval.select([], keep)}
        counts[name] = {
            k: Counter(j for _, j in v)
            for k, v in (
                ("checks", pool),
                ("found", pool & targets),
                ("tp", pred & targets),
                ("fp", pred - targets),
            )
        }
    details = []
    for j, row in enumerate(queries, N):
        details.append(
            {
                "q": j,
                "band": row["band"] or "absent",
                "kind": row["kind"],
                "dataset": row["source"].split("_")[0],
                **{
                    name + "_" + k: values[j]
                    for name, c in counts.items()
                    for k, values in c.items()
                },
            }
        )
    metrics = []
    for key in ("all", "band", "kind", "dataset"):
        for scope in ["all"] if key == "all" else sorted({r[key] for r in details}):
            sub = [r for r in details if key == "all" or r[key] == scope]
            for name in METHODS:
                metrics.append(
                    {
                        "group": key,
                        "scope": scope,
                        "method": name,
                        "queries": len(sub),
                        "positive": sum(r["band"] != "absent" for r in sub),
                        **{
                            k: sum(x[name + "_" + k] for x in sub) for k in counts[name]
                        },
                    }
                )
    write_csv(out / "probe.csv", metrics)
    write_csv(out / "queries.csv", details)
    (out / "intervals.json").write_text(json.dumps(intervals(details), indent=2) + "\n")
    ablations = []
    for bank, cache, labels, nq in [
        ("development", root, truth(gallery, N), len(gallery) - N),
        ("new", root / "probe", targets, len(queries)),
    ]:
        features = load(cache)
        ranked = list(budget.order(features, budget.model()))
        for k in [1, 2, 4, 6, 8, 10, 12, 16, "adaptive"]:
            selected = (
                budget.shortlist(features, N)
                if k == "adaptive"
                else {(int(i), j + N) for j, ids, _ in ranked for i in ids[:k]}
            )
            ablations.append(
                {
                    "group": bank,
                    "budget": k,
                    "queries": nq,
                    "positive": len(labels),
                    "checks": len(selected),
                    "found": len(labels & selected),
                }
            )
    write_csv(out / "budgets.csv", ablations)
    return rows


def evaluate(root, old, prev, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = probe_results(root, old, out)
    scores = []
    pairs = []
    with (DATA / "phase6/pairs.csv").open() as f:
        history = list(csv.DictReader(f))
    for scope, folder, n, key in [
        ("screens", root / "screens", 600, "live"),
        ("field", prev / "field", 600, "field"),
        ("holdout", old / "holdout", 600, "resend"),
    ]:
        samples = read(folder)
        previous = (
            scan(root / "control-scan", samples, "retrieve")
            if scope == "screens"
            else {
                (int(p["g"]), int(p["q"]))
                for p in history
                if p["scope"] == scope and p["v6"] == "1"
            }
        )
        current = scan(root / key, samples, "efficient")
        result, detail = panel(
            scope, samples, n, {"retrieve": previous, "efficient": current}
        )
        scores.extend(result)
        pairs.extend(detail)
        if scope == "screens":
            boxes = []
            for (i, j), p in current.items():
                if (
                    p["kind"] != "embedded"
                    or samples[i]["source"] != samples[j]["source"]
                ):
                    continue
                meta = json.loads(
                    (
                        root / samples[j]["band"] / (samples[j]["source"] + ".json")
                    ).read_text()
                )
                b = meta["box"]
                x, y, w, h = np.array(p["local"]["box"]) * [1120, 850, 1120, 850] / 96
                inter = max(0, min(b["right"], x + w) - max(b["left"], x)) * max(
                    0, min(b["bottom"], y + h) - max(b["top"], y)
                )
                iou = inter / (w * h + b["width"] * b["height"] - inter)
                boxes.append(
                    {"q": j, "account": samples[j]["band"], "iou": round(float(iou), 6)}
                )
            write_csv(out / "boxes.csv", sorted(boxes, key=lambda x: x["q"]))
    write_csv(out / "scores.csv", scores)
    write_csv(out / "pairs.csv", pairs)
    print(scores)
    live = scan(root / "full-scan", rows, "efficient")
    large, detail = panel("full", rows, N, {"efficient": live})
    print(large)
    write_csv(out / "full.csv", large)
    write_csv(out / "full_pairs.csv", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "old", "prev", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    evaluate(a.root, a.old, a.prev, a.out)
