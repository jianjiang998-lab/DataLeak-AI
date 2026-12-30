"""Score the 10k retrieval stage and the separate end-to-end controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.adaptive import predict
from dataleak.angles import supported
from dataleak.retrieval import fusion, select, trusted
from research.phase45.fit import load, write_csv

from .prepare import read
from .verify import inputs


def summary(scope, method, hits, truth):
    tp = len(hits & truth)
    fp = len(hits - truth)
    fn = len(truth - hits)
    return {
        "scope": scope,
        "method": method,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(tp / max(1, len(hits)), 6),
        "recall": round(tp / len(truth), 6),
        "f1": round(2 * tp / (len(hits) + len(truth)), 6),
    }


def benchmark(root, out):
    n, ranks, old, new = inputs(root)
    rows = read(root)
    assert (
        len(rows) == 11694 and n == 10000 and len({r["rgb"] for r in rows}) == len(rows)
    )
    assert [r["path"] for r in rows] == np.load(root / "kp/paths.npy").tolist()
    sources = {r["source"]: i for i, r in enumerate(rows[:n])}
    assert len(sources) == n
    raw = json.loads((root / "hits6.json").read_text())["rows"]
    hits = {(r["g"], r["q"]) for r in raw}
    strict = {(r["g"], r["q"]) for r in raw if trusted(r)}
    final = {(r["a"], r["b"]) for r in select([], raw)}
    assert hits <= old | new
    ranks["fusion"] = fusion(ranks)
    topk = {}
    for name in ("patch", "trained", "superpoint", "disk", "tile", "global"):
        reduced = fusion(ranks, omit=(name,))
        topk["without_" + name] = {
            (int(i), j + n) for j, gs in enumerate(reduced) for i in gs
        }
    for name, indices in ranks.items():
        for k in (1, 4, 8):
            topk[name + str(k)] = {
                (int(i), j + n) for j, gs in enumerate(indices) for i in gs[:k]
            }
    pools = {"old": old, "extended": old | new, **topk}
    details = []
    counts = []
    geometry = []
    for scope in ("mixed", "fresh", "field", "all"):
        qs = {
            j
            for j, r in enumerate(rows[n:], n)
            if scope == "all" or r["block"] == scope
        }
        truth = {
            (sources[rows[j]["source"]], j) for j in qs if rows[j]["source"] in sources
        }
        assert (
            len(truth) == {"mixed": 800, "fresh": 400, "field": 94, "all": 1294}[scope]
        )
        for key, pool in pools.items():
            size = sum(q in qs for _, q in pool)
            counts.append(
                {
                    "scope": scope,
                    "method": key,
                    "queries": len(qs),
                    "pairs": size,
                    "found": len(pool & truth),
                    "total": len(truth),
                    "recall": round(len(pool & truth) / len(truth), 6),
                }
            )
        for key, pred in (
            ("old", hits & old),
            ("extended", hits),
            ("strict", strict),
            ("v6", final),
        ):
            geometry.append(summary(scope, key, {p for p in pred if p[1] in qs}, truth))
        if scope != "all":
            for g, q in sorted(truth):
                details.append(
                    {
                        "scope": scope,
                        "g": g,
                        "q": q,
                        "kind": rows[q]["kind"],
                        "band": rows[q]["band"],
                        **{k: int((g, q) in group) for k, group in pools.items()},
                        "verified": int((g, q) in final),
                    }
                )
    write_csv(out / "retrieval.csv", counts)
    write_csv(out / "queries.csv", details)
    write_csv(out / "geometry.csv", geometry)


def compare(scope, run, folder, model):
    z = load(folder / "tiles", folder / "images")
    n = int(z["n"])
    candidates = set(map(tuple, z["pairs"]))
    prior = []
    for (i, j), score, exact in zip(
        z["pairs"], predict(z["x"], model), z["exact"], strict=True
    ):
        if exact or score >= model["threshold"]:
            prior.append(
                {
                    "a": int(i),
                    "b": int(j),
                    "kind": "exact" if exact else "adaptive",
                    "adaptive": {"score": float(score)},
                }
            )

    def keys(pred):
        return {(p["a"], p["b"]) for p in pred}

    seen = keys(prior)
    for row in json.loads((folder / "extra.json").read_text())["hits"]:
        ij = row["g"], row["q"]
        if supported(row) and ij not in seen:
            seen.add(ij)
            prior.append({"a": ij[0], "b": ij[1], "kind": "angle"})
    best = {}
    for row in json.loads((run / "hits6.json").read_text())["rows"]:
        k = row["g"], row["q"]
        if k not in best or (row["reference"], row["detail"]) > (
            best[k]["reference"],
            best[k]["detail"],
        ):
            best[k] = row
    old = seen | {
        (r["g"], r["q"]) for r in json.loads((folder / "verified.json").read_text())
    }
    assert old == seen | (set(best) & candidates)
    found = {
        "v55": old,
        "expanded": old | set(best),
        "strict": keys(select(prior, list(best.values()), False)),
        "v6": keys(select(prior, list(best.values()))),
    }
    lookup = {s: i for i, s in enumerate(z["src"][:n])}
    truth = {(lookup[s], i) for i, s in enumerate(z["src"][n:], n) if s in lookup}
    results = []
    cases = []
    for k, pred in found.items():
        results.append(summary(scope, k, pred, truth))
    for g, q in sorted(truth.union(*found.values())):
        cases.append(
            {
                "scope": scope,
                "g": int(g),
                "q": int(q),
                "kind": z["rows"][q]["kind"],
                "same_rgb": int(z["rows"][q]["rgb"] == z["rows"][g]["rgb"]),
                "truth": int((g, q) in truth),
                **{k: int((g, q) in p) for k, p in found.items()},
            }
        )
    return results, cases


def evaluate(root, old, model, out):
    out.mkdir(exist_ok=True, parents=True)
    benchmark(root, out)
    scores = []
    cases = []
    intervals = []
    rng = np.random.default_rng(6061)
    for name in ("mixed", "field", "social", "confirm", "holdout"):
        folder = (old if name in ("field", "mixed") else root) / name
        values, pairs = compare(
            name, root / name, folder, json.loads(model.read_text())
        )
        scores.extend(values)
        cases.extend(pairs)
        records = read(folder)
        n = sum(r["kind"] == "gallery" for r in records)
        x = np.zeros((len(records) - n, 2, 3), int)
        for case in pairs:
            for j, k in enumerate(("v55", "v6")):
                yes, hit = case["truth"], case[k]
                x[case["q"] - n, j] += [yes * hit, (1 - yes) * hit, yes * (1 - hit)]
        sims = []
        for _ in range(2000):
            t, f, m = x[rng.integers(0, len(x), size=len(x))].sum(0).T
            values = 2 * t / np.maximum(1, 2 * t + f + m)
            sims.append(values[1] - values[0])
        lo, hi = np.quantile(sims, [0.025, 0.975])
        intervals.append(
            {"scope": name, "low": round(float(lo), 6), "high": round(float(hi), 6)}
        )
    write_csv(out / "intervals.csv", intervals)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "pairs.csv", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "old", "model", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    evaluate(a.root, a.old, a.model, a.out)
