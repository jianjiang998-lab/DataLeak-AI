"""Evaluate complete, label-blind runs. Pair identity, not class, is ground truth."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dataleak.geometry import passes

KINDS = ("area05", "area10", "rotate", "perspective", "screen", "flip", "strong")


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def measure(tp, fp, n):
    return {
        "tp": tp,
        "fp": fp,
        "fn": n - tp,
        "precision": round(tp / max(tp + fp, 1), 6),
        "recall": round(tp / max(n, 1), 6),
        "f1": round(2 * tp / max(n + tp + fp, 1), 6),
    }


def intervals(rows, queries, truth, methods):
    # Sample query sources, keeping every derivative of a source in one cluster.
    keys = sorted({rows[q]["source"] for q in queries})
    lookup = {k: i for i, k in enumerate(keys)}

    def count(pairs):
        x = np.zeros(len(keys), np.int32)
        for g, q in pairs:
            x[lookup[rows[q]["source"]]] += 1
        return x

    pos = count(truth)
    rng = np.random.default_rng(4052)
    indices = rng.integers(0, len(keys), (2000, len(keys)), dtype=np.int32)
    repeats = pos[indices].sum(1)
    scores = {}
    for key, pred in methods.items():
        right = count(pred & truth)[indices].sum(1)
        total = count(pred)[indices].sum(1)
        scores[key] = 2 * right / (total + repeats)
    for test, ref in [
        ("hybrid", "control"),
        ("lg_union", "control"),
        ("lightglue", "sift"),
        ("lg_union", "hybrid"),
    ]:
        low, high = np.quantile(scores[test] - scores[ref], [0.025, 0.975])
        yield {
            "method": test,
            "reference": ref,
            "low": round(float(low), 6),
            "high": round(float(high), 6),
        }


def evaluate(root, base, kp, out):
    out.mkdir(exist_ok=True, parents=True)
    with (root / "truth.csv").open() as f:
        rows = list(csv.DictReader(f))
    paths = [r["path"] for r in rows]
    for folder in [kp, base]:
        if paths != np.load(folder / "paths.npy").tolist():
            raise ValueError("Mismatched file order")
    gallery = {r["source"]: i for i, r in enumerate(rows) if r["kind"] == "gallery"}
    n = len(gallery)
    queries = range(n, len(rows))
    truth = {
        (gallery[rows[q]["source"]], q) for q in queries if rows[q]["source"] in gallery
    }
    assert (n, len(queries), len(truth)) == (3157, 3981, 2029)
    assert len({q for _, q in truth}) == len(truth)
    candidates = json.loads((kp / "pairs.json").read_text())
    expected = {(g, q, flip, src) for g, q, flip, src in candidates}
    assert len(expected) == len(candidates)
    pool = {(g, q) for g, q, *_ in candidates}
    branches = {
        "bow": {(g, q) for g, q, _, src in candidates if src != "dino"},
        "dino": {(g, q) for g, q, _, src in candidates if src != "bow"},
        "combined": pool,
    }
    audit = json.loads((base / "hits.json").read_text())
    control = {(p["a"], p["b"]) for p in audit}
    assert len(control) == len(audit)
    methods = {"control": control}
    times = json.loads((base / "timing.json").read_text())
    timing = {
        "baseline": times["total_s"],
        "extract": float((kp / "extract_s.txt").read_text()),
        "words": float((kp / "words_s.txt").read_text()),
        "shortlist": float((kp / "shortlist_s.txt").read_text()),
    }
    details = []
    sensitivity = []
    for name in ("sift", "lightglue"):
        record = json.loads((kp / f"{name}.json").read_text())
        timing[name] = record["seconds"]
        results = record["rows"]
        assert len(results) == len(expected)
        assert {(p["g"], p["q"], p["flip"], p["source"]) for p in results} == expected
        methods[name] = {(r["g"], r["q"]) for r in results if passes(r)}
        # Exploratory after the main run. Never replace the frozen predictions.
        for minimum in (8, 10, 12, 16, 20, 24):
            pred = {
                (r["g"], r["q"])
                for r in results
                if passes(r) and r["inliers"] >= minimum
            }
            sensitivity.append(
                {
                    "method": name,
                    "min_inliers": minimum,
                    **measure(len(pred & truth), len(pred - truth), len(truth)),
                }
            )
        for r in results:
            key = r["g"], r["q"]
            if key in truth or passes(r):
                details.append(
                    {
                        "method": name,
                        **r,
                        "true": int(key in truth),
                        "accepted": int(passes(r)),
                    }
                )
    methods["hybrid"] = control | methods["sift"]
    methods["lg_union"] = control | methods["lightglue"]
    for key in pool | control:
        assert 0 <= key[0] < n <= key[1] < len(rows)
    summary = []
    edits = []
    for method, pred in methods.items():
        unrelated = {q for _, q in pred if rows[q]["kind"] == "negative"}
        summary.append(
            {
                "method": method,
                **measure(len(pred & truth), len(pred - truth), len(truth)),
                "unrelated_flagged": len(unrelated),
                "added_tp": len((pred - control) & truth),
                "added_fp": len(pred - control - truth),
            }
        )
        for kind in KINDS:
            labels = {p for p in truth if rows[p[1]]["kind"] == kind}
            hits = {p for p in pred if rows[p[1]]["kind"] == kind}
            edits.append(
                {
                    "method": method,
                    "kind": kind,
                    "positive": len(labels),
                    **measure(len(hits & labels), len(hits - labels), len(labels)),
                    **{k: len(v & labels) for k, v in branches.items()},
                }
            )
    write(out / "sensitivity.csv", sensitivity)
    misses = []
    for kind in (*KINDS, "all"):
        missing = {
            p
            for p in truth - methods["hybrid"]
            if kind == "all" or rows[p[1]]["kind"] == kind
        }
        misses.append(
            {
                "kind": kind,
                "misses": len(missing),
                "outside_shortlist": len(missing - pool),
                "rejected": len(missing & pool),
            }
        )
    write(out / "misses.csv", misses)
    write(out / "scores.csv", summary)
    write(out / "edits.csv", edits)
    write(out / "intervals.csv", list(intervals(rows, queries, truth, methods)))
    write(
        out / "geometry.csv",
        sorted(details, key=lambda r: (r["method"], r["q"], r["g"], r["flip"])),
    )
    records = []
    for g, q in sorted(truth.union(*methods.values())):
        records.append(
            {
                "g": g,
                "q": q,
                "kind": rows[q]["kind"],
                "source": rows[q]["source"],
                "gallery": rows[g]["source"],
                "area": rows[q]["area"],
                "positive": int((g, q) in truth),
                "retrieved": int((g, q) in pool),
                **{name: int((g, q) in pairs) for name, pairs in methods.items()},
            }
        )
    write(out / "pairs.csv", records)
    info = {
        "files": len(rows),
        "gallery": n,
        "queries": len(queries),
        "cross_pairs": n * len(queries),
        "positives": len(truth),
        "queries_by_edit": dict(Counter(rows[q]["kind"] for q in queries)),
        "unique_candidates": len(pool),
        "checks": len(candidates),
        "reachable": len(pool & truth),
        "seconds": {k: round(v, 3) for k, v in timing.items()},
        "control": times,
    }
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    for r in summary:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "base", "kp", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    evaluate(a.root, a.base, a.kp, a.out)
