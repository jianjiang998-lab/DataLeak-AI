"""Ablations and query-paired uncertainty on two disjoint sets of crop sources."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak import retrieval, tiny
from research.phase6.evaluate import summary
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import panel, scan, truth

from .experiment import N, banks


def bootstrap(labels, indices, methods):
    rng = np.random.default_rng(7314)
    delta = []
    for method in ["efficient", "tiny"]:
        pred = methods[method]
        t = np.bincount([j - N for _, j in pred & labels], minlength=len(indices))
        f = np.bincount([j - N for _, j in pred - labels], minlength=len(indices))
        delta.append((t, f))
    positives = np.bincount([j - N for _, j in labels], minlength=len(indices))
    ids = rng.integers(len(indices), size=(5000, len(indices)))
    n = positives[ids].sum(1)

    def metrics(t, f):
        hit, fp = t[ids].sum(1), f[ids].sum(1)
        return np.stack([hit / n, 2 * hit / (hit + fp + n), fp], axis=1)

    diff = metrics(*delta[1]) - metrics(*delta[0])
    return {
        key: np.round(np.quantile(diff[:, j], [0.025, 0.975]), 6).tolist()
        for j, key in enumerate(("recall", "f1", "fp"))
    }


def evaluate(work, old, prev, field, out):
    out.mkdir(exist_ok=True, parents=True)
    gallery = read(old)[:N]
    assert not {r["source"] for r in read(work / "check")} & {
        r["source"] for r in read(prev / "probe")
    }
    scores = []
    per_query = []
    records = []
    ci = {}
    for scope, folder, root in [
        ("dev", work, prev / "probe"),
        ("check", work / "check", work / "check"),
    ]:
        queries = read(root)
        labels = truth(gallery + queries, N)
        assert len(labels) == 600 and len(queries) == 680
        pool, windows = banks(folder, root)
        if scope == "dev":
            reg = json.loads((root / "hits.json").read_text()) + json.loads(
                (folder / "extra.json").read_text()
            )
        else:
            reg = json.loads((folder / "raw.json").read_text())
        raw = json.loads((folder / "align.json").read_text())
        methods = {}
        for method, candidates in [
            ("efficient", pool),
            ("windows", pool | windows.keys()),
            ("tiny", pool | windows.keys()),
        ]:
            pred = {
                (p["a"], p["b"])
                for p in retrieval.select(
                    [], [r for r in reg if (r["g"], r["q"]) in candidates]
                )
            }
            if method == "tiny":
                covered = {j for _, j in pred}
                pred.update((p["a"], p["b"]) for p in tiny.choose(raw, covered))
            methods[method] = pred
            for subset in [
                "all",
                "0.8-2",
                "2-5",
                "5-10",
                "affine",
                "perspective",
                "combined",
                "recompressed",
            ]:
                idx = {
                    i
                    for i, r in enumerate(queries, N)
                    if subset == "all" or subset in (r["band"], r["kind"])
                }
                actual = {p for p in labels if p[1] in idx}
                found = {p for p in pred if p[1] in idx}
                scores.append(
                    {
                        "cohort": scope,
                        **summary(subset, method, found, actual),
                        "candidates": sum(j in idx for _, j in candidates),
                        "available": len(actual & candidates),
                        "positive": len(actual),
                    }
                )
        for i, j in sorted(labels.union(*methods.values())):
            records.append(
                {
                    "cohort": scope,
                    "g": i,
                    "q": j,
                    "band": queries[j - N]["band"],
                    "kind": queries[j - N]["kind"],
                    "truth": int((i, j) in labels),
                    **{k: int((i, j) in v) for k, v in methods.items()},
                }
            )
        for i, j in sorted(labels):
            per_query.append(
                {
                    "cohort": scope,
                    "g": i,
                    "q": j,
                    "base": int((i, j) in pool),
                    "mini": int((i, j) in windows),
                    "both": int((i, j) in pool or (i, j) in windows),
                }
            )
        ci[scope] = bootstrap(labels, queries, methods)
        if scope == "check":
            full = set(scan(work / "full-scan", gallery + queries, "tiny"))
            if full != methods["tiny"]:
                raise ValueError(
                    f"Full scan differs on {len(full ^ methods['tiny'])} pairs"
                )
    write_csv(out / "scores.csv", scores)
    write_csv(out / "pairs.csv", records)
    write_csv(out / "candidates.csv", per_query)
    (out / "intervals.json").write_text(json.dumps(ci, indent=2) + "\n")
    panels = []
    paired = []
    for key, folder, base in [
        ("screens", prev / "screens", "live"),
        ("field", field, "field"),
        ("holdout", old / "holdout", "resend"),
    ]:
        rows = read(folder)
        results, details = panel(
            key,
            rows,
            600,
            {
                "efficient": scan(prev / base, rows, "efficient"),
                "tiny": scan(work / key, rows, "tiny"),
            },
        )
        panels.extend(results)
        paired.extend(details)
    write_csv(out / "panels.csv", panels)
    write_csv(out / "panel_pairs.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("work", "old", "prev", "field", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    evaluate(a.work, a.old, a.prev, a.field, a.out)
