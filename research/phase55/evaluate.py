"""Paired comparison including retrieval misses, wrong matches and negative queries."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.adaptive import predict
from dataleak.angles import supported
from research.phase45.fit import load, write_csv

MODES = ("v5", "ratio", "learned", "affine", "perspective", "v55")
DOMAINS = ("flowers", "textures", "pets", "field", "mixed")


def get(folder, baseline):
    mat = load(folder / "tiles", folder / "images")
    n = int(mat["n"])
    prob = predict(mat["x"], baseline)
    pool = set(map(tuple, mat["pairs"]))
    old = set(map(tuple, mat["pairs"][(prob >= baseline["threshold"]) | mat["exact"]]))
    old.update(
        (r["g"], r["q"])
        for r in json.loads((folder / "extra.json").read_text())["hits"]
        if supported(r)
    )
    verified = json.loads((folder / "verified.json").read_text())
    hits = {k: old.copy() for k in MODES}
    for r in verified:
        key = r["g"], r["q"]
        assert key in pool
        hits["ratio" if r["reference"] else "learned"].add(key)
        hits[r["method"]].add(key)
        hits["v55"].add(key)
    gallery = {s: i for i, s in enumerate(mat["src"][:n])}
    assert len(gallery) == n
    truth = {(gallery[s], j) for j, s in enumerate(mat["src"][n:], n) if s in gallery}
    cases = []
    counts = np.zeros((len(mat["src"]) - n, len(MODES), 3), int)
    for g, q in sorted(truth.union(*hits.values())):
        row = mat["rows"][q]
        positive = (g, q) in truth
        found = {k: int((g, q) in h) for k, h in hits.items()}
        cases.append(
            dict(
                domain=folder.name,
                g=int(g),
                q=int(q),
                kind=row["kind"],
                band=row["band"],
                truth=int(positive),
                candidate=int((g, q) in pool),
                **found,
            )
        )
        for m, k in enumerate(MODES):
            counts[q - n, m] += [
                positive * found[k],
                (not positive) * found[k],
                positive * (1 - found[k]),
            ]
    return cases, counts, mat["rows"][n:]


def f1(counts):
    t, f, m = np.moveaxis(counts, -1, 0)
    return 2 * t / np.maximum(1, 2 * t + f + m)


def evaluate(root, model, out):
    audit = json.loads((root / "audit.json").read_text())
    assert all(audit[k] == (1440 if k == "mixed" else 720) for k in DOMAINS)
    baseline = json.loads(model.read_text())
    rng = np.random.default_rng(5505)
    cases, rows, intervals = [], [], []
    blocks = {}

    def score(name, edit, data):
        for method, values in zip(MODES, data.sum(axis=0), strict=True):
            t, f, m = map(int, values)
            rows.append(
                {
                    "domain": name,
                    "group": edit,
                    "method": method,
                    "tp": t,
                    "fp": f,
                    "fn": m,
                    "precision": round(t / max(1, t + f), 6),
                    "recall": round(t / max(1, t + m), 6),
                    "f1": round(float(f1(values)), 6),
                }
            )

    for name in DOMAINS:
        examples, arr, queries = get(root / name, baseline)
        cases.extend(examples)
        blocks[name] = (arr, queries)
    blocks["synthetic"] = (
        np.concatenate([blocks[g][0] for g in DOMAINS[:3]]),
        [q for g in DOMAINS[:3] for q in blocks[g][1]],
    )
    for name, (arr, queries) in blocks.items():
        score(name, "all", arr)
        for field in ("kind", "band"):
            for key in sorted({r[field] for r in queries if r[field]}):
                score(name, key, arr[[r[field] == key for r in queries]])
        sims = []
        for group in DOMAINS[:3] if name == "synthetic" else [name]:
            part = blocks[group][0]
            sims.append(
                np.stack(
                    [
                        part[rng.integers(len(part), size=len(part))].sum(0)
                        for _ in range(2000)
                    ]
                )
            )
        results = f1(sum(sims))
        for index in (0, 1):
            lo, hi = np.quantile(results[:, -1] - results[:, index], [0.025, 0.975])
            intervals.append(
                {
                    "domain": name,
                    "reference": MODES[index],
                    "low": round(float(lo), 6),
                    "high": round(float(hi), 6),
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    for name, table in [("scores", rows), ("intervals", intervals), ("pairs", cases)]:
        write_csv(out / (name + ".csv"), table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "model", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    evaluate(a.root, a.model, a.out)
