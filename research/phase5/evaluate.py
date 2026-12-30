"""Evaluate frozen models with all false positives and retrieval failures included."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.adaptive import predict
from dataleak.angles import supported
from research.phase45.fit import load, write_csv

from .prepare import KINDS
from .train import RUNS, SEEDS

DOMAINS = ("coco", "flowers", "textures")


def evaluate(root, training, baseline, out, confirm=False):
    domains = DOMAINS[1:] if confirm else DOMAINS
    audit = json.loads((root / "audit.json").read_text())
    assert all(audit[k] == 500 for k in DOMAINS)
    frozen = json.loads(baseline.read_text())
    models = json.loads((training / "models.json").read_text())
    scores, edits, ablations, examples, intervals = [], [], [], [], []
    results = {}
    rng = np.random.default_rng(501)
    for name in domains:
        if confirm:
            assert audit["confirm_" + name] == 500
        folder = root / "confirm" / name if confirm else root / name
        z = load(folder / "tiles", folder / "images")
        n = int(z["n"])
        gallery = {s: i for i, s in enumerate(z["src"][:n])}
        mat = z["x"]
        truth = {(gallery[s], q) for q, s in enumerate(z["src"][n:], n) if s in gallery}
        assert (len(truth), n, len(z["src"])) == (300, 360, 800)
        pairs = list(map(tuple, z["pairs"]))
        pool = set(pairs)

        def run(model, drop=False, mat=mat, z=z):
            pred = predict(mat, model) >= model["threshold"]
            if drop:
                pred &= z["pool"]
            return set(map(tuple, z["pairs"][pred | z["exact"]]))

        found = {"old_" + k: run(frozen[k]) for k in ("lite", "full")}
        for variant in RUNS:
            for seed in SEEDS:
                tag = f"{variant}_{seed}"
                found[tag] = run(models[tag], variant == "no_tiles")
        more = json.loads((folder / "extra.json").read_text())["hits"]
        extra = {(r["g"], r["q"]) for r in more if not confirm or supported(r)}
        if confirm:
            found["wide"] = found["primary_5101"] | {(r["g"], r["q"]) for r in more}
        for seed in SEEDS:
            found[f"angles_{seed}"] = found[f"primary_{seed}"] | extra
        found["core"] = found["primary_5101"]
        found["v5"] = found["angles_5101"]
        headers = ["old_lite", "old_full", "core", "v5"] + (["wide"] if confirm else [])
        for g, q in sorted(truth.union(*(found[k] for k in headers))):
            row = z["rows"][q]
            examples.append(
                {
                    "domain": name,
                    "g": g,
                    "q": q,
                    "kind": row["kind"],
                    "band": row["band"],
                    "truth": int((g, q) in truth),
                    "in_pool": int((g, q) in pool),
                    "angle_pass": int((g, q) in extra),
                    **{k: int((g, q) in found[k]) for k in headers},
                }
            )
        kinds = np.array([r["kind"] for r in z["rows"][n:]])
        bands = np.array([r["band"] for r in z["rows"][n:]])
        hits = {}
        for method, p in found.items():
            tp = np.bincount([q - n for g, q in p & truth], minlength=len(kinds))
            fp = np.bincount([q - n for g, q in p - truth], minlength=len(kinds))
            hits[method] = np.stack([tp, fp], axis=1)
        results[name] = (kinds, bands, hits)
    for name, ds in (
        [(k, [k]) for k in domains]
        + [("external", ["flowers", "textures"])]
        + ([] if confirm else [("all", list(domains))])
    ):
        kinds = np.concatenate([results[k][0] for k in ds])
        bands = np.concatenate([results[k][1] for k in ds])
        hits = {
            m: np.concatenate([results[k][2][m] for k in ds])
            for m in results[domains[0]][2]
        }
        positive = kinds != "negative"

        def measure(m, mask, hits=hits, positive=positive):
            tp, fp = hits[m][mask].sum(axis=0).tolist()
            total = int(positive[mask].sum())
            return {
                "tp": tp,
                "fp": fp,
                "fn": total - tp,
                "precision": round(tp / max(tp + fp, 1), 6),
                "recall": round(tp / max(total, 1), 6),
                "f1": round(2 * tp / max(total + tp + fp, 1), 6),
            }

        for method in headers:
            scores.append(
                {
                    "domain": name,
                    "model": method,
                    **measure(method, np.ones_like(positive)),
                    "unrelated_flagged": int(
                        np.count_nonzero(hits[method][~positive, 1])
                    ),
                }
            )
            for k in (*KINDS, "compound", "2-5", "5-10"):
                mask = (
                    positive & (kinds != "plain")
                    if k == "compound"
                    else (bands == k if "-" in k else kinds == k)
                )
                edits.append(
                    {
                        "domain": name,
                        "model": method,
                        "kind": k,
                        **measure(method, mask),
                    }
                )
        for variant in (*RUNS, "angles"):
            for seed in SEEDS:
                ablations.append(
                    {
                        "domain": name,
                        "variant": variant,
                        "seed": seed,
                        **measure(f"{variant}_{seed}", np.ones_like(positive)),
                    }
                )
        sampled = np.hstack(
            [rng.integers(i * 440, (i + 1) * 440, (2000, 440)) for i in range(len(ds))]
        )

        def bootstrap(m, hits=hits, sampled=sampled, positive=positive):
            tp, fp = hits[m][sampled].sum(axis=1).T
            return 2 * tp / (tp + fp + positive[sampled].sum(axis=1))

        for a, b in [
            ("v5", "old_full"),
            ("v5", "old_lite"),
            ("v5", "core"),
            ("core", "uniform_5101"),
            ("core", "old_lite"),
            ("core", "old_full"),
        ]:
            low, high = np.quantile(bootstrap(a) - bootstrap(b), [0.025, 0.975])
            intervals.append(
                {
                    "domain": name,
                    "model": a,
                    "reference": b,
                    "low": round(low, 6),
                    "high": round(high, 6),
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    for label, records in [
        ("scores", scores),
        ("edits", edits),
        ("ablations", ablations),
        ("pairs", examples),
        ("intervals", intervals),
    ]:
        write_csv(out / (label + ".csv"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "training", "baseline", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    evaluate(a.root, a.training, a.baseline, a.out, a.confirm)
