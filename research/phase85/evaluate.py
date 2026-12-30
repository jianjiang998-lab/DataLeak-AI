"""Source-level metrics. Candidate inclusion and verified matches are reported separately."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak import micro, priority, retrieval, tiny
from research.phase6.dino import paths
from research.phase6.evaluate import summary
from research.phase6.prepare import read
from research.phase7.experiment import N, banks
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase75.evaluate import paired
from research.phase75.features import candidates

from .prepare import BANDS

OUT = Path(__file__).resolve().parents[1] / "results/phase85"


def primary(pairs):
    return {key for key, p in pairs.items() if not p.get("review", {}).get("reason")}


def table(name, rows, n, methods, columns):
    labels = truth(rows, n)
    metrics = []
    details = []
    for key in columns:
        values = ["all"] if key == "all" else sorted({r[key] for r in rows[n:]})
        for value in values:
            ids = {
                j
                for j, row in enumerate(rows[n:], n)
                if key == "all" or row[key] == value
            }
            target = {(i, j) for i, j in labels if j in ids}
            if not target:
                continue
            absent = ids - {j for i, j in target}
            for method, hits in methods.items():
                sel = {(i, j) for i, j in hits if j in ids}
                metrics.append(
                    dict(
                        dataset=name,
                        **summary(value, method, sel, target),
                        queries=len(ids),
                        absent=len(absent),
                        false_queries=len(absent & {j for i, j in sel}),
                    )
                )
    for i, j in sorted(labels.union(*methods.values())):
        details.append(
            dict(
                dataset=name,
                g=i,
                q=j,
                band=rows[j]["band"],
                kind=rows[j]["kind"],
                truth=int((i, j) in labels),
                **{key: int((i, j) in hits) for key, hits in methods.items()},
            )
        )
    return metrics, details


def evaluate(work, old, name):
    root = work / name
    rows = read(old)[:N] + read(root)
    labels = truth(rows, N)
    assert len(labels) == 480 and len(rows) == N + 624
    files = paths(old)[:N] + paths(root)
    base = candidates(root, root)
    prev = json.loads((root / "align.json").read_text())
    registered = {p["b"] for p in base if p["kind"] == "rectified"}
    prev = [r for r in prev if r["q"] not in registered]
    standard, small = banks(root, root)
    proposed = standard | small.keys()
    methods = {}
    ranks = {}
    with np.load(root / "neighbors.npz") as z:
        for tag in ("trained", "patch", "tile", "global"):
            ranks[tag] = z[tag]
    ranks["projected"] = np.load(root / "projected.npy")

    def pairs(items):
        return {(p["a"], p["b"]): p for p in items}

    control = pairs(priority.prioritize(files, base))
    methods["priority"] = set(control)
    methods["regular80"] = primary(control)
    methods["filtered"] = {(i, j) for (i, j), p in control.items() if micro.keep(p)}
    channels = {"priority": proposed}
    for tag in ("raw_rgb", "micro"):
        with np.load(root / (tag + ".npz")) as z:
            ranks[tag] = retrieval.top(z["scores"].max(1), 32)
            extra = micro.windows(z["scores"], z["loc"], N)
        channels[tag] = proposed | extra.keys()
        aligned = json.loads((root / (tag + ".json")).read_text())
        old_chooser = pairs(tiny.choose(aligned, {j for i, j in control}))
        methods[tag + "_simple"] = set(control) | old_chooser.keys()
        result = pairs(micro.extend(files, base, prev, aligned))
        methods[tag] = set(result)
        if tag == "micro":
            methods["regular85"] = primary(result)
    for tag, idx in ranks.items():
        for k in (1, 8, 32):
            channels[f"{tag}@{k}"] = {
                (int(i), N + j) for j, ids in enumerate(idx) for i in ids[:k]
            }
    cmetrics = []
    for band in ["all", *BANDS]:
        sel = {
            j for j, r in enumerate(rows[N:], N) if band == "all" or r["band"] == band
        }
        target = {(i, j) for i, j in labels if j in sel}
        for method, pool in channels.items():
            hits = len(target & pool)
            cmetrics.append(
                {
                    "dataset": name,
                    "band": band,
                    "method": method,
                    "found": hits,
                    "total": len(target),
                    "recall": round(hits / len(target), 6),
                    "candidates": sum(j in sel for i, j in pool),
                }
            )
    metrics, details = table(name, rows, N, methods, ["all", "band", "kind"])
    for row in details:
        for key in ("priority", "raw_rgb", "micro"):
            row[key + "_candidate"] = int((row["g"], row["q"]) in channels[key])
    ci = paired(labels, methods["priority"], methods["micro"], rows[N:])
    for m in metrics:
        if m["scope"] == "all" or (
            m["scope"] in BANDS and m["method"] in ("priority", "micro")
        ):
            print(
                name,
                m["scope"],
                m["method"],
                m["tp"],
                m["fp"],
                m["false_queries"],
                flush=True,
            )
    return metrics, details, cmetrics, ci


def real(work, names, out):
    results = []
    pairs = []
    for name in names:
        rows = read(work / name)
        a = scan(work / (name + "80"), rows, "priority")
        b = scan(work / (name + "85"), rows, "micro")
        if name in ("screens", "real"):
            warm = work / (name + "85-warm")
            if (work / (name + "85-reuse")).exists():
                warm = work / (name + "85-reuse")
            assert b == scan(warm, rows, "micro")
            meta = json.loads((warm / "findings.json").read_text())["settings"]["cache"]
            assert (
                meta["reused_queries"] == len(rows) - 1000
                and not meta["encoded_images"]
            )
        m, d = table(
            name, rows, 1000, {"priority": set(a), "micro": set(b)}, ["all", "band"]
        )
        results.extend(m)
        pairs.extend(d)
    write_csv(out / "real.csv", results)
    write_csv(out / "real_pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--real", nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.real:
        real(args.work, args.real, args.out)
    else:
        r, d, c, ci = zip(
            *(evaluate(args.work, args.old, name) for name in ["dev", "test"]),
            strict=True,
        )
        for tag, groups in [("verified", r), ("pairs", d), ("retrieval", c)]:
            write_csv(args.out / (tag + ".csv"), [x for group in groups for x in group])
        (args.out / "intervals.json").write_text(
            json.dumps(dict(zip(["dev", "test"], ci, strict=True)), indent=2) + "\n"
        )
