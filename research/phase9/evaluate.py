"""Evaluate the fallback after freezing its thresholds on a separate development set."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dataleak import chroma, micro
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase7.experiment import N, banks
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase75.evaluate import paired
from research.phase75.features import candidates
from research.phase85.evaluate import primary, table
from research.phase85.sources import canonical

OUT = Path(__file__).resolve().parents[1] / "results/phase9"


def indices(records):
    return {(r["a"], r["b"]): r for r in records}


def proposals(folder, tag, k, angles):
    with np.load(folder / (tag + ".npz")) as z:
        return set(micro.windows(z["scores"], z["loc"], N, k, angles))


def replay(work, base, name):
    folder = work / name
    root = folder if name == "test" else base / "p85/dev"
    old = base / "p6"
    rows = read(old)[:N] + read(root)
    files = paths(old)[:N] + paths(root)
    labels = truth(rows, N)
    assert len(rows) == N + 624 and len(labels) == 480
    if name == "test":
        seen = {
            canonical(r["source"])
            for tag in ("p85/dev", "p85/test", "p85/real", "p85/confirm", "p85/screens")
            for r in read(base / tag)
            if r["kind"] != "gallery"
        }
        assert not {canonical(r["source"]) for r in rows[N:]} & seen
    base_pairs = candidates(root, root)
    registered = {p["b"] for p in base_pairs if p["kind"] == "rectified"}
    prev = [
        r
        for r in json.loads((root / "align.json").read_text())
        if r["q"] not in registered
    ]
    control = micro.extend(
        files, base_pairs, prev, json.loads((root / "micro.json").read_text())
    )
    covered = {p["b"] for p in control}
    proposals85, small = banks(root, root)
    rgb = proposals(root, "micro", 8, micro.ANGLES)
    initial = proposals85 | small.keys() | rgb
    extra = proposals(folder, "chroma", chroma.K, chroma.ANGLES)
    short = proposals(folder, "chroma", 8, chroma.ANGLES)
    extended = initial | {(i, j) for i, j in extra if j not in covered}
    matches = json.loads((folder / "chroma.json").read_text())
    checked = micro.check(
        files, [{**r, "descriptor": "chroma"} for r in matches], covered
    )
    final = indices(chroma.disambiguate(control))
    old_pairs = indices(control)
    relaxed = set(final) | indices(micro.rescue(checked)).keys()
    budget8 = (
        set(final)
        | indices(
            chroma.accept((r, s) for r, s in checked if (r["g"], r["q"]) in short)
        ).keys()
    )
    final.update(indices(chroma.accept(checked)))
    methods = {
        "micro": set(old_pairs),
        "relaxed": relaxed,
        "top8": budget8,
        "robust": set(final),
        "regular": primary(final),
    }
    metrics, details = table(name, rows, N, methods, ["all", "band", "kind"])
    channels = {"micro": initial, "robust": extended, "rgb@8": rgb, "chroma@8": short}
    counts = []
    for row in details:
        for key, bank in channels.items():
            row[key + "_candidate"] = int((row["g"], row["q"]) in bank)
    for scope in ["all", *sorted({r[k] for r in rows[N:] for k in ["kind", "band"]})]:
        ids = {
            j
            for j, r in enumerate(rows[N:], N)
            if scope in ("all", r["band"], r["kind"])
        }
        target = {(i, j) for i, j in labels if j in ids}
        for key, bank in channels.items():
            counts.append(
                {
                    "dataset": name,
                    "scope": scope,
                    "method": key,
                    "candidates": sum(j in ids for i, j in bank),
                    "found": len(bank & target),
                    "total": len(target),
                }
            )
    print(
        name,
        [
            (r["scope"], r["method"], r["tp"], r["fp"])
            for r in metrics
            if r["scope"] == "all" or r["method"] == "robust"
        ],
        flush=True,
    )
    print(
        Counter(rows[j]["kind"] for i, j in (set(final) - set(old_pairs)) & labels),
        flush=True,
    )
    return (
        metrics,
        details,
        counts,
        paired(labels, set(old_pairs), set(final), rows[N:]),
    )


def real(work, base, out):
    results = []
    pairs = []
    for name in ("confirm", "validation"):
        root = base / "p85" if name == "confirm" else work
        rows = read(root / name)
        a = scan(root / (name + "85"), rows, "micro")
        b = scan(work / (name + "90"), rows, "robust")
        if name == "validation":
            warm = work / "validation90-warm"
            assert b == scan(warm, rows, "robust")
            meta = json.loads((warm / "findings.json").read_text())["settings"]["cache"]
            assert (
                meta["reused_queries"] == len(rows) - 1000
                and not meta["encoded_images"]
            )
        m, d = table(
            name, rows, 1000, {"micro": set(a), "robust": set(b)}, ["all", "band"]
        )
        results.extend(m)
        pairs.extend(d)
    write_csv(out / "real.csv", results)
    write_csv(out / "real_pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--real", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.real:
        real(args.work, args.base, args.out)
    else:
        r, d, c, ci = zip(
            *(replay(args.work, args.base, name) for name in ["dev", "test"]),
            strict=True,
        )
        for tag, groups in [("verified", r), ("pairs", d), ("retrieval", c)]:
            write_csv(args.out / (tag + ".csv"), [x for group in groups for x in group])
        (args.out / "intervals.json").write_text(
            json.dumps(dict(zip(["dev", "test"], ci, strict=True)), indent=2) + "\n"
        )
