"""Evaluate the marginal gain of the second shortlist with original competing matches."""

import sys
from pathlib import Path

import numpy as np

from dataleak import guard, native
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import summarize
from research.phase65.evaluate import read, scan, truth

from .dense import select

OUT = Path(__file__).resolve().parents[1] / "results/phase23"


def evaluate(work, name):
    dest = work.parent / "p23" / work.name
    files, rows = paths(work / "test"), read(work / "test")
    target = truth(rows, 800)
    geometry = load(work / "geometry.json")
    raw = load(work / "new.json")
    entry = set(map(tuple, raw["entry"]))
    previous = scan(work / "base", rows, "shear")
    ref = scan(work / "new", rows, "native")
    checked = {k: v for k, v in ref.items() if not guard.ambiguous(files, v)}
    extra = load(dest / "extra.json")
    with np.load(dest / "dense.npz") as data:
        assert np.isfinite(data["scores"]).all()
        ids = data["ids"].tolist()
        assert ids == sorted(set(range(800, len(files))) - {j for i, j in ref})
        options = {k: set(select(data["scores"], ids, entry, k)) for k in (1, 3, 5, 10)}
    assert options[10] == set(map(tuple, extra["extra"])) and not options[10] & entry
    methods = {"v195": previous, "guard": checked}
    for k, added in options.items():
        records = [r for r in raw["records"] if r[0]["q"] in ids] + [
            r for r in extra["records"] if (r[0]["g"], r[0]["q"]) in added
        ]
        hits = {
            (p["a"], p["b"]): p
            for p in native.decide(records)
            if (p["a"], p["b"]) in added and not guard.ambiguous(files, p)
        }
        methods[f"extra{k}"] = checked | hits
        print(
            name,
            k,
            "extra",
            len(added),
            "entered",
            len(added & target),
            "found",
            len(hits.keys() & target),
            "wrong",
            len(hits.keys() - target),
            flush=True,
        )
    summarize(
        OUT / name,
        name,
        rows,
        800,
        geometry,
        methods,
        entry | options[10],
        entries={
            "v195": entry,
            "guard": entry,
            **{f"extra{k}": entry | added for k, added in options.items()},
        },
    )


if __name__ == "__main__":
    for folder, group in [("p21", "flowers"), ("p215", "pets"), ("p22", "scenes")]:
        evaluate(Path(sys.argv[1]) / folder, group)
