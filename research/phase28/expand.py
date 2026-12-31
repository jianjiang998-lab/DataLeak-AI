"""Keep the first five slots. Compare two extra slots on unresolved queries."""

import sys
from pathlib import Path

import cv2
import numpy as np

from dataleak import guard, native, peak
from dataleak.rescue import select
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import positions
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, truth


def replay(base, folder, name, device):
    work = base / folder
    files = paths(work / "test")
    rows = read(work / "test")
    labels = truth(rows, 800)
    geo = load(work / "geometry.json")
    raw = load(work / "new.json")
    entry = set(map(tuple, raw["entry"]))
    prior = set(map(tuple, raw["extra"]))
    ids = sorted({j for i, j in prior})
    values = []
    for size in (192, 156, 238):
        with np.load(base / "p26" / folder / f"{size}.npz") as data:
            assert data["ids"].tolist() == ids
            values.append(data["scores"])
    set_ids = set(ids)
    old = [r for r in raw["records"] if r[0]["q"] in set_ids]
    before = [p for p in native.decide(old) if (p["a"], p["b"]) in prior]
    covered = {p["b"] for p in before}
    mask = np.array([j not in covered for j in ids])
    remaining = np.array(ids)[mask].tolist()
    options = {"native": set()}
    for method, score in zip(
        ("192", "156", "238", "alt"), [*values, np.maximum(*values[1:])], strict=True
    ):
        options[method] = set(select(score[mask], remaining, entry | prior, 2))
    novel = sorted(set.union(*options.values()))
    print(name, len(novel), "extra pairs to verify", flush=True)
    cv2.setNumThreads(1)
    extra = []
    for offset in range(0, len(novel), 512):
        found = native.locate(files, novel[offset : offset + 512], device)
        extra.extend(
            native.measure(files, native.candidates(files, found, limit=5, starts=4))
        )
    results = []
    for mode, added in options.items():
        assert not (entry | prior) & added
        records = old + [r for r in extra if (r[0]["g"], r[0]["q"]) in added]
        new = [p for p in native.decide(records) if (p["a"], p["b"]) in added]
        hits = {
            (p["a"], p["b"]): p
            for p in before + new
            if not guard.ambiguous(files, p) and not peak.ambiguous(files, p)
        }
        errors = positions(rows, labels, geo, hits)
        correct = {k for k, v in errors.items() if v <= 0.10}
        small = {k for k in labels if rows[k[1]]["band"] == "0.10-0.13"}
        shortlist = entry | prior | added
        results.append(
            {
                "dataset": name,
                "mode": mode,
                "positive": len(labels),
                "extra": len(added),
                "recalled": len(labels & shortlist),
                "small_recalled": len(shortlist & small),
                "correct": len(correct),
                "small_correct": len(correct & small),
                "wrong_source": len(hits.keys() - labels),
                "wrong_location": len(errors) - len(correct),
            }
        )
        print(results[-1], flush=True)
    return results


if __name__ == "__main__":
    out = []
    for folder, name in [("p235", "coco"), ("p245", "stress"), ("p255", "scenes")]:
        out.extend(replay(Path(sys.argv[1]), folder, name, sys.argv[2]))
        write_csv(Path(sys.argv[3]), out)
