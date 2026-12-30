"""Compare normalized geometry only after scanning. The evaluation points lie in the central 60%."""

import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataleak import chroma, joint, micro, shear, tiny
from research.phase12.evaluate import load
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, scan, truth

GRIDS = {
    "micro": micro.GRIDS,
    "fine": joint.FINE,
    "chroma": chroma.GRIDS,
    "tiny": tiny.GRIDS,
    "shear": shear.GRIDS,
}
BOX = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
POINTS = np.float32([[x, y] for y in [0.2, 0.5, 0.8] for x in [0.2, 0.5, 0.8]])
OUT = Path(__file__).resolve().parents[1] / "results/phase21"


def error(quad, H):
    transform = cv2.getPerspectiveTransform(BOX, np.float32(quad))
    estimated = cv2.perspectiveTransform(POINTS[None], transform)[0]
    points = cv2.perspectiveTransform(estimated[None], np.linalg.inv(H))[0]
    return float(np.median(np.linalg.norm(points - POINTS, axis=1)))


def center(loc, grids, H):
    size, x, y = tiny.position(loc, grids)
    u, v, z = np.linalg.solve(H, [(x + 2) / size, (y + 2) / size, 1])
    return np.hypot(u / z - 0.5, v / z - 0.5)


def inspect(work, name, n=800):
    root = work / "historical" if name == "dev" else work
    rows = read(root / "test")
    target = truth(rows, n)
    old = scan(work / name, rows, "shear")
    meta = load(work / name / "findings.json")["settings"]["adaptive"]["groups"][0]
    raw = load(work / (name + ".json"))
    labels = load(root / "geometry.json")
    entry = set(map(tuple, raw["entry"]))
    assert len(entry) == meta["candidates"]
    if name == "dev":
        assert old == scan(work.parent / "p20/new", rows, "shear")
        assert entry == set(map(tuple, load(work.parent / "p20/new.json")))
    matrices = {key: np.asarray(labels[rows[key[1]]["source"]]) for key in target}
    window = defaultdict(dict)
    alignment = defaultdict(list)
    checks = defaultdict(list)
    for channel, items in raw["banks"].items():
        for i, j, loc, theta, score in items:
            if (i, j) in target:
                window[i, j][channel] = center(loc, GRIDS[channel], matrices[i, j])
    for tag, group in [("align", alignment), ("checks", checks)]:
        for r in raw[tag]:
            k = r["g"], r["q"]
            if k in target:
                group[k].append(error(r["quad"], matrices[k]))
    data = []
    for key in sorted(target):
        i, j = key
        seed = min(window[key].values(), default=999)
        rawerr = min(alignment[key], default=999)
        fineerr = min(checks[key], default=999)
        p = old.get(key, {})
        region = p.get("alignment") or p.get("registration")
        reported = error(region["quad"], matrices[key]) if region else 999
        phase = (
            "matched"
            if p
            else "outside"
            if key not in entry
            else "verified_out"
            if fineerr <= 0.10
            else "before_check"
            if rawerr <= 0.1
            else "near"
            if seed <= 0.30
            else "far"
        )
        data.append(
            {
                "g": i,
                "q": j,
                "band": rows[j]["band"],
                "kind": rows[j]["kind"],
                "stage": phase,
                "seed_error": round(seed, 5),
                "aligned_error": round(rawerr, 5),
                "checked_error": round(fineerr, 5),
                "final_error": round(reported, 5),
            }
        )
    for band in ["all", *sorted({r["band"] for r in data})]:
        group = [r for r in data if band in ("all", r["band"])]
        print(
            band,
            {
                t: sum(r["stage"] == t for r in group)
                for t in [
                    "outside",
                    "far",
                    "near",
                    "before_check",
                    "verified_out",
                    "matched",
                ]
            },
            "bad loc",
            sum(r["stage"] == "matched" and r["final_error"] > 0.1 for r in group),
        )
    write_csv(OUT / (name + "_geometry.csv"), data)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), sys.argv[2])
