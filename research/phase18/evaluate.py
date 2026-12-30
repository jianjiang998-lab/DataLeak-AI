"""Separate new candidate sources from better alignment of pre-existing candidates."""

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
from scipy.stats import binomtest

from dataleak import micro, realign, shear
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase12.evaluate import interval, load
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table


def run(work, tag="mixed"):
    cv2.setNumThreads(1)
    rows = read(work / "test")
    n = sum(r["kind"] == "gallery" for r in rows)
    q = len(rows) - n
    assert len({r["source"] for r in rows[n:]}) == q
    target = truth(rows, n)
    a = scan(work / "base", rows, "footprint")
    b = scan(work / "new", rows, "shear")
    assert b == scan(work / "warm", rows, "shear")
    cache = load(work / "warm/findings.json")["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == q
    assert all(b[k] == v for k, v in a.items())
    before, after = [
        set(map(tuple, load(work / (d + ".json")))) for d in ["base", "new"]
    ]
    for d, candidates in [("base", before), ("new", after)]:
        assert (
            len(candidates)
            == load(work / d / "findings.json")["settings"]["adaptive"]["groups"][0][
                "candidates"
            ]
        )
    new = b.keys() - a.keys()
    covered = {j for i, j in a}
    proposals = {(i, j): v for i, j, *v in load(work / "new.windows.json")}
    counts = Counter(j for i, j in proposals)
    assert set(counts) == set(range(n, len(rows))) - covered and set(
        counts.values()
    ) == {12}
    assert after == before | proposals.keys() and new <= proposals.keys()
    assert all(b[k]["review"]["reason"] == "shear" for k in new)
    files = paths(work / "test")
    selected = realign.retry(
        files,
        {"shear": proposals},
        covered,
        budget=12,
        extra_grids={"shear": (shear.GRIDS, shear.ZOOM)},
    )
    checks = micro.check(files, selected, covered)
    methods = {"v16": set(a)}
    funnel = []
    for k in (0, 1, 2, 4, 8, 12):
        subset = [(r, s) for r, s in checks if r["bank_rank"] <= k]
        hits = {(p["a"], p["b"]) for p in realign.decide(subset)}
        additions = {key for t, key in enumerate(proposals) if t % 12 < k}
        candidates = before | additions
        assert hits <= additions
        if k:
            methods[f"top{k}"] = set(a) | hits
        for band in ("all", *sorted({r["band"] for r in rows[n:]})):
            part = {p for p in target if band in ("all", rows[p[1]]["band"])}
            pool = {p for p in candidates if band in ("all", rows[p[1]]["band"])}
            funnel.append(
                {
                    "scope": band,
                    "k": k,
                    "positives": len(part),
                    "candidates": len(pool),
                    "entered": len(part & pool),
                    "tp": len((set(a) | hits) & part),
                    "from_new": len((hits - before) & part),
                    "from_old": len(hits & before & part),
                }
            )
    assert methods["top12"] == set(b)
    metrics, detail = table(tag, rows, n, methods, ["all", "band", "kind"])
    for r in detail:
        key = r["g"], r["q"]
        r.update(before=int(key in before), after=int(key in after))
    out = Path(__file__).resolve().parents[1] / "results/phase18" / tag
    out.mkdir(parents=True, exist_ok=True)
    for key, records in [("verified", metrics), ("pairs", detail), ("stages", funnel)]:
        write_csv(out / (key + ".csv"), records)
    stats = interval(target, set(a), set(b), n, q)
    wins = len(new & target)
    stats.update(
        gained=wins,
        extra_fp=len(new - target),
        exact_p=binomtest(wins, wins, 0.5).pvalue if wins else 1,
    )
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        stats,
        [
            (r["scope"], r["method"], r["tp"], r["fp"])
            for r in metrics
            if r["scope"] == "all" or r["method"] in ("v16", "top12")
        ],
    )
    print(funnel[0], funnel[-4])


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
