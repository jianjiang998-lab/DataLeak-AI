"""Compare actual scanner outputs with a trace replay on the strict COCO panel."""

import sys
from pathlib import Path

from dataleak import guard, native
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import summarize
from research.phase21.prepare import BANDS
from research.phase65.evaluate import read, scan, truth

OUT = Path(__file__).resolve().parents[1] / "results/phase235"


def checked_scan(work):
    rows = read(work / "test")
    n = 800
    target = truth(rows, n)
    assert len(rows) - n == len(target) * 2 == len({r["source"] for r in rows[n:]})
    for row in rows[n:]:
        lo, hi = BANDS[row["band"]]
        assert lo <= float(row["area"]) < hi
    base = scan(work / "base", rows, "shear")
    new = scan(work / "new", rows, "native")
    assert new == scan(work / "warm", rows, "native")
    settings = load(work / "warm/findings.json")["settings"]["cache"]
    assert (
        settings["reused_queries"] == len(rows) - n and settings["encoded_images"] == 0
    )
    raw = load(work / "new.json")
    entry = set(map(tuple, raw["entry"]))
    extra = set(map(tuple, raw["extra"]))
    assert entry == set(map(tuple, load(work / "base.json")["entry"]))
    assert not entry & extra and base.keys() <= entry and new.keys() <= entry | extra
    assert (
        len(entry | extra)
        == load(work / "new/findings.json")["settings"]["adaptive"]["groups"][0][
            "candidates"
        ]
    )
    assert all(
        bool(p.get("alignment", {}).get("supplemental")) == (k in extra)
        for k, p in new.items()
    )
    return rows, base, new, entry, extra, raw


def reconstruct(work, base, entry, extra, raw, allow):
    files = paths(work / "test")
    first = [r for r in raw["records"] if (r[0]["g"], r[0]["q"]) in entry]
    initial = base | {(p["a"], p["b"]): p for p in native.decide(first)}
    ids = set(range(800, len(files))) - {j for i, j in initial}
    assert len(ids) * 5 == len(extra) and all(j in ids for i, j in extra)
    combined = [r for r in raw["records"] if r[0]["q"] in ids]
    rescued = {
        (p["a"], p["b"]): p
        for p in native.decide(combined)
        if (p["a"], p["b"]) in extra
    }
    for p in rescued.values():
        p["alignment"]["supplemental"] = True
    before = initial | rescued
    final = {k: v for k, v in before.items() if allow(files, v)}
    return before, final


def evaluate(work):
    rows, base, new, entry, extra, raw = checked_scan(work)
    _, replayed = reconstruct(
        work, base, entry, extra, raw, lambda f, p: not guard.ambiguous(f, p)
    )
    assert replayed == new
    methods = {
        "v195": base,
        "guard": {k: p for k, p in new.items() if k in entry},
        "extra5": new,
    }
    summarize(
        OUT / "coco",
        "coco",
        rows,
        800,
        load(work / "geometry.json"),
        methods,
        entry | extra,
        entries={"v195": entry, "guard": entry, "extra5": entry | extra},
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
