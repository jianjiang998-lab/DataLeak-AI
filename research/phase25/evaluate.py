"""Measure the incremental cost and benefit of rejecting competing translations."""

import sys
from pathlib import Path

from dataleak import guard, peak
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import summarize
from research.phase24.evaluate import legacy
from research.phase235.evaluate import checked_scan, reconstruct

OUT = Path(__file__).resolve().parents[1] / "results/phase25"


def compare(work, name):
    rows, base, new, entry, extra, raw = checked_scan(work)
    before, previous = reconstruct(work, base, entry, extra, raw, legacy)
    files = paths(work / "test")
    spatial = {k: p for k, p in previous.items() if not guard.ambiguous(files, p)}
    final = {k: p for k, p in spatial.items() if not peak.ambiguous(files, p)}
    if name != "coco":
        saved = load(work / "new.before.json")
        assert {(p["a"], p["b"]): p for p in saved} == before
    assert new == {"coco": previous, "stress": spatial, "scenes": final}[name]
    methods = {"v195": base, "extra5": previous, "spatial": spatial, "peak": final}
    summarize(
        OUT / name,
        name,
        rows,
        800,
        load(work / "geometry.json"),
        methods,
        entry | extra,
        entries={m: entry if m == "v195" else entry | extra for m in methods},
    )


if __name__ == "__main__":
    for folder, group in [("p235", "coco"), ("p245", "stress"), ("p255", "scenes")]:
        compare(Path(sys.argv[1]) / folder, group)
