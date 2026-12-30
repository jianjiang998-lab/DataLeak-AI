"""Evaluate the frozen spatial check independently of the source decision."""

import sys
from pathlib import Path

from dataleak import guard
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import summarize
from research.phase235.evaluate import checked_scan, reconstruct

OUT = Path(__file__).resolve().parents[1] / "results/phase24"


def legacy(files, pair):
    if (
        pair["kind"] == "tiny"
        and pair.get("review", {}).get("reason") != "soft"
        and pair["alignment"]["detail"] >= 0.90
    ):
        return True
    return not guard.ambiguous(files, pair)


def compare(work, name):
    rows, base, new, entry, extra, raw = checked_scan(work)
    before, prior = reconstruct(work, base, entry, extra, raw, legacy)
    files = paths(work / "test")
    strict = {k: p for k, p in prior.items() if not guard.ambiguous(files, p)}
    if name == "coco":
        assert prior == new
    else:
        saved = load(work / "new.before.json")
        assert {(p["a"], p["b"]): p for p in saved} == before
        assert new == strict
    methods = {"v195": base, "extra5": prior, "spatial": strict}
    summarize(
        OUT / name,
        name,
        rows,
        800,
        load(work / "geometry.json"),
        methods,
        entry | extra,
        entries={"v195": entry, "extra5": entry | extra, "spatial": entry | extra},
    )


if __name__ == "__main__":
    for folder, group in [("p235", "coco"), ("p245", "stress")]:
        compare(Path(sys.argv[1]) / folder, group)
