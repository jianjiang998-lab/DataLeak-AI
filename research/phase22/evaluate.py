"""Compare rejection on two development groups and a fresh scene challenge."""

import sys
from pathlib import Path

from dataleak import guard
from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase21.evaluate import summarize
from research.phase65.evaluate import read, scan

OUT = Path(__file__).resolve().parents[1] / "results/phase22"


def compare(work, name):
    files, rows = paths(work / "test"), read(work / "test")
    assert [str(p.relative_to(work / "test/images")) for p in files] == [
        r["path"] for r in rows
    ]
    old = scan(work / "base", rows, "shear")
    ref = scan(work / ("ref" if name == "scenes" else "new"), rows, "native")
    checked = {k: v for k, v in ref.items() if not guard.ambiguous(files, v)}
    raw = load(work / "new.json")
    entry = set(map(tuple, raw["entry"]))
    assert entry == set(map(tuple, load(work / "base.json")["entry"]))
    if name == "scenes":
        assert raw == load(work / "ref.json")
        assert (
            checked
            == scan(work / "new", rows, "native")
            == scan(work / "warm", rows, "native")
        )
        settings = load(work / "warm/findings.json")["settings"]["cache"]
        assert (
            settings["encoded_images"] == 0
            and settings["reused_queries"] == len(rows) - 800
        )
    summarize(
        OUT / name,
        name,
        rows,
        800,
        load(work / "geometry.json"),
        {"v195": old, "native": ref, "guard": checked},
        entry,
    )
    return checked


if __name__ == "__main__":
    for folder, group in [("p21", "flowers"), ("p215", "pets"), ("p22", "scenes")]:
        compare(Path(sys.argv[1]) / folder, group)
