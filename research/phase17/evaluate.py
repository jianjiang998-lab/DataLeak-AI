"""Paired regression on a common real-world gallery, including absent sources."""

import json
import sys
from pathlib import Path

from scipy.stats import binomtest

from research.phase6.prepare import read
from research.phase12.evaluate import interval, load
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

from .prepare import SETS, scene

OUT = Path(__file__).resolve().parents[1] / "results/phase17"


def run(work):
    rows = read(work / "test")
    queries = rows[2000:]
    assert len({r["source"] for r in queries}) == len(queries) == 1189
    history = [r for name in SETS for r in read(work.parent / name)[1000:]]
    extra = [r for r in queries if r["band"] == "extra"]
    assert len(extra) == 43 and not {r["source"] for r in extra} & {
        scene(r["source"]) for r in history
    }
    target = truth(rows, 2000)
    assert len(target) == 756
    assert {j for i, j in target} == {
        j for j, r in enumerate(rows) if r["kind"] == "present"
    }
    a = scan(work / "base", rows, "robust")
    b = scan(work / "new", rows, "footprint")
    assert b == scan(work / "warm", rows, "footprint")
    cache = load(work / "warm/findings.json")["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == len(queries)
    methods = {
        "robust": set(a),
        "regular": {k for k, v in b.items() if not v.get("review", {}).get("reason")},
        "v16": set(b),
    }
    metrics, detail = table("real", rows, 2000, methods, ["all", "band"])
    write_csv(OUT / "verified.csv", metrics)
    write_csv(OUT / "pairs.csv", detail)
    stats = interval(target, set(a), set(b), 2000, len(queries))
    wins = len((target & b.keys()) - a.keys())
    losses = len((target & a.keys()) - b.keys())
    stats.update(
        gained=wins,
        lost=losses,
        removed_repeat_queries=len(history) + len(extra) - len(queries),
        exact_p=binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1,
    )
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        stats,
        [
            (r["scope"], r["method"], r["tp"], r["fp"], r["false_queries"])
            for r in metrics
        ],
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
