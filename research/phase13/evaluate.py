"""Frozen version stress test with only texture distractors."""

import json
import sys
from pathlib import Path

from research.phase6.prepare import read
from research.phase12.evaluate import interval
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

OUT = Path(__file__).resolve().parents[1] / "results/phase13"


def evaluate(work):
    rows = read(work / "test")
    labels = truth(rows, 1000)
    assert len(rows) == 1360 and len(labels) == 120
    assert len({r["source"] for r in rows[1000:]}) == 360
    assert all(r["source"].startswith("textures_") for r in rows)
    old = scan(work / "robust", rows, "robust")
    new = scan(work / "consensus", rows, "consensus")
    primary = {k for k, p in new.items() if not p.get("review", {}).get("reason")}
    prior = {k for k, p in old.items() if not p.get("review", {}).get("reason")}
    m, d = table(
        "textures",
        rows,
        1000,
        {
            "robust": set(old),
            "consensus": set(new),
            "old_primary": prior,
            "new_primary": primary,
        },
        ["all", "band", "kind"],
    )
    write_csv(OUT / "verified.csv", m)
    write_csv(OUT / "pairs.csv", d)
    stats = interval(labels, set(old), set(new), 1000, 360)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(m[:4], stats)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
