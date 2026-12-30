"""Cross-domain verification on disjoint pet photographs."""

import json
import sys
from pathlib import Path

from research.phase6.prepare import read
from research.phase12.evaluate import compare, interval
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

OUT = Path(__file__).resolve().parents[1] / "results/phase125"


def evaluate(work):
    rows = read(work / "test")
    labels = truth(rows, 1500)
    assert len(rows) == 1740 and len(labels) == 144
    assert len({r["source"] for r in rows[1500:]}) == 240
    assert all(int(r["source"].split("_")[1]) >= 800 for r in rows[1500:])
    _, _, old, expected = compare(work, rows, labels, 1500, OUT)
    new = scan(work / "new", rows, "consensus")
    assert set(expected) == set(new)
    for k, p in expected.items():
        assert new[k].get("alignment", {}).get("agreement_logit") == p.get(
            "alignment", {}
        ).get("agreement_logit")
    m, d = table(
        "pets",
        rows,
        1500,
        {"precise": set(old), "consensus": set(new)},
        ["all", "band", "kind"],
    )
    write_csv(OUT / "verified.csv", m)
    write_csv(OUT / "pairs.csv", d)
    stats = interval(labels, set(old), set(new), 1500, 240)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
