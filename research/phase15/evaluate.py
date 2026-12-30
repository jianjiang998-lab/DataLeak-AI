"""Check that the smooth-crop path only adds to unchanged v0.14.5 pairs."""

import json
import sys
from pathlib import Path

from scipy.stats import binomtest

from dataleak import soft
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase12.evaluate import interval
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

OUT = Path(__file__).resolve().parents[1] / "results/phase15"


def load(p):
    return json.loads(p.read_text())


def replay(work):
    rows = read(work / "test")
    assert len(rows) == 2600 and len({r["source"] for r in rows[2000:]}) == 600
    assert not {r["source"] for r in rows[2000:]} & {
        r["source"] for r in read(work.parent / "p145/test")[1600:]
    }
    target = truth(rows, 2000)
    old = scan(work / "baseline", rows, "footprint")
    raw = load(work / "baseline.json")["align"]
    eligible = [
        {**r, "descriptor": channel}
        for channel, batch in zip(["tiny", "micro", "chroma", "fine"], raw, strict=True)
        for r in batch
        if soft.eligible(r)
    ]
    extra = list(
        soft.recover(paths(work / "test"), eligible, {j for i, j in old}, strict=False)
    )
    added = {(p["a"], p["b"]): p for p in extra}
    print(
        "eligible",
        len(eligible),
        "extra",
        len(added),
        "true",
        len(set(added) & target),
        "wrong",
        len(set(added) - target),
    )
    return rows, target, old, added


def run(work):
    rows, target, old, added = replay(work)
    new = scan(work / "new", rows, "footprint")
    assert new == scan(work / "warm", rows, "footprint")
    assert new.keys() == old.keys() | added.keys()
    assert all(new[k] == p for k, p in old.items())
    assert all(
        new[k]["alignment"]["smooth_score"] == v["alignment"]["smooth_score"]
        and new[k]["review"]["reason"] == "soft"
        for k, v in added.items()
    )
    cache = load(work / "warm/findings.json")["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == 600
    counts = [
        load(work / d / "findings.json")["settings"]["adaptive"]["groups"][0]
        for d in ["baseline", "new"]
    ]
    assert counts[0]["candidates"] == counts[1]["candidates"]
    metrics, pairs = table(
        "test",
        rows,
        2000,
        {"before": set(old), "after": set(new)},
        ["all", "kind", "band"],
    )
    write_csv(OUT / "verified.csv", metrics)
    write_csv(OUT / "pairs.csv", pairs)
    x = interval(target, set(old), set(new), 2000, 600)
    hits = len(set(added) & target)
    x.update(exact_p=binomtest(hits, hits, 0.5).pvalue if hits else 1.0, groups=counts)
    (OUT / "summary.json").write_text(json.dumps(x, indent=2) + "\n")
    print([(r["scope"], r["tp"], r["fp"]) for r in metrics], x["delta_recall"])


if __name__ == "__main__":
    (replay if "--replay" in sys.argv else run)(Path(sys.argv[1]))
