"""Compare pre-change and strict soft gates on the identical v0.14.5 trace."""

import json
import sys
from pathlib import Path

from dataleak import soft
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase12.evaluate import interval
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

OUT = Path(__file__).resolve().parents[1] / "results/phase155"


def evaluate(root, full):
    rows = read(root / "test")
    assert len(rows) == 1920 and len({r["source"] for r in rows[1200:]}) == 720
    past = [
        r
        for n, i in [("p145", 1600), ("p15", 2000)]
        for r in read(root.parent / n / "test")[i:]
    ]
    assert not {r["source"] for r in rows[1200:]} & {r["source"] for r in past}
    labels = truth(rows, 1200)
    old = scan(root / "base", rows, "footprint")
    raw = json.loads((root / "base.json").read_text())["align"]
    pool = [
        {**r, "descriptor": kind}
        for kind, batch in zip(("tiny", "micro", "chroma", "fine"), raw, strict=True)
        for r in batch
        if soft.eligible(r)
    ]
    files = paths(root / "test")
    methods = {"original": set(old)}
    for name, strict in [("permissive", False), ("strict", True)]:
        extras = soft.recover(files, pool, {j for i, j in old}, strict=strict)
        methods[name] = set(old) | {(p["a"], p["b"]) for p in extras}
    metrics, detail = table("test", rows, 1200, methods, ["all", "band", "kind"])
    print([(v["scope"], v["method"], v["tp"], v["fp"]) for v in metrics[:6]])
    if not full:
        return
    observed = scan(root / "new", rows, "footprint")
    assert observed == scan(root / "warm", rows, "footprint")
    assert set(observed) == methods["strict"] and all(
        observed[k] == p for k, p in old.items()
    )
    assert all(
        observed[k]["review"]["reason"] == "soft" for k in set(observed) - set(old)
    )
    cache = json.loads((root / "warm/findings.json").read_text())["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == 720
    write_csv(OUT / "verified.csv", metrics)
    write_csv(OUT / "pairs.csv", detail)
    stats = interval(labels, set(old), set(observed), 1200, 720)
    (OUT / "intervals.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), "--full" in sys.argv)
