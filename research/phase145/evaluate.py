"""Attribute each miss to the last successful stage and verify production decisions."""

import json
import sys
from pathlib import Path

import numpy as np

from dataleak import footprint
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase12.evaluate import interval
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

from .collect import inputs

OUT = Path(__file__).resolve().parents[1] / "results/phase145"


def replay(work, name):
    n = 1600 if name == "ref" else 1000
    root, checks = inputs(work.parent, work, name)
    rows = read(root / "test")
    labels = truth(rows, n)
    old = scan(work / name, rows, "consensus")
    if name == "dev":
        assert old == scan(root / "consensus", rows, "consensus")
    with np.load(work / (name + ".npz")) as features:
        local = features["local"]
        scores = footprint.logits(local, features["agreement"], checks)
    new = footprint.select(
        paths(root / "test"), list(old.values()), checks, local, scores
    )
    results = {(p["a"], p["b"]): p for p in new}
    assert len(results) == len(new)
    return rows, n, labels, old, results


def funnel(work, name, rows, n, labels, old, new):
    raw = json.loads((work / (name + ".json")).read_text())
    windows = {(i, j) for batch in raw["windows"] for i, j, *_ in batch}
    initial = json.loads((work / (name + "-initial.json")).read_text())
    entry = windows | set(map(tuple, raw["initial"])) | set(map(tuple, initial))
    meta = json.loads((work / name / "findings.json").read_text())["settings"][
        "adaptive"
    ]["groups"][0]
    assert len(entry) == meta["candidates"] and set(old) <= entry
    registered = {(r["g"], r["q"]) for batch in raw["align"] for r in batch}
    checked = {(r["row"]["g"], r["row"]["q"]) for r in raw["checks"]}
    assert checked <= registered <= windows
    assert (set(new) - set(old)) <= checked
    info = []
    for group in ["all", *sorted({r["band"] for r in rows[n:]})]:
        targets = {(i, j) for i, j in labels if group in ("all", rows[j]["band"])}
        missed = targets - old.keys()
        info.append(
            {
                "dataset": name,
                "scope": group,
                "positives": len(targets),
                "entered": len(targets & entry),
                "before": len(targets & old.keys()),
                "outside": len(missed - entry),
                "no_local_window": len((missed & entry) - windows),
                "no_alignment": len((missed & windows) - registered),
                "precheck": len((missed & registered) - checked),
                "rejected": len(missed & checked),
                "added": len(missed & new.keys()),
                "lost": len((targets & old.keys()) - new.keys()),
                "after": len(targets & new.keys()),
            }
        )
    return info


def evaluate(work, full):
    metrics = []
    details = []
    counts = []
    for name, out in [("dev", "recheck"), ("ref", "new")]:
        rows, n, labels, a, b = replay(work, name)
        if full:
            actual = scan(work / out, rows, "footprint")
            assert set(actual) == set(b)
            for k, p in b.items():
                assert p.get("alignment", {}).get("footprint_logit") == actual[k].get(
                    "alignment", {}
                ).get("footprint_logit")
            if name == "ref":
                assert actual == scan(work / "warm", rows, "footprint")
                meta = json.loads((work / "warm/findings.json").read_text())[
                    "settings"
                ]["cache"]
                assert meta["encoded_images"] == 0 and meta["reused_queries"] == 576
        counts.extend(funnel(work, name, rows, n, labels, a, b))
        for row in rows[n:]:
            row["domain"] = row["source"].split("_")[0]
        m, d = table(
            name,
            rows,
            n,
            {"consensus": set(a), "footprint": set(b)},
            ["all", "band", "kind", "domain"],
        )
        print(
            name,
            [(x["scope"], x["tp"], x["fp"]) for x in m[:8]],
            counts[-3],
            flush=True,
        )
        metrics.extend(m)
        details.extend(d)
        if name == "ref" and full:
            summary = interval(labels, set(a), set(b), n, len(rows) - n)
            (OUT / "intervals.json").write_text(json.dumps(summary, indent=2) + "\n")
    if full:
        rows = read(work.parent / "p11/field")
        a = scan(work.parent / "p135/field", rows, "consensus")
        b = scan(work / "field", rows, "footprint")
        m, d = table(
            "field",
            rows,
            1000,
            {"consensus": set(a), "footprint": set(b)},
            ["all", "band"],
        )
        print("field", [(x["tp"], x["fp"]) for x in m[:2]])
        metrics.extend(m)
        details.extend(d)
        for key, values in [
            ("verified", metrics),
            ("pairs", details),
            ("stages", counts),
        ]:
            write_csv(OUT / (key + ".csv"), values)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), "--full" in sys.argv)
