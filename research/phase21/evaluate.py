"""Compare one fixed candidate union at both source and region levels."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from dataleak import native
from research.phase12.evaluate import interval, load
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, scan, truth
from research.phase85.evaluate import table

from .diagnose import OUT, error


def positions(rows, labels, geometry, items):
    distances = {}
    for key in labels & items.keys():
        p = items[key]
        region = p.get("alignment") or p.get("registration")
        d = (
            error(region["quad"], np.asarray(geometry[rows[key[1]]["source"]]))
            if region
            else 999
        )
        distances[key] = d
    return distances


def summarize(out, name, rows, n, geometry, methods, entry, *, entries=None):
    target = truth(rows, n)
    metrics, pairs = table(
        name, rows, n, {k: set(v) for k, v in methods.items()}, ["all", "band", "kind"]
    )
    distances = {k: positions(rows, target, geometry, v) for k, v in methods.items()}
    for m in metrics:
        selected = {
            j
            for j in range(n, len(rows))
            if m["scope"] in ("all", rows[j]["band"], rows[j]["kind"])
        }
        current = entries[m["method"]] if entries else entry
        assert methods[m["method"]].keys() <= current
        m["entered"] = sum(j in selected for i, j in target & current)
        ds = [d for (i, j), d in distances[m["method"]].items() if j in selected]
        assert len(ds) == m["tp"]
        m["localized"] = sum(d <= 0.1 for d in ds)
        m["localized_5"] = sum(d <= 0.05 for d in ds)
        m["wrong_region"] = m["tp"] - m["localized"]
        m["region_fp"] = m["fp"] + m["wrong_region"]
    for r in pairs:
        key = r["g"], r["q"]
        r["entered"] = int(key in entry)
        if entries:
            for method, keys in entries.items():
                r[method + "_entered"] = int(key in keys)
        for method, values in distances.items():
            r[method + "_err"] = round(values[key], 6) if key in values else ""
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "verified.csv", metrics)
    write_csv(out / "pairs.csv", pairs)
    a, b = next(iter(methods)), list(methods)[-1]
    info = {"candidates": len(entry)}
    if entries:
        info["budgets"] = {k: len(v) for k, v in entries.items()}
    for field, groups in [
        ("source", methods),
        (
            "localized",
            {
                k: {key for key, v in values.items() if v <= 0.10}
                for k, values in distances.items()
            },
        ),
    ]:
        x, y = set(groups[a]), set(groups[b])
        wins = len((y - x) & target)
        losses = len((x - y) & target)
        ci = interval(target, x, y, n, len(rows) - n)
        if field == "localized":
            ci.pop("delta_false_pairs")
        info[field] = {
            **ci,
            "wins": wins,
            "losses": losses,
            "p": float(binomtest(wins, wins + losses, 0.5).pvalue)
            if wins + losses
            else 1,
        }
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, info)
    print(
        [
            (m["scope"], m["method"], m["tp"], m["fp"], m["localized"])
            for m in metrics
            if m["scope"] == "all" or m["method"] in [a, b]
        ]
    )


def additions(records, **options):
    return {(p["a"], p["b"]): p for p in native.decide(records, **options)}


def evaluate(work, tag="flowers"):
    rows = read(work / "test")
    n = 800
    target = truth(rows, n)
    assert (
        len(target) * 2 == len(rows) - n
        and len({r["source"] for r in rows[n:]}) == len(rows) - n
    )
    geometry = load(work / "geometry.json")
    old = scan(work / "base", rows, "shear")
    new = scan(work / "new", rows, "native")
    assert new == scan(work / "warm", rows, "native")
    settings = load(work / "warm/findings.json")["settings"]["cache"]
    assert (
        settings["encoded_images"] == 0 and settings["reused_queries"] == len(rows) - n
    )
    raw = load(work / "new.json")
    entry = set(map(tuple, raw["entry"]))
    assert entry == set(map(tuple, load(work / "base.json")["entry"]))
    for run in ["base", "new"]:
        assert (
            len(entry)
            == load(work / run / "findings.json")["settings"]["adaptive"]["groups"][0][
                "candidates"
            ]
        )
    assert set(new) <= entry and all(new[key] == v for key, v in old.items())
    assert not ({j for i, j in old} & {j for i, j in new.keys() - old.keys()})
    records = raw["records"]
    recovered = additions(records)
    assert new == old | recovered
    with np.load(work / "new.npz") as data:
        ids = set(map(tuple, data["pairs"]))
        covered = {j for i, j in old}
        assert ids == {key for key in entry if key[1] not in covered}
    methods = {
        "v195": old,
        "one_start": old | additions([v for v in records if v[0]["start"] == 1]),
        "no_gap": old | additions(records, gap=0, repeat_guard=False),
        "relaxed": old | additions(records, minimum=0.74),
        "native": new,
    }
    summarize(OUT / tag, tag, rows, n, geometry, methods, entry)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), *sys.argv[2:])
