"""Reconcile scanner outputs with candidate observers and per-query ground truth."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase75.evaluate import paired
from research.phase85.evaluate import N, table

from .real import history

OUT = Path(__file__).resolve().parents[1] / "results/phase11"


def read_json(file):
    return json.loads(file.read_text())


def stage(data, *keys):
    return {tuple(pair) for key in keys for pair in data.get(key, [])}


def pool(data):
    basic = stage(data, "shortlist", "search")
    base = set(basic)
    union = set(basic)
    rankers = {
        key: set() for key in ["micro", "chroma", "rrf", "scores", "network", "joint"]
    }
    for record in data["rank"]:
        j = record["q"]
        g = np.array(record["sources"])
        first, second = record["micro"], record["chroma"]
        reciprocal = sum(
            1
            / (10 + np.where((g[:, None] == r).any(1), (g[:, None] == r).argmax(1), 32))
            for r in (first, second)
        )
        for name, idx in [
            ("micro", first),
            ("chroma", second),
            ("rrf", g[np.argsort(-reciprocal, kind="stable")]),
            ("scores", g[np.argsort(-np.array(record["linear"]), kind="stable")]),
            ("network", g[np.argsort(-np.array(record["mlp"]), kind="stable")]),
            ("joint", g[record["order"]]),
        ]:
            rankers[name].update((int(i), j) for i in idx[:8])
        top = {(i, j) for i in first[:8] + second[:12]}
        base.update(top)
        union.update(top)
        union.update((int(i), j) for i in g[record["order"][:12]])
    return {
        "first": basic,
        "both": base,
        "ranked": union,
        "joint": union | stage(data, "fine_search"),
    }, rankers


def counts(name, rows, labels, pools, active):
    scopes = ["all", *sorted({row[k] for k in ["band", "kind"] for row in rows[N:]})]
    stats = []
    for scope in scopes:
        ids = {j for j in active if scope in ("all", rows[j]["band"], rows[j]["kind"])}
        target = {(g, j) for g, j in labels if j in ids}
        if not target:
            continue
        for method, pairs in pools.items():
            found = len(pairs & target)
            stats.append(
                {
                    "stage": name,
                    "scope": scope,
                    "method": method,
                    "queries": len(ids),
                    "candidates": sum(j in ids for i, j in pairs),
                    "found": found,
                    "positives": len(target),
                    "recall": round(found / len(target), 6),
                }
            )
    return stats


def study(work, base, out):
    rows = read(base / "p6")[:N] + read(work / "test")
    labels = truth(rows, N)
    assert len(rows) == N + 624 and len(labels) == 480
    assert not {r["source"] for r in rows[N:]} & {
        r["source"] for r in history(base)[N:] if r["kind"] != "gallery"
    }
    a = scan(work / "control", rows, "robust")
    assert a == scan(work / "observed", rows, "robust")
    b = scan(work / "joint", rows, "joint")
    data = read_json(work / "trace.json")
    methods, ranking = pool(data)
    control = read_json(work / "control-trace.json")
    methods = {
        "robust": stage(control, "shortlist", "tiny", "micro", "chroma"),
        **methods,
    }
    assert stage(control, "shortlist", "tiny") == methods["first"]
    outcome = {"robust": set(a), "joint": set(b)}
    match, pairs = table("test", rows, N, outcome, ["all", "band", "kind"])
    costs = []
    for mode, folder in [("robust", "control"), ("joint", "joint")]:
        meta = read_json(work / folder / "findings.json")["settings"]["adaptive"][
            "groups"
        ][0]
        assert len(methods[mode]) == meta["candidates"]
        assert outcome[mode] <= methods[mode]
        log = (work / (folder + ".log")).read_text().splitlines()
        seconds = next(float(s.split()[0]) for s in log if " real " in s)
        costs.append({"mode": mode, "seconds": seconds, **meta})
    for r in pairs:
        key = (r["g"], r["q"])
        for name, values in methods.items():
            r[name + "_candidate"] = int(key in values)
        r["route"] = b.get(key, {}).get("alignment", {}).get("descriptor", "")
    active = {r["q"] for r in data["rank"]}
    retrieval = counts("all", rows, labels, methods, range(N, len(rows)))
    ranking_metrics = counts("top8", rows, labels, ranking, active)
    for name, t in [
        ("verified", match),
        ("pairs", pairs),
        ("retrieval", retrieval),
        ("top8", ranking_metrics),
        ("cli", costs),
    ]:
        write_csv(out / (name + ".csv"), t)
    intervals = paired(labels, set(a), set(b), rows[N:])
    delta = np.array(
        [
            int(pair in methods["joint"]) - int(pair in methods["robust"])
            for pair in sorted(labels)
        ]
    )
    dist = np.random.default_rng(11100).choice(delta, (5000, len(delta))).mean(1)
    intervals["candidate"] = np.round(np.quantile(dist, [0.025, 0.975]), 6).tolist()
    (out / "intervals.json").write_text(json.dumps(intervals, indent=2) + "\n")
    print(match[:2], retrieval[:5], intervals)


def real(work, out):
    metrics = []
    pairs = []
    for name in ["field", "screens"]:
        rows = read(work / name)
        a = scan(work / (name + "95"), rows, "robust")
        b = scan(work / (name + "11"), rows, "joint")
        warm = work / (name + "-warm")
        assert scan(warm, rows, "joint") == b
        meta = read_json(warm / "findings.json")["settings"]["cache"]
        assert (
            meta["reused_queries"] == len(rows) - 1000 and meta["encoded_images"] == 0
        )
        m, d = table(
            name, rows, 1000, {"robust": set(a), "joint": set(b)}, ["all", "band"]
        )
        metrics.extend(m)
        pairs.extend(d)
    rows = read(work.parent / "p85/confirm")
    m, d = table(
        "historical",
        rows,
        1000,
        {
            mode: set(scan(work / folder, rows, mode))
            for folder, mode in [("history95", "robust"), ("history11", "joint")]
        },
        ["all", "band"],
    )
    metrics.extend(m)
    pairs.extend(d)
    write_csv(out / "real.csv", metrics)
    write_csv(out / "real_pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--real", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.real:
        real(a.work, a.out)
    else:
        study(a.work, a.base, a.out)
