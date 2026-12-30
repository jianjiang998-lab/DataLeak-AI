"""Reconcile consensus decisions, paired bootstrap intervals, and frozen ablations."""

import json
import sys
from pathlib import Path

import numpy as np

from dataleak import agreement
from research.phase6.prepare import read
from research.phase10.ranking import fit
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

from .train import inputs

OUT = Path(__file__).resolve().parents[1] / "results/phase12"


def load(path):
    return json.loads(path.read_text())


def interval(labels, a, b, n, q):
    delta = np.zeros((q, 3), np.int16)
    for i, j in labels:
        delta[j - n, 0] = 1
        delta[j - n, 1] = int((i, j) in b) - int((i, j) in a)
    for i, j in a.union(b) - labels:
        delta[j - n, 2] += int((i, j) in b) - int((i, j) in a)
    rng = np.random.default_rng(120061)
    res = np.zeros((5000, 3))
    for group in (0, 1):
        ids = np.where(delta[:, 0] == group)[0]
        res += delta[rng.choice(ids, (5000, len(ids)))].sum(1)
    return {
        "delta_recall": np.quantile(res[:, 1] / res[:, 0], [0.025, 0.975])
        .round(6)
        .tolist(),
        "delta_false_pairs": np.quantile(res[:, 2], [0.025, 0.975]).tolist(),
    }


def replay(work):
    n = 3000
    rows = read(work / "test")
    assert len(rows) == 3600
    labels = truth(rows, n)
    assert len(labels) == 312
    prior = work.parent / "p115"
    assert not {r["source"] for r in rows[n:]} & {
        r["source"] for r in read(prior / "test")[2000:]
    }
    return compare(work, rows, labels, n, OUT)


def compare(work, rows, labels, n, out):
    prior = work.parent / "p115"
    pairs = scan(work / "ref", rows, "precise")
    records = load(work / "checked.json")
    checks = [(r["row"], r["stats"]) for r in records]
    x, y, _ = inputs(prior, 2000)
    test, _, _ = inputs(work, n)
    methods = {"precise": set(pairs)}
    outputs = {}
    for name, cols in [
        ("evidence_only", [0, *range(3, 9)]),
        ("rank_only", list(range(9))),
        ("gradient_only", [0, *range(3, 23)]),
        ("consensus", list(range(23))),
    ]:
        mu = x[:, cols].mean(0)
        scale = np.maximum(x[:, cols].std(0), 1e-4)
        params = fit(np.clip((x[:, cols] - mu) / scale, -6, 6), y)
        z = (
            np.clip((test[:, cols] - mu) / scale, -6, 6) @ params["weight"]
            + params["bias"]
        )
        if name == "consensus":
            np.testing.assert_allclose(
                params["weight"], agreement.model()["weight"], atol=1e-5
            )
        result = agreement.decide(list(pairs.values()), checks, z)
        outputs[name] = {(p["a"], p["b"]): p for p in result}
        methods[name] = set(outputs[name])
    m, _d = table("ablation", rows, n, methods, ["all", "band", "kind"])
    write_csv(out / "ablation.csv", m)
    print("replay", [(v["method"], v["tp"], v["fp"]) for v in m if v["scope"] == "all"])
    return rows, labels, pairs, outputs["consensus"]


def run(work, full):
    rows, labels, a, expected = replay(work)
    if not full:
        return
    b = scan(work / "new", rows, "consensus")
    assert set(expected) == set(b)
    for key, p in expected.items():
        assert p.get("alignment", {}).get("agreement_logit") == b[key].get(
            "alignment", {}
        ).get("agreement_logit")
    assert b == scan(work / "warm", rows, "consensus")
    cache = load(work / "warm/findings.json")["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == 600
    base, new = [
        load(work / item / "findings.json")["settings"]["adaptive"]["groups"][0]
        for item in ("ref", "new")
    ]
    assert base["candidates"] == new["candidates"]
    metrics, details = table(
        "test",
        rows,
        3000,
        {"precise": set(a), "consensus": set(b)},
        ["all", "band", "kind"],
    )
    for r in details:
        key = r["g"], r["q"]
        r["extra_review"] = int(bool(b.get(key, {}).get("review", {}).get("reason")))
        r["score"] = b.get(key, {}).get("alignment", {}).get("agreement_logit", "")
    write_csv(OUT / "verified.csv", metrics)
    write_csv(OUT / "pairs.csv", details)
    stats = interval(labels, set(a), set(b), 3000, 600)
    stats.update(before=base, after=new, alignments=len(load(work / "checked.json")))
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--full" in sys.argv)
