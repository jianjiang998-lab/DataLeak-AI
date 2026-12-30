"""Keep total output, per-pair errors and absent-query alerts separate."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dataleak import priority
from research.phase6.evaluate import summary
from research.phase6.prepare import read
from research.phase7.experiment import N
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth


def paired(labels, all_pairs, main, queries):
    def counts(pairs):
        t = np.bincount([j - N for _, j in pairs & labels], minlength=len(queries))
        f = np.bincount([j - N for _, j in pairs - labels], minlength=len(queries))
        return np.stack([t, f], axis=1)

    y = counts(labels)[:, 0]
    x = counts(all_pairs)
    z = counts(main)
    absent = y == 0
    rng = np.random.default_rng(751)
    a = rng.choice(np.where(absent)[0], size=(3000, int(absent.sum())))
    b = rng.choice(np.where(~absent)[0], size=(3000, int(y.sum())))
    ids = np.concatenate([a, b], axis=1)

    def metrics(c):
        ta, fa = c[ids].sum(1).T
        return np.stack(
            [ta / np.maximum(1, ta + fa), ta / y.sum(), (c[a, 1] > 0).mean(1)], axis=1
        )

    d = metrics(z) - metrics(x)
    return {
        key: np.round(np.quantile(d[:, j], [0.025, 0.975]), 6).tolist()
        for j, key in enumerate(["precision", "recall", "absent"])
    }


def classify(records, learned=True):
    return priority.assess(
        [((p["g"], p["q"]), p["kind"], p["stats"]) for p in records], learned
    )


def evaluate(work, old, prev, latest, out):
    out.mkdir(parents=True, exist_ok=True)
    gallery = read(old)[:N]
    scores = []
    details = []
    intervals = {}
    used = set()
    for cohort, root in [
        ("dev", prev / "probe"),
        ("cal", latest / "check"),
        ("open", work / "check"),
        ("blind", work / "blind"),
    ]:
        queries = read(root)
        assert not used.intersection(r["source"] for r in queries)
        used.update(r["source"] for r in queries)
        labels = truth(gallery + queries, N)
        data = json.loads((work / ("stats_" + cohort + ".json")).read_text())
        pairs = {(r["g"], r["q"]) for r in data}
        assert len(pairs) == len(data)
        decisions = classify(data)
        rules = classify(data, False)
        if cohort == "open":
            live = scan(work / "full-scan", gallery + queries, "priority")
            assert set(live) == pairs, (len(live), len(pairs), len(set(live) ^ pairs))
            for pair in live:
                assert live[pair].get("review", {}).get("reason") == decisions.get(
                    pair, {}
                ).get("reason")
        if cohort in ("open", "blind"):
            assert len(labels) == 192 and len(queries) == 960
            assert len({r["rgb"] for r in gallery + queries}) == 10960
        positive = {j for _, j in labels}
        absent = set(range(N, N + len(queries))) - positive
        main = {p for p in pairs if not decisions.get(p, {}).get("reason")}
        pools = {
            "all": pairs,
            "rules": {p for p in pairs if not rules.get(p, {}).get("reason")},
            "priority": main,
            "extra": pairs - main,
        }
        for name, pred in pools.items():
            scores.append(
                {
                    **summary(cohort, name, pred, labels),
                    "absent": len(absent),
                    "alerts": len(absent & {j for _, j in pred}),
                    "positive": len(labels),
                }
            )
        if cohort in ("open", "blind"):
            intervals[cohort] = paired(labels, pairs, main, queries)
        meta = {(r["g"], r["q"]): r for r in data}
        for key in sorted(labels | pairs):
            i, j = key
            r = queries[j - N]
            record = decisions.get(key, {})
            details.append(
                {
                    "scope": cohort,
                    "g": i,
                    "q": j,
                    "band": r["band"],
                    "edit": r["kind"],
                    "dataset": r["source"].split("_")[0],
                    "method": meta.get(key, {}).get("kind", ""),
                    "present": int(j in positive),
                    "truth": int(key in labels),
                    "reason": record.get("reason") or "",
                    "margin": record.get("margin", ""),
                    **{k: int(key in pred) for k, pred in pools.items()},
                }
            )
        print(
            cohort,
            Counter((p in labels, decisions.get(p, {}).get("reason")) for p in pairs),
        )
    write_csv(out / "scores.csv", scores)
    write_csv(out / "pairs.csv", details)
    (out / "intervals.json").write_text(json.dumps(intervals, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("work", "old", "prev", "latest", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    evaluate(a.work, a.old, a.prev, a.latest, a.out)
