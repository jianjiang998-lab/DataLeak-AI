"""Compare on unmodified field queries. There is no pixel-level truth for this panel."""

import sys
from pathlib import Path

from research.phase6.dino import paths
from research.phase12.evaluate import load
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, scan, truth

from .learn import additions, predict


def evaluate(work, out):
    rows = read(work / "test")
    labels = truth(rows, 1000)
    assert len(rows) == 1480 and len(labels) == 300
    positive = {j for _, j in labels}
    assert positive == {j for j, r in enumerate(rows) if r["kind"] == "present"}
    files = paths(work / "test")
    baseline = scan(work / "field", rows, "extended")
    covered = {j for _, j in baseline}
    records = load(work / "field.json")["records"]
    methods = {"extended": set(baseline)}
    for name in ("linear", "mlp"):
        model = load(work / "models" / (name + ".json"))
        z = predict(records, model)
        for limit in [0, 1, 2]:
            ids = list(additions(files, records, z, covered, limit))
            bonus = {(records[i][0]["g"], records[i][0]["q"]) for i in ids}
            assert not {j for _, j in bonus} & covered
            methods[f"{name}_{limit}"] = set(baseline) | bonus
    results = []
    for scene in ["all", "transfer", "recapture", "screens"]:
        indices = {
            i
            for i, r in enumerate(rows)
            if i >= 1000
            and (
                scene == "all"
                or r["band"] == scene
                or (scene == "screens" and r["band"] == "extra")
            )
        }
        for mode, found in methods.items():
            pairs = {k for k in found if k[1] in indices}
            results.append(
                {
                    "scene": scene,
                    "method": mode,
                    "positive": len(positive & indices),
                    "absent": len(indices - positive),
                    "correct": len(labels & pairs),
                    "wrong": len(pairs - labels),
                    "absent_fp": len({j for i, j in pairs} - positive),
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "field.csv", results)
    detail = [
        {
            "g": i,
            "q": j,
            "truth": int((i, j) in labels),
            **{k: int((i, j) in v) for k, v in methods.items()},
        }
        for i, j in sorted(labels.union(*methods.values()))
    ]
    write_csv(out / "pairs.csv", detail)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
