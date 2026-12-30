"""How many more true sources can enter the SAME five extra slots?"""

import sys
from pathlib import Path

import numpy as np

from dataleak.rescue import select
from research.phase12.evaluate import load
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, truth

OUT = Path(__file__).resolve().parents[1] / "results/phase26"


def evaluate(base, folder, name):
    path = base / folder
    rows = read(path / "test")
    targets = truth(rows, 800)
    raw = load(path / "new.json")
    entry = set(map(tuple, raw["entry"]))
    reference = set(map(tuple, raw["extra"]))
    scores = {}
    ids = sorted({j for i, j in reference})
    for size in (192, 156, 238):
        with np.load(base / "p26" / folder / f"{size}.npz") as data:
            assert ids == data["ids"].tolist()
            scores[str(size)] = data["scores"]
    scores["max3"] = np.maximum.reduce(list(scores.values()))
    scores["mean3"] = np.mean([scores[s] for s in ("156", "192", "238")], axis=0)
    methods = {k: set(select(v, ids, entry, 5)) for k, v in scores.items()}
    # Keep the first pass's highest scores before spending the remaining slots.
    for count in (2, 3, 4):
        kept = set(select(scores["192"], ids, entry, count))
        methods[f"keep{count}"] = kept | set(
            select(scores["max3"], ids, entry | kept, 5 - count)
        )
    methods = {"actual": reference, **methods}
    out = []
    for scope in ["all", "0.10-0.13", "0.13-0.16", "0.16-0.20"]:
        keys = {k for k in targets if scope == "all" or rows[k[1]]["band"] == scope}
        for mode, pairs in methods.items():
            assert len(pairs) == 5 * len(ids) and not pairs & entry
            out.append(
                {
                    "dataset": name,
                    "scope": scope,
                    "scale": mode,
                    "positive": len(keys),
                    "slots": sum(
                        scope == "all" or rows[j]["band"] == scope for i, j in pairs
                    ),
                    "original": len(keys & entry),
                    "supplement": len(keys & pairs),
                    "total": len(keys & (entry | pairs)),
                    "won": len(keys & (pairs - reference)),
                    "lost": len(keys & (reference - pairs)),
                }
            )
    return out


if __name__ == "__main__":
    base = Path(sys.argv[1])
    rows = []
    for folder, name in [("p235", "coco"), ("p245", "stress"), ("p255", "scenes")]:
        rows.extend(evaluate(base, folder, name))
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT / "retrieval.csv", rows)
