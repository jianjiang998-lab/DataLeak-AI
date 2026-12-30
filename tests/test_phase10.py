import csv
import json
from pathlib import Path


def test_ranker_outputs():
    root = Path(__file__).resolve().parents[1] / "research/results/phase10"
    net = json.loads((root / "rank.json").read_text())
    assert len(net["models"]["scores"]["weight"]) == 28
    assert len(net["models"]["layout"]["weight"]) == 31
    with (root / "ranks.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["query"] for r in rows}) == len(rows) == 480
    with (root / "metrics.csv").open() as f:
        for r in csv.DictReader(f):
            selected = [s for s in rows if r["scope"] in ("all", s["kind"], s["band"])]
            assert len(selected) == int(r["queries"])
            for k in (1, 4, 8, 12):
                assert int(r[f"top{k}"]) == sum(
                    0 < int(s[r["method"]]) <= k for s in selected
                )


def test_folds():
    folder = Path(__file__).resolve().parents[1] / "research/results/phase10"
    with (folder / "fold_ranks.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["query"] for r in rows}) == len(rows) == 480
    with (folder / "folds.csv").open() as f:
        for r in csv.DictReader(f):
            selected = [q for q in rows if r["fold"] in ("all", q["fold"])]
            assert len(selected) == int(r["total"])
            assert int(r["top8"]) == sum(0 < int(q[r["method"]]) <= 8 for q in selected)
