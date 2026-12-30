import csv
from pathlib import Path

from research.phase14.paired import compute

ROOT = Path(__file__).resolve().parents[1] / "research/results"


def load(folder, table):
    with (ROOT / folder / (table + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_recalculate_paired_study():
    metrics = compute()
    assert [{k: str(v) for k, v in row.items()} for row in metrics] == load(
        "phase14", "paired"
    )
    assert all(row["exact_p"] <= row["holm_p"] <= 1 for row in metrics)


def test_research_snapshot_pair_totals():
    for folder in ("phase125", "phase13", "phase135"):
        pairs = load(folder, "pairs")
        for r in load(folder, "verified"):
            method = r["method"]
            if folder == "phase135" and method != "consensus":
                method = "before"
            subset = [
                p
                for p in pairs
                if p["dataset"] == r["dataset"]
                and r["scope"] in ["all", p["band"], p["kind"]]
            ]
            selected = [p for p in subset if p[method] == "1"]
            assert len(selected) == int(r["tp"]) + int(r["fp"])
            assert sum(int(p["truth"]) for p in selected) == int(r["tp"])
            assert sum(int(p["truth"]) for p in subset) == int(r["tp"]) + int(r["fn"])
