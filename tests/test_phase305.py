import csv
from pathlib import Path


def test_recapture_panels():
    folder = Path(__file__).resolve().parents[1] / "research/results/phase305"
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    for method in ("original", "supplement"):
        groups = [r for r in rows if r["method"] == method and r["scope"] == "all"]
        assert sum(int(r["queries"]) for r in groups) == 1189
        assert sum(int(r["positive"]) for r in groups) == 756
        assert all(int(r["candidates"]) == 3 * int(r["queries"]) for r in groups)
    with (folder / "field.csv").open() as f:
        old, new = csv.DictReader(f)
    assert new["wrong"] == old["wrong"] == "1"
    assert (
        int(new["correct"]) - int(old["correct"])
        == int(new["recapture"]) - int(old["recapture"])
        == 6
    )
