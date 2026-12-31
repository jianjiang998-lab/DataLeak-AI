import csv
from pathlib import Path

import numpy as np

from dataleak import budget, rescue
from dataleak.modes import CACHE_MODES, CROP_MODES, ENCODERS


def test_options():
    options = budget.verification_options("extended")
    assert options.pop("extended")
    assert budget.verification_options("native") == dict(options, extended=False)
    assert "extended" in CACHE_MODES and "extended" in CROP_MODES
    assert len(ENCODERS) == len(set(ENCODERS))


def test_second_pass_uses_one_score_bank_and_preserves_hits(monkeypatch):
    seen = []
    bank = []

    def scores(*args):
        bank.append(1)
        return np.tile(np.arange(10), (2, 1))

    def verify(files, device, added, records):
        seen.append(added)
        if len(seen) == 1:
            assert len(added) == 10
            records.extend([({"q": 10},), ({"q": 11},)])
            return [{"a": 9, "b": 10, "alignment": {}}]
        assert records == [({"q": 11},), ({"q": 11},)]
        return [{"a": 3, "b": 11, "alignment": {}}]

    monkeypatch.setattr(rescue, "score", scores)
    monkeypatch.setattr(rescue, "verify_pass", verify)
    prior = {(9, 11)}
    records = [({"q": 10},), ({"q": 11},)]
    hits, extra = rescue.expand(
        [], None, 10, "cpu", prior, [10, 11], records, extended=True
    )
    assert seen[1] == {(3, 11), (2, 11)}
    assert len(bank) == 1 and len(records) == 2
    assert not extra & prior and len(extra) == 12
    assert hits[0]["alignment"] == {"supplemental": True}
    assert hits[1]["alignment"] == {"supplemental": True, "extended": True}


def test_small_gallery_exhausted(monkeypatch):
    monkeypatch.setattr(rescue, "score", lambda *args: np.array([[0.7, np.nan]]))

    def verify(files, device, added, records):
        assert added == {(0, 2)}
        return []

    monkeypatch.setattr(rescue, "verify_pass", verify)
    assert rescue.expand([], None, 2, "cpu", set(), [2], [], extended=True) == (
        [],
        {(0, 2)},
    )


def test_expansion_replay():
    path = Path(__file__).resolve().parents[1] / "research/results/phase28/expand.csv"
    with path.open() as f:
        data = list(csv.DictReader(f))
    base = [r for r in data if r["mode"] == "native"]
    new = [r for r in data if r["mode"] == "192"]
    assert len(base) == len(new) == 3
    for old, row in zip(base, new, strict=True):
        assert old["dataset"] == row["dataset"]
        assert int(row["correct"]) >= int(old["correct"])
        assert int(row["recalled"]) >= int(old["recalled"])
        assert row["wrong_source"] == old["wrong_source"]
        assert row["wrong_location"] == old["wrong_location"]


def test_new_panel():
    root = Path(__file__).resolve().parents[1] / "research/results/phase28"
    with (root / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    with (root / "holdout.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        scope = [
            p
            for p in pairs
            if p["mode"] == row["mode"] and row["band"] in ("all", p["band"])
        ]
        assert len(scope) == int(row["positive"])
        assert sum(int(p["entered"]) for p in scope) == int(row["recalled"])
        assert sum(int(p["hit"]) for p in scope) == int(row["source"])
        assert sum(float(p["error"]) <= 0.1 for p in scope if p["error"]) == int(
            row["located"]
        )
    before, after = [
        {
            (p["gallery"], p["query"])
            for p in pairs
            if p["mode"] == kind and p["hit"] == "1"
        }
        for kind in ("native", "extended")
    ]
    assert before < after and len(after - before) == 2
