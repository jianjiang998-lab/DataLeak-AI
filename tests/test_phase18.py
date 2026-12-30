import csv
from pathlib import Path

import numpy as np
import pytest

from dataleak import budget, shear

RESULTS = Path(__file__).resolve().parents[1] / "research/results"


def test_shear_only_activates_on_request():
    args = budget.verification_options("shear")
    assert args["shear_mode"] and args["precise"] and args["footprint_mode"]
    assert not budget.verification_options("footprint")["shear_mode"]
    assert not budget.verification_options("robust")["shear_mode"]
    assert sum((size - 3) ** 2 for size in shear.GRIDS) < 32768


def test_shear_retrieves_one_window_per_source(monkeypatch):
    pytest.importorskip("cv2")
    rgb = np.zeros((6, 192, 192, 3), np.uint8)

    def bank(gallery, queries, ratios, device, *, winners, **opts):
        assert queries.shape[0] == 4 and len(gallery) == 3
        winners.score[:] = [
            [0.7, 0.5, 0.9, 0.4],
            [0.9, 0.3, 0.7, 0.4],
            [0.1, 0.2, 0.3, 0.8],
        ]
        winners.location[:] = np.arange(4)
        winners.rotation[:] = np.arange(4)

    monkeypatch.setattr(shear.micro, "bank", bank)
    assert not shear.propose(rgb, 3, [], "cpu")
    hits = shear.propose(rgb, 3, [5, 3], "cpu", limit=2)
    assert list(hits) == [(0, 5), (1, 5), (2, 3), (0, 3)]
    assert hits[0, 5][:2] == (2, shear.ANGLES[2])
    assert hits[2, 3][:2] == (3, shear.ANGLES[3])


def test_shear_marks_extra_review_only(monkeypatch):
    from dataleak import realign

    def retry(files, groups, covered, *, budget, extra_grids):
        assert extra_grids["shear"] == (shear.GRIDS, shear.ZOOM)
        assert budget == 12 and set(groups) == {"shear"}
        return [1]

    monkeypatch.setattr(realign, "retry", retry)
    monkeypatch.setattr(shear.micro, "check", lambda *a: [])
    monkeypatch.setattr(
        realign,
        "decide",
        lambda batch: [{"a": 0, "b": 4, "review": {"reason": "realign"}}],
    )
    (p,) = shear.verify([], {})
    assert p["review"]["reason"] == "shear"


def test_extra_matches_and_candidate_accounting():
    with (RESULTS / "phase18/mixed/pairs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(
        r["before"] <= r["after"] and r["v16"] <= r["top12"] <= r["after"] for r in rows
    )
    positives = [r for r in rows if r["truth"] == "1"]
    assert len(positives) == 288
    assert [
        sum(int(r[k]) for r in positives) for k in ["before", "after", "v16", "top12"]
    ] == [246, 263, 189, 203]
    extra = [r for r in rows if r["top12"] != r["v16"]]
    assert len(extra) == 14 and all(r["truth"] == "1" for r in extra)
    assert sum(r["before"] == "0" for r in extra) == 9


def test_real_panels_count_absent_queries_separately():
    with (RESULTS / "phase17/verified.csv").open() as stream:
        items = {(r["scope"], r["method"]): r for r in csv.DictReader(stream)}
    for method, counts in [("robust", (720, 7, 2)), ("v16", (737, 2, 1))]:
        row = items["all", method]
        assert tuple(int(row[k]) for k in ["tp", "fp", "false_queries"]) == counts
        assert row["queries"] == "1189" and row["absent"] == "433"
        assert items["extra", method]["tp"] == "28"
        assert items["extra", method]["fp"] == "0"
