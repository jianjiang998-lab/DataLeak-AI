import csv
from pathlib import Path

import numpy as np
import pytest

from dataleak import native, rescue


def test_additional_sources_are_disjoint_finite_and_stable():
    scores = np.array([[0.9, 0.8, 0.8, 0.1, np.nan], [0.7, 0.8, 0.9, 0.2, np.inf]])
    known = {(0, 5), (1, 6)}
    assert rescue.select(scores, [5, 6], known, 2) == [(1, 5), (2, 5), (2, 6), (0, 6)]
    assert not rescue.select(scores, [5, 6], known, 0)
    assert len(rescue.select(scores, [5, 6], known, 10)) == 6


def test_dense_matches_unbatched_search():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    rgb = np.random.default_rng(32).integers(0, 256, (7, 18, 18, 3), dtype=np.uint8)
    result = rescue.score(rgb, 5, [5, 6], "cpu")
    q = torch.tensor(np.asarray(rescue.templates(rgb[5])), dtype=torch.float32)
    x = torch.tensor(rgb[:5], dtype=torch.float32)
    sim = native.vectors(q, True, 6)[:, 0] @ native.vectors(x, side=6).transpose(1, 2)
    assert result.shape == (2, 5)
    np.testing.assert_allclose(result[0], sim.amax((1, 2)).numpy(), atol=1e-5)


def test_rescue_does_not_promote_original_runner_up(monkeypatch):
    monkeypatch.setattr(rescue, "score", lambda *args: np.array([[0.7, 0.9]]))
    monkeypatch.setattr(native, "locate", lambda *args: [])
    monkeypatch.setattr(native, "candidates", lambda *args, **kw: [])
    monkeypatch.setattr(native, "measure", lambda *args: [])

    def decide(group):
        assert group == [({"q": 2},)]
        return [{"a": 0, "b": 2}]

    monkeypatch.setattr(native, "decide", decide)
    assert rescue.expand(
        [], None, 2, "cpu", {(0, 2)}, [2], [({"q": 2},), ({"q": 3},)]
    ) == ([], {(1, 2)})


def test_supplemental_budgets():
    root = Path(__file__).resolve().parents[1] / "research/results/phase23"
    for name, gain in [("flowers", 19), ("pets", 25), ("scenes", 19)]:
        with (root / name / "verified.csv").open() as f:
            selected = {
                r["method"]: r for r in csv.DictReader(f) if r["scope"] == "all"
            }
        a, b = selected["guard"], selected["extra5"]
        assert int(b["localized"]) - int(a["localized"]) == gain
        assert a["fp"] == b["fp"]
        assert (
            int(a["entered"]) < int(b["entered"]) <= int(selected["extra10"]["entered"])
        )
