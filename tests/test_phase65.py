import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dataleak import budget, embedded, embeddings

DATA = Path(__file__).resolve().parents[1] / "research/results/phase65"


def test_ranking_and_ties():
    scores = np.array([[0.1, 0.5], [0.2, 0.5], [0.7, 0.5]], np.float32)
    banks = {k: budget.compact(scores) for k in budget.BRANCHES}
    assert banks["global"][0][0].tolist() == [2, 1, 0]
    pairs, x = budget.features(banks)
    assert pairs.shape == (6, 2) and x.shape == (6, 25)
    assert np.all(np.isfinite(x)) and np.all(x[:, -1] == 4)
    assert np.isfinite(budget.predict(x, budget.model())).all()
    assert {j for _, j in budget.shortlist(banks, 3)} == {3, 4}


def test_top_budget_and_small_gallery(monkeypatch):
    fake = [
        (0, np.arange(20), np.array([0.61])),
        (1, np.arange(20), np.array([0.60])),
        (2, np.array([5]), np.array([0.1])),
    ]
    monkeypatch.setattr(budget, "order", lambda *_: fake)
    pool = budget.shortlist({}, 20)
    assert pool == {(0, 20), (1, 20), (5, 22)} | {(i, 21) for i in range(12)}


def test_embedded_box_and_rejection():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(650)
    photo = rng.integers(0, 256, (96, 128), dtype=np.uint8)
    screen = np.full((192, 256), 36, np.uint8)
    screen[32:128, 52:180] = photo
    box = embedded.locate(photo, screen)
    np.testing.assert_allclose(box["box"], [19.5, 16, 48, 48])
    assert box["detail"] > 0.99 and box["side"] == "right"
    assert embedded.locate(cv2.flip(photo, 1), screen) is None
    assert embedded.locate(photo, np.full_like(screen, 40)) is None
    assert embedded.locate(np.full_like(photo, 80), screen) is None
    assert not embedded.likely_screen(photo)


def test_triplet_scans_preserve_exact_and_group_indices(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    items = [
        SimpleNamespace(path=str(i), split=s)
        for i, s in enumerate(["train", "val", "test"])
    ]
    base = [{"a": a, "b": b, "kind": "exact"} for a, b in [(0, 1), (1, 2), (0, 2)]]

    def fake(paths, key, dense_sink, **opts):
        assert key == "dinov2" and dense_sink.shape == (3, 16, 16, 384)
        return np.eye(3), {"device": "cpu"}

    monkeypatch.setattr(embeddings, "encode", fake)
    monkeypatch.setattr(
        budget, "group", lambda paths, arrays, n, device, exact: (exact, {"gallery": n})
    )
    hits, info = embeddings.augment(tmp_path, items, base, "efficient", 0.98, 0.98)
    assert sorted((p["a"], p["b"]) for p in hits) == [(0, 1), (0, 2), (1, 2)]
    assert len(info["adaptive"]["groups"]) == 3


def test_recompute_metrics():
    def rows(name):
        with (DATA / name).open() as f:
            return list(csv.DictReader(f))

    probes = rows("queries.csv")
    assert len(probes) == 680
    for row in rows("probe.csv"):
        sub = [
            x
            for x in probes
            if row["group"] == "all" or x[row["group"]] == row["scope"]
        ]
        assert len(sub) == int(row["queries"])
        for k in ("tp", "fp", "found", "checks"):
            assert int(row[k]) == sum(int(x[row["method"] + "_" + k]) for x in sub)
    for name, pairs in [("scores.csv", "pairs.csv"), ("full.csv", "full_pairs.csv")]:
        for value in rows(name):
            records = [r for r in rows(pairs) if r["scope"] == value["scope"]]
            actual = [p for p in records if p[value["method"]] == "1"]
            tp = sum(int(p["truth"]) for p in actual)
            assert (
                tp,
                len(actual) - tp,
                sum(int(p["truth"]) for p in records) - tp,
            ) == tuple(int(value[k]) for k in ("tp", "fp", "fn"))
    assert len(rows("boxes.csv")) == 24
    assert all(0 <= float(x["iou"]) <= 1 for x in rows("boxes.csv"))
    assert len(json.loads((DATA / "posts.json").read_text())) == 2


def test_dashboard_is_reproducible():
    from research.phase65.report import render

    html = render()
    assert html == (DATA.parents[2] / "docs/efficiency.html").read_text(encoding="utf8")
    assert "data:image" not in html
