import csv
from pathlib import Path

import numpy as np
import pytest

from dataleak import agreement, evidence


def test_gradient_cells_and_gain_normalization():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(210)
    image = rng.integers(10, 180, (96, 96, 3), dtype=np.uint8)
    adjusted = (image.astype(float) * [1.2, 1.1, 0.95] + 8).astype(np.uint8)
    quad = [[0, 0], [1, 0], [1, 1], [0, 1]]
    good = evidence.evidence(image, adjusted, quad)
    bad = evidence.evidence(image, adjusted[::-1], quad)
    blank = evidence.evidence(image * 0, image * 0, quad)
    assert good.shape == (14,) and np.all(np.isfinite(blank))
    assert good[3] > 0.98 and good[7] > 0.98
    assert bad[3] < good[3] and bad[7] < good[7]
    assert len(agreement.model()["weight"]) == 23


def test_consensus_honours_image_level_competition_and_exact_pairs():
    def sample(g):
        s = np.zeros(37)
        s[28] = 0.93
        return {"g": g, "q": 42, "detail": 0.81}, s

    rows = [sample(1), sample(2), sample(1)]
    assert not agreement.decide([], rows, [3.0, 2.0, 3.0])
    assert not agreement.decide([], rows, [1.0, -6.0, 1.0])
    out = agreement.decide([], rows, [3.0, 1.0, 3.0])
    assert (
        len(out) == 1 and out[0]["a"] == 1 and out[0]["review"]["reason"] == "agreement"
    )
    assert agreement.decide(out, rows, [-2.0, -3.0, -2.0]) == []
    original = {"kind": "exact", "a": 1, "b": 42}
    assert agreement.decide([original], rows, [-3.0, 6.0, -2.0]) == [original]
    assert agreement.logits([], []).size == 0


def test_released_aggregate_matches_each_query():
    root = Path(__file__).resolve().parents[1] / "research/results/phase12"

    def read(name):
        with (root / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    rows = read("pairs")
    assert len({r["q"] for r in rows if r["truth"] == "1"}) == 312
    ablated = read("ablation")
    for group in read("verified"):
        assert group in [{**r, "dataset": "test"} for r in ablated]
        scope, mode = group["scope"], group["method"]
        sub = [r for r in rows if scope in ("all", r["band"], r["kind"])]
        found = [r for r in sub if r[mode] == "1"]
        assert int(group["tp"]) == sum(int(r["truth"]) for r in found)
        assert int(group["fp"]) == len(found) - int(group["tp"])
        assert int(group["queries"]) == int(group["absent"]) + int(group["tp"]) + int(
            group["fn"]
        )
    for r in rows:
        if r["consensus"] == "1" and r["precise"] == "0":
            assert r["extra_review"] == "1"


def test_offline_verification_report_matches_tables():
    from research.phase12.report import ROOT, render

    assert render() == (ROOT / "docs/verification.html").read_text()
