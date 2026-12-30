import numpy as np
import pytest

from dataleak import budget, footprint

QUAD = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def test_native_resolution_is_finite_and_colour_tolerant():
    pytest.importorskip("cv2")
    x = np.random.default_rng(763).integers(20, 170, (64, 64, 3), dtype=np.uint8)
    y = (x * [0.8, 0.75, 1.1] + 14).astype(np.uint8)
    good = footprint.measure(x, y, QUAD)
    wrong = footprint.measure(x, y[::-1], QUAD)
    assert good.shape == (15,) and good[1] > 0.98 and wrong[1] < 0.2
    assert np.isfinite(footprint.measure(x * 0, x * 0, QUAD)).all()
    sample = {"gray": 0.99, "detail": 0.93, "outer": 0.93, "contrast": 5.0}
    assert np.isfinite(footprint.logits([good], [0.5], [(sample, np.zeros(37))])).all()


def test_periodic_patterns_have_competing_matches():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(901)
    x = np.tile(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8), (6, 6, 1))
    y = rng.integers(0, 255, (192, 192, 3), dtype=np.uint8)

    def scores(z):
        return footprint.repetitions(z, z[64:128, 64:128], (QUAD + 1) / 3)

    assert min(scores(x)) > 0.99 and max(scores(y)) < 0.4
    assert scores(x * 0) == (0.0, 0.0)


def test_unique_source_margin_and_no_unintended_changes():
    row = {"g": 1, "q": 3}
    other = {"g": 2, "q": 3}
    s = np.zeros(37)
    local = np.ones((2, 15))
    checks = [(row, s), (other, s)]
    assert not footprint.select([], [], checks, local, [3.0, 2.1])
    exact = {"a": 2, "b": 3, "kind": "exact"}
    assert footprint.select([], [exact], checks, local, [4.0, 2.1]) == [exact]
    assert budget.verification_options("footprint")["footprint_mode"]
    assert not budget.verification_options("consensus")["footprint_mode"]
    assert not budget.verification_options("priority")


def test_miss_accounting():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "research/results/phase145"
    with (root / "stages.csv").open() as f:
        for r in csv.DictReader(f):
            count = sum(
                int(r[key])
                for key in [
                    "outside",
                    "no_local_window",
                    "no_alignment",
                    "precheck",
                    "rejected",
                ]
            )
            assert int(r["positives"]) == int(r["before"]) + count
            assert int(r["after"]) == int(r["before"]) + int(r["added"]) - int(
                r["lost"]
            )
            assert int(r["entered"]) == int(r["positives"]) - int(r["outside"])
