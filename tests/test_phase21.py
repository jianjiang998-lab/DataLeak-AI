import numpy as np
import pytest

from dataleak import budget, native, priority, verifier


def test_native_configuration():
    assert budget.verification_options("native")["native_mode"]
    assert budget.verification_options("native")["shear_mode"]
    assert not budget.verification_options("shear")["native_mode"]
    assert native.recover([None] * 2, {(0, 1)}, [{"a": 0, "b": 1}], "cpu") == []


def test_descriptor_distance_and_low_contrast():
    torch = pytest.importorskip("torch")
    g = torch.arange(3 * 10 * 10, dtype=torch.float32).reshape(1, 10, 10, 3) % 255
    one = native.vectors(g[:, 1:9, 1:9], True)
    bank = native.vectors(g)
    assert bank.shape == (1, 9, 70)
    assert torch.isfinite(native.vectors(g * 0)).all()
    actual = one @ bank.transpose(1, 2)
    assert actual.argmax().item() == 4
    assert 0.99 < actual.max().item() <= 1.00001


def test_independent_spatial_starts_and_rank():
    scores = np.zeros((len(native.VIEWS), len(native.SIZES), 2))
    scores[0, 0] = (0.86, 10)
    scores[1, 0] = (0.85, 11)
    scores[2, 0] = (0.82, 90)
    other = scores.copy()
    other[0, 0, 0] = 0.91
    seeds = list(native.seeds([(0, 2, scores), (1, 2, other)], limit=1, starts=2))
    assert [s[:4] for s in seeds] == [(1, 2, 1, 1), (1, 2, 1, 2)]
    assert seeds[1][4] == 0.82


def test_native_geometry_and_decoy(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from research.phase21.diagnose import error
    from research.phase21.prepare import inverse_normalized

    H = inverse_normalized((120, 90), np.eye(3))
    box = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert error(box, H) < 1e-6 and error(box + 0.2, H) > 0.2
    a = np.random.default_rng(21).integers(10, 230, (480, 512), dtype=np.uint8)
    basis = np.array([512, 480])[:, None] * native.rotation(13, 0) / (254 * 8)
    M = np.column_stack([basis, [255.5, 239.5] - basis @ np.full(2, 31.5)])
    b = cv2.warpAffine(a, M, (64, 64), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
    row = native.align(a, b, 0.5, 0.5, 254, 13, 0)
    assert row and row["gray"] > 0.95 and row["ring"] > 0.9
    assert native.align(a, b * 0, 0.5, 0.5, 254, 13, 0) is None


def test_ambiguity_across_images_and_nan_guard(monkeypatch):
    monkeypatch.setattr(verifier, "logits", lambda items: [1.0] * len(items))
    monkeypatch.setattr(priority, "assess", lambda items: {items[0][0]: {}})

    def sample(i, ring=0.9):
        return (
            {"g": i, "q": 3, "detail": 0.95, "ring": ring, "ring_gray": 0.95},
            [0.0] * 37,
            [0, 0.95] + [0] * 13,
            [0.3, 0.4],
        )

    assert not list(native.decide([sample(1), sample(2)]))
    assert not list(native.decide([sample(1, np.nan)]))
    (p,) = native.decide([sample(1), sample(1)])
    assert p["review"]["reason"] == "native" and p["a"] == 1


def test_independent_region_results():
    import csv
    from pathlib import Path

    from research.phase21.report import render

    root = Path(__file__).resolve().parents[1]
    assert render() == (root / "docs/localization.html").read_text()
    for name, total, loc in [("flowers", 240, 81), ("pets", 180, 53)]:
        with (root / "research/results/phase21" / name / "pairs.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert sum(int(r["truth"]) for r in rows) == total
        assert all(r["v195"] <= r["native"] <= r["entered"] for r in rows)
        assert (
            sum(float(r["native_err"]) <= 0.10 for r in rows if r["native_err"]) == loc
        )
