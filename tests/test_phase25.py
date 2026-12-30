import csv
from pathlib import Path

import numpy as np
import pytest


def test_repeated_pattern_and_unique_patch():
    pytest.importorskip("cv2")
    from dataleak import peak

    rng = np.random.default_rng(253)
    quad = np.float32([[1, 1], [2, 1], [2, 2], [1, 2]]) / 3
    a = rng.integers(10, 245, (192, 192, 3), dtype=np.uint8)
    b = a[64:128, 64:128]
    near, far = peak.ambiguity(a, b, quad)
    assert near > 0.99 and far < 0.95
    tiled = np.tile(b, (3, 3, 1))
    near, far = peak.ambiguity(tiled, b, quad)
    assert near > 0.99 and far > 0.99
    assert not peak.ambiguous([], {"kind": "embedded"})


def test_peak_does_not_create_new_matches():
    root = Path(__file__).resolve().parents[1] / "research/results/phase25"
    for name in ("coco", "stress", "scenes"):
        with (root / name / "pairs.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert all(
            r["peak"] <= r["spatial"] <= r["extra5"] <= r["peak_entered"] for r in rows
        )
        assert all(r["peak_err"] == r["spatial_err"] for r in rows if r["peak"] == "1")


def test_fixed_retrieval_budget():
    path = (
        Path(__file__).resolve().parents[1] / "research/results/phase26/retrieval.csv"
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    original = {(r["dataset"], r["scope"]): r for r in rows if r["scale"] == "actual"}
    assert len(original) == 12 and len(rows) == 108
    for r in rows:
        control = original[r["dataset"], r["scope"]]
        assert r["slots"] == control["slots"]
        assert int(r["total"]) - int(control["total"]) == int(r["won"]) - int(r["lost"])
