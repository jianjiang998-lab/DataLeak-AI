import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.sparse import csr_matrix

from dataleak.geometry import (
    LIMIT,
    WIDTH,
    check_geometry,
    counts,
    passes,
    points,
    ratio_pairs,
    sample_pairs,
    shortlist,
)
from research.phase4.evaluate import measure


def test_candidate_union_and_mirror_mapping():
    words = csr_matrix(np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=np.float32))
    pairs = shortlist(words, 2, np.array([[1, 0], [0, 1], [0, 1]]))
    assert pairs == [(0, 2, True, "bow"), (1, 2, False, "both")]
    data = np.ones((4, LIMIT, WIDTH), np.float32)
    data[3, :, 0] = 5
    assert next(sample_pairs(data, pairs, 2, 3))[1][0, 0] == 5
    with pytest.raises(ValueError):
        shortlist(words, 0, np.ones((3, 3)))


def test_no_phantom_points_and_small_sets():
    pytest.importorskip("cv2")
    data = points(np.zeros((100, 120), np.uint8))
    assert not np.any(data)
    data[:15, 2] = 1
    assert counts(data[None])[0] == 8
    assert ratio_pairs(data[:1], data).shape == (0, 2)
    assert not passes(check_geometry(data, data, []))


def test_sift_and_homography():
    pytest.importorskip("cv2")
    img = np.random.default_rng(99).integers(0, 256, (256, 260), dtype=np.uint8)
    a = points(img)
    a = a[: counts(a[None])[0]]
    assert len(a) > 32
    np.testing.assert_allclose(np.linalg.norm(a[:, 6:], axis=1), 1, atol=1e-5)
    b = a.copy()
    b[:, :2] = a[:, :2] * 0.8 + 10
    matches = ratio_pairs(a, b)
    ev = check_geometry(a, b, matches)
    assert passes(ev) and ev["inliers"] == len(a)
    b[:, 1] = 5
    assert not passes(check_geometry(a, b, matches))


def test_spread_ratio_and_inlier_gates():
    row = {"matched": 20, "inliers": 8, "spread": 0.003}
    assert passes(row)
    for changes in [{"matched": 23}, {"inliers": 7}, {"spread": 0.00299}]:
        assert not passes({**row, **changes})
    assert measure(4, 1, 8)["f1"] == round(8 / 13, 6)


def test_transforms_are_reproducible():
    pytest.importorskip("cv2")
    from research.phase4.prepare import EDITS, edit

    im = Image.fromarray(
        np.random.default_rng(11).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    )
    for kind in EDITS:
        blob, area = edit(im, kind, np.random.default_rng(34))
        assert (blob, area) == edit(im, kind, np.random.default_rng(34))
        assert Image.open(io.BytesIO(blob)).size == im.size
        lo, hi = {"area05": (0.05, 0.10), "area10": (0.10, 0.20)}.get(kind, (0.2, 0.5))
        assert lo - 0.005 < area < hi + 0.005


def test_hybrid_keeps_previous_hits(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from types import SimpleNamespace

    import dataleak.geometry as geo

    im = Image.fromarray(
        np.random.default_rng(12).integers(0, 256, (200, 300), dtype=np.uint8)
    )
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    for p in paths:
        im.save(p)
    monkeypatch.setattr(
        geo, "visual_words", lambda data, n, device: csr_matrix(np.ones((5, 2)))
    )
    items = [SimpleNamespace(split=x) for x in ["train", "test", "test"]]
    prev = [{"a": 0, "b": 1, "kind": "exact"}]
    hits, meta = geo.scan_hybrid(items, prev, paths, {"dinov2": np.eye(3)}, "cpu")
    assert hits[:1] == prev and len(hits) == 2 and meta["added"] == 1
    assert hits[1]["b"] == 2 and hits[1]["kind"] == "geometry"


def test_packaged_scores_match_pair_records():
    import csv

    root = Path(__file__).parents[1] / "research/results/phase4"

    def read(name):
        with (root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    rows = read("pairs")
    assert all(int(r["hybrid"]) == max(int(r["control"]), int(r["sift"])) for r in rows)
    for score in read("scores"):
        hits = [r for r in rows if int(r[score["method"]])]
        assert sum(int(r["positive"]) for r in hits) == int(score["tp"])
        assert len(hits) == int(score["tp"]) + int(score["fp"])
