import csv
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from dataleak import retrieval as search
from research.phase6.report import render

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/results/phase6"


def test_projection_weights():
    with (
        files("dataleak").joinpath("local_descriptor.npz").open("rb") as f,
        np.load(f, allow_pickle=False) as data,
    ):
        assert data["0.weight"].shape == (160, 384)
        assert data["2.weight"].shape == (64, 160)
        assert np.all(data["scale"] >= 0.1)
        assert all(np.isfinite(data[k]).all() for k in data.files)


def test_dense_and_training_shapes():
    pytest.importorskip("torch")
    x = np.random.default_rng(4).normal(size=(6, 16, 16, 384)).astype(np.float16)
    for trained, shape in [(False, (64, 384)), (True, (256, 64))]:
        a, b = search.banks(x, 4, "cpu", trained)
        assert a.shape == (4, *shape)
        assert b.shape == (2, 16, shape[1])
        np.testing.assert_allclose(
            np.linalg.norm(b.astype(float), axis=2), 1, atol=0.001
        )


def test_vote_matches_bruteforce_and_handles_empty_probes():
    pytest.importorskip("torch")
    rng = np.random.default_rng(81)
    g = rng.normal(size=(131, 4, 8)).astype(np.float32)
    q = rng.normal(size=(72, 16, 8)).astype(np.float32)
    q[1] = 0
    q[2, 5:] = 0
    scores = search.vote(g, q, "cpu")
    expected = np.einsum("gij,qkj->gqki", g, q).max(-1).sum(-1) / np.maximum(
        1, np.any(q, axis=-1).sum(1)
    )
    np.testing.assert_allclose(scores, expected, atol=2e-6)


def test_fusion_budget_and_pair_indices():
    ranks = {
        k: np.array([[1, 0], [0, 1]])
        for k in ("tile", "patch", "global", "trained", "disk", "superpoint")
    }
    old, new = search.pools(ranks, [(0, 2, True, "bow")], 2)
    assert new == old == {(1, 2), (0, 2), (1, 3), (0, 3)}
    assert search.fusion(ranks).shape == (2, 2)


def test_competing_views_keep_duplicate_sources_and_crops():
    def row(i, side, score):
        return {
            "g": i,
            "q": 9,
            "quad": [[0, 0], [side, 0], [side, side], [0, side]],
            "gray": score,
            "detail": score,
        }

    evidence = [row(0, 1, 0.999), row(1, 1, 0.98), row(2, 1, 0.93), row(3, 0.3, 0.78)]
    prev = [
        {"kind": "exact", "a": 4, "b": 9},
        {"kind": "adaptive", "a": 5, "b": 9, "adaptive": {"score": 0.35}},
    ]
    assert {p["a"] for p in search.select(prev, evidence)} == {0, 1, 3, 4}
    assert search.select([], evidence[2:])[0]["a"] == 2


def test_report_totals_and_no_embedded_examples():
    with (DATA / "queries.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1294
    assert all(r["old"] <= r["extended"] for r in rows)
    with (DATA / "retrieval.csv").open() as f:
        for r in csv.DictReader(f):
            values = [
                int(x[r["method"]]) for x in rows if r["scope"] in ("all", x["scope"])
            ]
            assert (sum(values), len(values)) == (int(r["found"]), int(r["total"]))
    assert (
        json.loads((DATA / "audit.json").read_text())["holdout"]["identical_pixels"]
        == 0
    )
    assert '"cases":[]' in render()
    assert render() == (ROOT / "docs/retrieval.html").read_text(encoding="utf8")


def test_paired_scans():
    with (DATA / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    with (DATA / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            hits = [
                p for p in pairs if p["scope"] == r["scope"] and p[r["method"]] == "1"
            ]
            tp = sum(p["truth"] == "1" for p in hits)
            assert (tp, len(hits) - tp) == (int(r["tp"]), int(r["fp"]))
