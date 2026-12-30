import csv
from pathlib import Path

import numpy as np
import pytest

from dataleak import chroma


def test_fallback_skips_covered_and_maps_sparse_query_ids(monkeypatch):
    calls = []

    def fake(gallery, queries, device):
        calls.append(queries.tolist())
        scores = np.ones((len(gallery), 5, len(queries)), dtype=np.float32)
        return scores, np.zeros_like(scores, dtype=np.int16)

    monkeypatch.setattr(chroma, "bank", fake)
    x = np.arange(10)
    result = chroma.search(x, 3, {3, 5, 6, 8}, "cpu")
    assert set(result) == {(i, j) for i in range(3) for j in (4, 7, 9)}
    assert not chroma.search(x, 3, set(range(3, 10)), "cpu")
    assert calls == [[4, 7, 9]]


def test_colour_bank_and_flat_image():
    torch = pytest.importorskip("torch")
    z = chroma.normalize_rgb(torch.ones(3, 16, 3))
    assert torch.isfinite(z).all() and not z.any()
    images = np.zeros((2, 192, 192, 3), np.uint8)
    scores, loc = chroma.bank(images, images[:1], "cpu")
    assert scores.shape == loc.shape == (2, 5, 1)
    assert np.isfinite(scores).all()
    assert (
        int(loc.min()) >= 0
        and sum((i - 3) ** 2 for i in chroma.GRIDS) <= np.iinfo(np.int16).max
    )


def test_near_full_competitors_require_same_query_and_stronger_anchor():
    def record(i, j, shift, score):
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) + np.array([shift, 0])
        return {
            "a": i,
            "b": j,
            "registration": {"quad": corners.tolist(), "gray": score, "detail": score},
        }

    anchor = record(0, 10, 0, 0.98)
    weak = record(1, 10, 0.25, 0.965)
    full = record(2, 10, 0.001, 0.975)
    stronger = record(3, 10, 0.25, 0.99)
    other = record(1, 11, 0.25, 0.965)
    exact = {"a": 4, "b": 10, "kind": "exact"}
    assert chroma.overlap(weak["registration"]) == pytest.approx(0.6)
    assert chroma.disambiguate([weak, other]) == [weak, other]
    assert chroma.disambiguate([anchor, weak, full, stronger, other, exact]) == [
        anchor,
        full,
        stronger,
        other,
        exact,
    ]
    assert chroma.overlap({"quad": [[0, 0]] * 4}) == 0


def test_holdout_counts_and_selected_candidates():
    results = Path(__file__).resolve().parents[1] / "research/results/phase9"
    with (results / "pairs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "test"]
    with (results / "verified.csv").open() as f:
        metrics = [r for r in csv.DictReader(f) if r["dataset"] == "test"]
    with (results / "retrieval.csv").open() as f:
        counts = [r for r in csv.DictReader(f) if r["dataset"] == "test"]
    for method in ("micro", "robust"):
        positives = {r["q"] for r in rows if r["truth"] == "1"}
        assert len(positives) == 480
        assert all(int(r[method]) <= int(r[method + "_candidate"]) for r in rows)
        for scope in ("all", "combined", "shifted", "0.25-0.75", "0.8-2", "2-5"):
            group = [r for r in rows if scope in ("all", r["kind"], r["band"])]
            summary = next(
                r for r in metrics if r["method"] == method and r["scope"] == scope
            )
            checks = next(
                r for r in counts if r["method"] == method and r["scope"] == scope
            )
            assert sum(
                r[method + "_candidate"] == r["truth"] == "1" for r in group
            ) == int(checks["found"])
            assert sum(r[method] == r["truth"] == "1" for r in group) == int(
                summary["tp"]
            )
            assert sum(r[method] == "1" and r["truth"] == "0" for r in group) == int(
                summary["fp"]
            )


def test_reports_use_the_same_measured_rows():
    from research.phase9.report import render

    root = Path(__file__).resolve().parents[1]
    assert (root / "docs/robust.html").read_text(encoding="utf8") == render()
    folder = root / "research/results/phase9"
    with (folder / "cli.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results) == 2
    assert all(r["only_cli"] == r["only_replay"] == "0" for r in results)
    with (folder / "real.csv").open() as f:
        validation = [
            r
            for r in csv.DictReader(f)
            if r["dataset"] == "validation" and r["scope"] == "all"
        ]
    assert len(validation) == 2 and all(
        (r["queries"], r["absent"]) == ("144", "48") for r in validation
    )
