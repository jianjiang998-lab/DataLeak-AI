import csv
from pathlib import Path

import numpy as np
import pytest

from dataleak import micro, tiny

RESULTS = Path(__file__).resolve().parents[1] / "research/results/phase85"


def test_grid_indices_decode_all_scales():
    i = 0
    for size in micro.GRIDS:
        assert tiny.position(i, micro.GRIDS) == (size, 0, 0)
        i += (size - 3) ** 2
        assert tiny.position(i - 1, micro.GRIDS) == (size, size - 4, size - 4)
    assert i <= np.iinfo(np.int16).max
    with pytest.raises(ValueError):
        tiny.position(i, micro.GRIDS)


def test_learned_bank_keeps_best_location_and_offsets_queries():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    rgb = np.random.default_rng(23).integers(0, 256, (5, 192, 192, 3), dtype=np.uint8)
    scores, loc = micro.bank(rgb[:3], rgb[3:], [1.0, 0.81], "cpu")
    assert scores.shape == (3, 3, 2)
    assert np.isfinite(scores).all() and abs(scores).max() < 1.0001
    found = micro.windows(scores, loc, 17, 1)
    for j in range(2):
        i, v = np.unravel_index(scores[:, :, j].argmax(), (3, 3))
        assert found[i, 17 + j] == (loc[i, v, j], micro.ANGLES[v], scores[i, v, j])
    assert len(micro.search(rgb, 3, [1.0, 0.81], "cpu")) == 6
    with pytest.raises(ValueError):
        micro.bank(rgb[:3], rgb[3:], [1.0], "cpu")


def test_rescue_same_source_dedup_and_ambiguity():
    s = np.ones(37) * 0.5
    s[28] = 0.97
    s[32] = 0.09
    row = {"g": 1, "q": 24, "quad": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    matches = list(micro.rescue([(row, s), (row, s)]))
    assert len(matches) == 1 and matches[0]["alignment"]["refined"]
    assert not list(micro.rescue([(row, s), ({**row, "g": 0}, s)]))
    for i, bad in [(28, 0.94), (32, 0.24), (30, 12)]:
        wrong = s.copy()
        wrong[i] = bad
        assert not list(micro.rescue([(row, wrong)]))


def test_rejection_preserves_exact_and_strong_pairs():
    for kind in ("embedded", "exact"):
        assert micro.keep({"kind": kind})
    assert not micro.keep({"kind": "tiny", "review": {"reason": "weak"}})
    r = {"quad": [[0.2, 0], [1.2, 0], [1.2, 1], [0.2, 1]], "gray": 0.92, "detail": 0.94}
    assert not micro.keep({"kind": "rectified", "registration": r})
    assert micro.keep(
        {"kind": "rectified", "registration": {**r, "gray": 0.99, "detail": 0.99}}
    )


def test_holdout_pair_level_reconciliation():
    def read(name):
        with (RESULTS / (name + ".csv")).open() as f:
            return [r for r in csv.DictReader(f) if r["dataset"] == "test"]

    pairs = read("pairs")
    assert len({(r["g"], r["q"]) for r in pairs}) == len(pairs)
    assert len({r["q"] for r in pairs if r["truth"] == "1"}) == 480
    for method in ("priority", "micro", "raw_rgb"):
        for scope in ("all", "0.25-0.75", "0.8-2", "2-5"):
            selected = [r for r in pairs if scope == "all" or r["band"] == scope]
            hit = next(
                r
                for r in read("verified")
                if r["method"] == method and r["scope"] == scope
            )
            cand = next(
                r
                for r in read("retrieval")
                if r["method"] == method and r["band"] == scope
            )
            assert int(cand["found"]) == sum(
                r["truth"] == r[method + "_candidate"] == "1" for r in selected
            )
            assert int(hit["tp"]) == sum(
                r["truth"] == r[method] == "1" for r in selected
            )
            assert int(hit["fp"]) == sum(
                r["truth"] == "0" and r[method] == "1" for r in selected
            )
            assert all(
                int(r[method]) <= int(r[method + "_candidate"]) for r in selected
            )


def test_cli_and_real_measurements():
    from research.phase85.report import render

    assert (RESULTS.parents[2] / "docs/micro.html").read_text(
        encoding="utf8"
    ) == render()
    with (RESULTS / "cli.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all(
        r["only_replay"] == r["only_cli"] == "0" for r in rows
    )
    with (RESULTS / "real.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "all"]
    for method in ("priority", "micro"):
        assert sum(int(r["queries"]) for r in rows if r["method"] == method) == 600
