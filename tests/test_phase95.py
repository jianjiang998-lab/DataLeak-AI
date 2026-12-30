import numpy as np
import pytest

from dataleak import cascade, chroma, micro


def test_winners_preserves_ties_and_query_offsets():
    n = 23
    m = 133
    ids = [2 * j + 100 for j in range(m)]
    rng = np.random.default_rng(95)
    scores = rng.integers(0, 8, (n, 5, m)).astype(np.float32)
    loc = rng.integers(0, 16000, (n, 5, m)).astype(np.int16)
    store = cascade.Winners(n, m)
    for j in range(0, n, 8):
        store.update(j, scores[j : j + 8], loc[j : j + 8])
    old = micro.windows(scores, loc, 0, 12, chroma.ANGLES)
    expected = {(g, ids[q]): value for (g, q), value in old.items()}
    assert store.pick(ids, chroma.ANGLES, 12) == expected


def test_compact_search_matches_exhaustive_cpu():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    rgb = np.random.default_rng(9503).integers(
        0, 256, (11, 192, 192, 3), dtype=np.uint8
    )
    ratios = [1.0, 1.2, 0.75, 0.97]
    for flag in [False, True]:
        old = (
            chroma.search(rgb, 7, set(), "cpu")
            if flag
            else micro.search(rgb, 7, ratios, "cpu")
        )
        actual = cascade.search(rgb, 7, ratios, {8, 10}, "cpu", flag)
        assert actual == {k: v for k, v in old.items() if k[1] not in (8, 10)}


def test_skip_both_searches_on_exact(monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("A resolved query was searched again")

    monkeypatch.setattr(micro, "bank", never)
    exact = [{"a": 0, "b": 1, "kind": "exact"}]
    out, proposed = cascade.run([], np.empty((2,)), 1, [1.0], "cpu", exact, [], True)
    assert out == exact and not proposed


def test_public_measurements():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "research/results/phase95"
    with (folder / "equivalence.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all(
        r["pair_delta"] == r["changed_evidence"] == "0" for r in rows
    )
    with (folder / "speed.csv").open() as f:
        timing = list(csv.DictReader(f))
    assert len(timing) == 8 and all(float(r["seconds"]) > 0 for r in timing)
