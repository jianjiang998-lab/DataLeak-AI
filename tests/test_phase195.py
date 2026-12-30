from collections import Counter

import numpy as np
import pytest
from PIL import Image

from dataleak import tiny


def test_each_source_read_once_and_order_preserved(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    files = [tmp_path / f"{i}.png" for i in range(6)]
    for i, path in enumerate(files):
        Image.new("RGB", (80, 40), (i, i, i)).save(path)
    old = Image.open
    opened = Counter()

    def count(path, *args, **kwargs):
        opened[path] += 1
        return old(path, *args, **kwargs)

    def check(a, b, aspect, *args):
        assert aspect == 2
        return {"value": int(np.mean(a)) * 10 + int(np.mean(b))}

    monkeypatch.setattr(Image, "open", count)
    monkeypatch.setattr(tiny, "refine", check)
    pairs = [(2, 5), (1, 4), (2, 3), (0, 5), (1, 5)]
    results = tiny.align(files, {k: (0, 0, 0.9) for k in pairs}, 3)
    assert [r["value"] for r in results] == [5, 14, 15, 23, 25]
    assert opened == Counter(files)
    assert tiny.align(files, {}, 3) == []


def test_extreme_replay_and_disjoint_ids():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "research/results/phase18/extreme"
    with (root / "pairs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    labels = [r for r in rows if r["truth"] == "1"]
    assert len(labels) == len({r["q"] for r in labels}) == 180
    assert [
        sum(int(r[k]) for r in labels) for k in ["before", "after", "v16", "top12"]
    ] == [131, 145, 83, 87]
    assert all(r["v16"] <= r["top12"] <= r["truth"] for r in rows)
