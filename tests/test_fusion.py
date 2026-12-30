import json
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dataleak import embeddings
from dataleak.audit import audit
from dataleak.cli import render
from dataleak.fusion import NAMES, candidates, scan, score
from research.train_fusion import cutoff, train


def test_directional_gaps_include_ties():
    m = np.array([[0.9, 0.9, 0.5], [0.8, 0.7, 0.6]], dtype=np.float32)
    i, j, x = candidates((m,), k=2)
    gaps = {(a, b): float(g) for a, b, g in zip(i, j, x[:, 1], strict=True)}
    assert gaps[0, 0] == pytest.approx(0.1)
    assert gaps[0, 1] == pytest.approx(0.2)
    assert gaps[1, 1] == pytest.approx(-0.1)
    assert gaps[1, 2] == pytest.approx(0.1)
    i, j, x = candidates((np.ones((2, 2), dtype=np.float32),))
    assert np.all(x[:, 1] == 0)


def test_symmetry_and_budget():
    m = np.random.default_rng(42).normal(size=(35, 30)).astype(np.float32)

    def mapping(mat):
        i, j, x = candidates((mat,), 2)
        assert len(i) <= 2 * sum(mat.shape)
        return {(int(a), int(b)): tuple(z) for a, b, z in zip(i, j, x, strict=True)}

    assert mapping(m) == {(b, a): v for (a, b), v in mapping(m.T).items()}


def test_singletons():
    _, _, v = candidates((np.ones((1, 1), np.float32),))
    assert v[0, 1] == 0
    with pytest.raises(ValueError):
        candidates((np.ones((1, 2)),), k=1)


def test_params_and_monotonicity():
    model = json.loads(files("dataleak").joinpath("fusion.json").read_text())
    assert model["features"] == list(NAMES)
    assert min(model["weights"]) >= 0
    x = np.zeros((1, len(NAMES)))
    assert score(x, model)[0] < model["threshold"]
    assert np.all(score(np.eye(len(NAMES)), model) >= score(x, model)[0])


def test_fit_and_tied_cutoffs():
    x = np.array(
        [
            [0.98, 0.4, 0, 0, 0, 0],
            [0.99, 0.2, 0, 0, 0, 0],
            [0.1, 0.7, 0, 0, 0, 0],
            [0.3, 0.8, 0, 0, 0, 0],
        ]
    )
    y = np.array([True, True, False, False])
    model = train(x, y, (0, 1), False)
    assert model["weights"][1] == 0
    assert min(score(x[:2], model)) > max(score(x[2:], model))
    assert cutoff(np.array([0.9, 0.7, 0.7, 0.6]), y, y, np.zeros_like(y)) == 0.7


def test_preserves_classical_and_split_order():
    items = [
        SimpleNamespace(split=s, pixels=np.zeros((5, 256)))
        for s in ["train", "train", "val", "test"]
    ]
    x = np.eye(4, dtype=np.float32)
    x[3] = x[1]
    pairs, meta = scan(
        items, [{"a": 0, "b": 2, "kind": "exact"}], {"dinov2": x, "clip": x}
    )
    assert [(p["a"], p["b"]) for p in pairs] == [(0, 2), (1, 3)]
    assert pairs[0]["kind"] == "exact"
    assert pairs[1]["fusion"] >= meta["threshold"]


def test_fusion_cli_flow(tmp_path, monkeypatch):
    for folder, color in [("train", "black"), ("test", "white")]:
        (tmp_path / folder).mkdir()
        Image.new("RGB", (32, 32), color).save(tmp_path / folder / "img.png")

    def fake(paths, key, **kw):
        return np.array([[1, 0], [0, 1]], dtype=np.float32), {
            "device": "cpu",
            "dim": 2,
            "extract_s": 0.1,
        }

    monkeypatch.setattr(embeddings, "encode", fake)
    out = audit(tmp_path, encoder="fusion")
    assert not out["pairs"]
    assert set(out["settings"]["encoders"]) == {"dinov2", "clip"}
    assert "融合得分" in render(out)
