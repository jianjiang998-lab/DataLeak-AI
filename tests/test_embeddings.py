import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dataleak import embeddings as emb
from dataleak.audit import audit
from dataleak.cli import render


def test_consensus_requires_both():
    items = [SimpleNamespace(split=s) for s in ["train", "train", "val", "test"]]
    vectors = {
        "dinov2": np.array([[1.0, 0.0]] * 4),
        "clip": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
    }
    base = [{"a": 0, "b": 3, "kind": "exact"}]
    hits = emb.merge(items, base, vectors, {"dinov2": 0.99, "clip": 0.8})
    assert [(h["a"], h["b"]) for h in hits] == [(0, 3), (0, 2), (1, 3)]
    assert hits[0]["kind"] == "exact" and hits[0]["scores"]["clip"] == 0.0
    assert hits[1]["kind"] == "embedding"
    assert "scores" not in base[0]


def test_single_model_and_range():
    items = [SimpleNamespace(split=s) for s in ["val", "test"]]
    vec = {"clip": np.array([[1.0, 0.0], [0.8, 0.6]])}
    assert len(emb.merge(items, [], vec, {"clip": 0.8})) == 1
    assert not emb.merge(items, [], vec, {"clip": 0.81})
    with pytest.raises(ValueError):
        emb.merge(items, [], vec, {"clip": 1.1})


def test_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(
        emb, "urlopen", lambda *a, **kw: pytest.fail("Unexpected remote call")
    )
    with pytest.raises(ValueError, match="Missing"):
        emb.weights("clip", tmp_path)
    path = tmp_path / (emb.MODELS["clip"][3] + ".safetensors")
    path.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="checksum"):
        emb.weights("clip", tmp_path)


def test_reject_corrupted_download(monkeypatch, tmp_path):
    monkeypatch.setattr(emb, "urlopen", lambda *a, **kw: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="Invalid"):
        emb.weights("dinov2", tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_embedding_only(monkeypatch, tmp_path):
    for split, color in [("train", "black"), ("test", "white")]:
        (tmp_path / split).mkdir()
        Image.new("RGB", (24, 24), color).save(tmp_path / split / "file.png")

    def fake(paths, key, **kw):
        assert len(paths) == 2
        return np.array([[1.0, 0.0], [1.0, 0.0]]), {
            "device": "cpu",
            "extract_s": 0.1,
            "dim": 2,
        }

    monkeypatch.setattr(emb, "encode", fake)
    data = audit(tmp_path, encoder="both")
    assert data["pairs"] == [
        {"a": 0, "b": 1, "kind": "embedding", "scores": {"clip": 1.0, "dinov2": 1.0}}
    ]
    assert all(i["thumb"] for i in data["images"])
    assert "模型新增" in render(data)
    json.dumps(data, allow_nan=False)


def test_batch_limits():
    with pytest.raises(ValueError):
        emb.encode(["a"], "clip", batch_size=0)
