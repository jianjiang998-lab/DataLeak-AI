import numpy as np
import pytest
from PIL import Image, ImageOps

from dataleak.audit import features
from dataleak.local import accepts, aligned_tokens, propose, refine
from research.evaluate_local import iou


def test_asymmetric_crop_in_either_order():
    pytest.importorskip("cv2")
    img = Image.fromarray(
        np.random.default_rng(8).integers(0, 255, (96, 96), dtype=np.uint8)
    )
    crop = ImageOps.mirror(
        img.crop((18, 30, 66, 78)).resize(img.size, Image.Resampling.BICUBIC)
    )
    x = np.array([features(im)[1][0].reshape(16, 16) for im in (img, crop)], np.float32)
    for k in (0, 1):
        sim, boxes = propose(x, np.array([k]), np.array([1 - k]))
        assert sim[0] > 0.85
        assert tuple(boxes[0]) == (3, 5, 8, 8, 1, k)
        xywh, intensity, detail = refine(np.asarray(img), np.asarray(crop), boxes[0])
        assert xywh == (18, 30, 48, 48)
        assert min(intensity, detail) > 0.94


def test_constant_no_match():
    blocks = np.zeros((2, 16, 16), np.float32)
    s, _ = propose(blocks, np.array([0]), np.array([1]))
    assert s[0] == 0
    s, _ = propose(blocks, np.array([], int), np.array([], int))
    assert not len(s)


def test_patch_alignment():
    a = np.random.default_rng(4).normal(size=(8, 8, 32))
    a /= np.linalg.norm(a, axis=2, keepdims=True)
    assert aligned_tokens(a, a, (0, 0, 96, 96), False) == pytest.approx(1.0, abs=1e-5)
    assert aligned_tokens(a, a[:, ::-1], (0, 0, 96, 96), True) == pytest.approx(
        1.0, abs=1e-5
    )
    assert aligned_tokens(a, a[:, ::-1], (0, 0, 96, 96), False) < 0.3


def test_token_gate():
    a = {"intensity": 0.97, "detail": 0.55, "token": 0.35}
    assert accepts(a) and not accepts(a, "pixel")
    assert not accepts(dict(a, token=0.34))
    assert accepts(dict(a, token=0.0, detail=0.8))
    assert not accepts(dict(a, intensity=0.969, token=1.0, detail=1.0))
    with pytest.raises(ValueError):
        accepts(a, "bad")


def test_iou_xywh():
    assert iou((0, 0, 8, 8), (0, 0, 4, 4)) == 0.25
    assert iou((0, 0, 3, 3), (4, 5, 7, 7)) == 0


def test_fusion_preserved_with_local(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from dataleak import embeddings
    from dataleak.audit import audit

    source = Image.fromarray(
        np.random.default_rng(4).integers(0, 255, (96, 96), dtype=np.uint8)
    )
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    source.save(tmp_path / "train/a.png")
    source.save(tmp_path / "test/a.png")
    source.crop((18, 30, 66, 78)).resize(source.size).save(tmp_path / "test/b.png")

    def encode(paths, key, **kw):
        if kw.get("patch_sink") is not None:
            kw["patch_sink"].fill(0)
        return np.eye(len(paths), dtype=np.float32), {}

    monkeypatch.setattr(embeddings, "encode", encode)
    before = audit(tmp_path, encoder="fusion")
    after = audit(tmp_path, encoder="local")
    assert after["pairs"][: len(before["pairs"])] == before["pairs"]
    assert after["pairs"][-1]["kind"] == "local"
    assert after["settings"]["local"]["added"] == 1
