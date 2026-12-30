import numpy as np
import pytest
from PIL import Image

from dataleak import panel, verifier


def test_photo_frame_localization_and_near_copy(tmp_path):
    pytest.importorskip("cv2")
    from dataleak.tiles import load_images

    rng = np.random.default_rng(101)
    photo = rng.integers(0, 256, (160, 220, 3), dtype=np.uint8)
    screen = np.full((320, 500, 3), 25, dtype=np.uint8)
    screen[80:240, 140:360] = photo
    paths = [tmp_path / "reference.png", tmp_path / "query.png"]
    for x, path in zip((photo, screen), paths, strict=True):
        Image.fromarray(x).save(path)
    rgb = load_images(paths)
    pairs, candidates = panel.match(paths, rgb, 1, [])
    assert (0, 1) in candidates
    assert len(pairs) == 1 and pairs[0]["kind"] == "embedded"
    assert pairs[0]["local"]["intensity"] > 0.99
    original = {"a": 0, "b": 1, "kind": "exact"}
    assert panel.match(paths, rgb, 1, [original])[0] == [original]
    assert list(panel.frames(np.zeros((320, 500), np.uint8))) == []


def test_competing_sources_and_weak_rank_are_rejected(monkeypatch):
    def pair(g, rank=1):
        stats = [0.0] * 37
        stats[28] = 0.98
        return {"q": 5, "g": g, "joint_rank": rank, "joint_logit": 1.0}, stats

    assert verifier.logits([]).size == 0
    monkeypatch.setattr(verifier, "logits", lambda rows: np.full(len(rows), 2.5))
    assert not list(verifier.recover([pair(1), pair(2)], []))
    assert not list(verifier.recover([pair(1, 4)], []))
    assert not list(verifier.recover([pair(1)], [{"b": 5}]))
    out = list(verifier.recover([pair(1), pair(1)], []))
    assert len(out) == 1 and out[0]["review"]["reason"]
    assert out[0]["alignment"]["verifier_logit"] == 2.5


def test_verifier_matches_independent_training_formula():
    from research.phase115.verify import score

    z = np.random.default_rng(520).random((7, 37))
    rows = [
        {"row": {"gray": 0.9, "detail": 0.7, "outer": 0.8, "contrast": 4.0}, "stats": s}
        for s in z
    ]
    expected = score(rows, verifier.model())
    np.testing.assert_allclose(
        expected, verifier.logits([(r["row"], r["stats"]) for r in rows])
    )


def test_screenshot_development_and_confirmation_remain_separate():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "research/results/phase115"
    with (folder / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    with (folder / "verified.csv").open() as f:
        data = list(csv.DictReader(f))
    for r in data:
        values = [
            p
            for p in pairs
            if r["dataset"] == p["dataset"] and r["scope"] in ("all", p["band"])
        ]
        hits = [p for p in values if p[r["method"]] == "1"]
        assert sum(int(p["truth"]) for p in hits) == int(r["tp"])
        assert len(hits) == int(r["tp"]) + int(r["fp"])
        assert int(r["queries"]) == int(r["tp"]) + int(r["fn"]) + int(r["absent"])
    learned = [p for p in pairs if p["learned"] == "1"]
    assert len(learned) == 5 and all(p["uncertain"] == "1" for p in learned)
