import shutil

import pytest
from PIL import Image

from dataleak import audit


def test_exact_matches_across_splits_only(tmp_path, monkeypatch):
    for split in audit.SPLITS:
        (tmp_path / split).mkdir()
        Image.new("RGB", (20, 10), "orange").save(tmp_path / split / "原图.png")
    shutil.copyfile(tmp_path / "train/原图.png", tmp_path / "train/alias.png")
    Image.new("RGB", (20, 10), "orange").save(tmp_path / "test/encoded.bmp")
    (tmp_path / "test/bad.jpg").write_bytes(b"invalid")
    monkeypatch.setattr(
        audit, "features", lambda *args: pytest.fail("computed features")
    )
    result = audit.audit(tmp_path, encoder="exact")
    assert len(result["pairs"]) == 5 and len(result["skipped"]) == 1
    for pair in result["pairs"]:
        a, b = (result["images"][pair[key]] for key in ("a", "b"))
        assert pair["kind"] == "exact"
        assert audit.SPLITS.index(a["split"]) < audit.SPLITS.index(b["split"])
        assert a["thumb"] == b["thumb"] and a["thumb"]
    assert not next(i for i in result["images"] if i["path"].endswith(".bmp"))["thumb"]


def test_exact_bounds_and_file_change(tmp_path, monkeypatch):
    for split in audit.SPLITS:
        (tmp_path / split).mkdir()
        Image.new("RGB", (10, 10)).save(tmp_path / split / "a.png")
    samples, _ = audit.collect(tmp_path, exact=True)
    (tmp_path / "test/a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        audit.exact_pairs(tmp_path, samples)
    monkeypatch.setattr(audit, "MAX_PAIRS", 2)
    with pytest.raises(ValueError, match="Over 2"):
        audit.exact_pairs(tmp_path, samples)


def test_exact_size_cap(tmp_path, monkeypatch):
    for split in audit.SPLITS:
        (tmp_path / split).mkdir()
        Image.new("RGB", (10, 10)).save(tmp_path / split / "a.png")
    monkeypatch.setattr(audit, "MAX_IMAGES", 1)
    assert len(audit.audit(tmp_path, encoder="exact")["images"]) == 3
    monkeypatch.setattr(audit, "MAX_EXACT", 2)
    with pytest.raises(ValueError, match="limited to 2"):
        audit.audit(tmp_path, encoder="exact")
