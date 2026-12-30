import json
import shutil
import sys

import numpy as np
import pytest
from PIL import Image, ImageOps

from dataleak.audit import audit, compare
from dataleak.cli import main, render, write_report


@pytest.fixture()
def dataset(tmp_path):
    for split in ["train", "test", "val"]:
        (tmp_path / split).mkdir()
    im = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (32, 32), dtype=np.uint8)
    )
    im.save(tmp_path / "train/a.png")
    ImageOps.mirror(im).save(tmp_path / "test/b.png")
    return tmp_path


def test_mirror(dataset):
    assert audit(dataset)["pairs"][0]["kind"] == "mirror"
    assert audit(dataset, mirror=False)["pairs"] == []


def test_exact_and_dedup(dataset):
    shutil.copy(dataset / "train/a.png", dataset / "val/c.png")
    data = audit(dataset)
    assert [m["kind"] for m in data["pairs"]] == ["exact", "mirror", "mirror"]
    assert all(m["a"] < m["b"] for m in data["pairs"])


def test_same_split(dataset):
    shutil.copy(dataset / "train/a.png", dataset / "train/d.png")
    assert len(audit(dataset)["pairs"]) == 2


def test_flat(dataset):
    Image.new("RGB", (32, 32), "white").save(dataset / "train/a.png")
    Image.new("RGB", (32, 32), "black").save(dataset / "test/b.png")
    assert not audit(dataset)["pairs"]
    shutil.copy(dataset / "train/a.png", dataset / "test/b.png")
    assert audit(dataset)["pairs"][0]["kind"] == "exact"


def test_invalid(dataset):
    (dataset / "val/c.jpg").write_bytes(b"bad")
    assert audit(dataset)["skipped"][0]["path"] == "val/c.jpg"
    (dataset / "test/b.png").unlink()
    with pytest.raises(ValueError, match="two subfolders"):
        audit(dataset)


def test_symlink(dataset):
    try:
        (dataset / "val/shortcut.png").symlink_to(dataset / "train/a.png")
    except OSError:
        pytest.skip("Link creation unavailable")
    assert len(audit(dataset)["images"]) == 2


@pytest.mark.parametrize("args", [{"radius": -1}, {"radius": 64}, {"min_corr": 1.1}])
def test_bounds(args):
    with pytest.raises(ValueError):
        compare([], **args)


def test_safe_html():
    assert "</script><script>alert(0)" not in render(
        {"name": "</script><script>alert(0)"}
    )


def test_cli(dataset, monkeypatch):
    before = (dataset / "train/a.png").read_bytes()
    out = dataset / "results"
    monkeypatch.setattr(sys, "argv", ["dataleak", str(dataset), "--out", str(out)])
    main()
    data = json.loads((out / "findings.json").read_text())
    assert "thumb" not in data["images"][0]
    text = (out / "report.html").read_text(encoding="utf-8")
    assert "__DATA__" not in text and "image/jpeg" in text
    with pytest.raises(ValueError):
        write_report(data, out)
    assert before == (dataset / "train/a.png").read_bytes()
