import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataleak import tiny
from dataleak.cli import write_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/results/phase7"


def test_window_decoding():
    start = 0
    for grid in tiny.GRIDS:
        assert tiny.position(start) == (grid, 0, 0)
        start += (grid - 3) ** 2
        assert tiny.position(start - 1) == (grid, grid - 4, grid - 4)
    for bad in (-1, start):
        with pytest.raises(ValueError):
            tiny.position(bad)


def test_window_top_ranks_and_rotations():
    scores = np.zeros((2, 3, 1), np.float32)
    scores[1, 2, 0] = 0.90
    loc = np.arange(6).reshape(scores.shape)
    out = tiny.hypotheses(scores, loc, 21)
    assert set(out) == {(0, 21), (1, 21)}
    assert out[1, 21][:2] == (5, 21)


def test_cpu_search_and_flat_images():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    rgb = np.zeros((2, 192, 192, 3), np.uint8)
    pool = tiny.search(rgb, 1, [1.0], "cpu")
    assert set(pool) == {(0, 1)}
    assert tiny.refine(rgb[0, :, :, 0], rgb[1, :, :, 0], 1.0, 0, 0) is None


def test_affine_recovery():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(
        rng.integers(0, 256, (460, 460), dtype=np.uint8), (3, 3), 0.8
    )
    q = cv2.resize(img[100:140, 100:140], (192, 192), interpolation=cv2.INTER_CUBIC)
    hit = tiny.refine(img, q, 1, 10 * 43 + 10, 0)
    assert hit and hit["gray"] > 0.95
    np.testing.assert_allclose(
        np.asarray(hit["quad"]) * 460,
        [[100, 100], [140, 100], [140, 140], [100, 140]],
        atol=0.6,
    )


def test_competition_skips_ambiguity_and_existing_pairs():
    def row(i, j, value):
        return {
            "g": i,
            "q": j,
            "gray": value,
            "detail": value,
            "outer": value,
            "contrast": 4,
        }

    data = [
        row(0, 5, 0.98),
        row(1, 5, 0.97),
        row(0, 6, 0.98),
        row(0, 7, 0.98),
        row(1, 7, 0.85),
        row(2, 8, 0.44),
    ]
    assert [(p["a"], p["b"]) for p in tiny.choose(data, {6})] == [(0, 7)]


def test_zoom_generated_from_source_and_stays_out_of_json(tmp_path):
    pytest.importorskip("cv2")
    img = Image.new("RGB", (200, 100), "red")
    img.paste((20, 220, 80), (50, 25, 150, 75))
    img.save(tmp_path / "source.png")
    images = [{"path": "source.png", "size": img.size}, {"size": (60, 30)}]
    pairs = [
        {
            "a": 0,
            "b": 1,
            "alignment": {
                "quad": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
            },
        }
    ]
    thumbs = tiny.previews(tmp_path, images, pairs)
    preview = Image.open(io.BytesIO(base64.b64decode(thumbs["0"])))
    assert preview.size == (240, 120) and preview.getpixel((120, 60))[1] > 205
    path = write_report(
        {"images": images, "pairs": pairs, "previews": thumbs}, tmp_path / "report"
    )
    assert thumbs["0"] in path.read_text()
    assert "previews" not in json.loads(path.with_name("findings.json").read_text())


def test_phase7_counts():
    def rows(key):
        with (DATA / key).open() as f:
            return list(csv.DictReader(f))

    pairs = rows("pairs.csv")
    for s in rows("scores.csv"):
        selected = [
            p
            for p in pairs
            if p["cohort"] == s["cohort"]
            and (s["scope"] == "all" or s["scope"] in (p["band"], p["kind"]))
        ]
        hits = [p for p in selected if p[s["method"]] == "1"]
        tp = sum(int(p["truth"]) for p in hits)
        assert (tp, len(hits) - tp) == (int(s["tp"]), int(s["fp"]))
        assert sum(int(p["truth"]) for p in selected) == int(s["positive"])
    assert len(rows("candidates.csv")) == 1200


def test_rebuild_report_and_panels():
    from research.phase7.report import render

    assert render() == (ROOT / "docs/tiny.html").read_text(encoding="utf8")
    with (DATA / "panel_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert all(r["efficient"] == r["tiny"] for r in pairs)
    assert '"data:image/' not in render()
