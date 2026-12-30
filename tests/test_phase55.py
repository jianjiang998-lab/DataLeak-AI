import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataleak import rectify
from research.phase55.evaluate import DOMAINS, MODES

RESULTS = Path(__file__).resolve().parents[1] / "research/results/phase55"


def test_blank_images_and_thread_restoration(tmp_path):
    cv2 = pytest.importorskip("cv2")
    blank = tmp_path / "blank.png"
    Image.new("L", (64, 64)).save(blank)
    threads = cv2.getNumThreads()
    assert rectify.run([blank, blank], [(0, 1)], 1) == []
    assert cv2.getNumThreads() == threads
    with pytest.raises(FileNotFoundError):
        rectify.run([blank, tmp_path / "absent.png"], [(0, 1)], 1)
    assert cv2.getNumThreads() == threads


@pytest.mark.parametrize("mode", ["affine", "perspective"])
def test_projection_and_photometric_rejection(mode):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(52)
    im = rng.integers(0, 256, (216, 256), dtype=np.uint8)
    x = rng.uniform(28, 170, (40, 2)).astype(np.float32)
    H = np.float64([[0.9, 0.13, 6], [-0.1, 1.0, 25], [0.0, 0.0, 1.0]])
    if mode == "perspective":
        H[2, 0] = 0.0008
    y = cv2.perspectiveTransform(x[:, None, :], H)[:, 0]
    warped = cv2.warpPerspective(im, H, (256, 216), flags=cv2.INTER_CUBIC)
    pairs = np.tile(np.arange(len(x))[:, None], (1, 2))
    r = rectify.project((im, x), (warped, y), pairs, mode)
    assert rectify.accepted(r)
    assert np.asarray(r["quad"]).shape == (4, 2)
    assert not rectify.accepted(
        rectify.project((im, x), (255 - warped, y), pairs, mode)
    )
    assert rectify.project((im, x), (warped, y), pairs[:4], mode) is None
    assert rectify.project((im, x), (warped, y * 0), pairs, mode) is None


def test_local_model_alignment():
    pytest.importorskip("cv2")
    weights, bias = rectify.model()
    assert len(weights) == len(rectify.FEATURES)
    rng = np.random.default_rng(400)
    im = Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8))
    a = rectify.describe(im, 128)
    ij, x = rectify.candidates(a, a)
    assert len(ij) > 10 and np.isfinite(x).all()
    assert len(rectify.verify(a, a, (weights, bias), ij, x)) == 2


def test_paired_metrics():
    with (RESULTS / "pairs.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (RESULTS / "scores.csv").open() as f:
        totals = {
            (r["domain"], r["method"]): r
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    assert all(
        max(r["ratio"], r["learned"])
        == max(r["affine"], r["perspective"])
        == r["v55"]
        >= r["v5"]
        for r in cases
    )
    for domain in DOMAINS:
        rows = [r for r in cases if r["domain"] == domain]
        for m in MODES:
            t = totals[domain, m]
            assert int(t["tp"]) == sum(r[m] == r["truth"] == "1" for r in rows)
            assert int(t["fp"]) == sum(r[m] == "1" and r["truth"] == "0" for r in rows)
            assert int(t["tp"]) + int(t["fn"]) == {"mixed": 800, "field": 94}.get(
                domain, 400
            )


def test_real_source_provenance():
    rows = json.loads((RESULTS / "sources.json").read_text())
    assert len({r["source"] for r in rows}) == 94
    assert all(r["query_sha"] != r["reference_sha"] for r in rows)
    assert sum(r["kind"] == "screenshot" for r in rows) == 22
    assert sum(r["kind"] == "shared" for r in rows) == 48
    assert sum(r["kind"] == "recapture" for r in rows) == 24


def test_public_dashboard_has_no_photographs():
    from research.phase55.report import render

    page = render()
    assert '"cases":[]' in page and "__DATA__" not in page
    assert page == (RESULTS.parents[2] / "docs/geometry.html").read_text(
        encoding="utf8"
    )
