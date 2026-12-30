import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataleak import priority

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/results/phase75"


def test_model_shape_and_permutation_equivariance():
    x = np.random.default_rng(756).random((10, 37))
    net = priority.model()
    assert priority.features(x).shape == (10, 26)
    y = priority.score(x, net)
    assert net["threshold"] == -1 and np.isfinite(y).all()
    np.testing.assert_allclose(y[::-1], priority.score(x[::-1], net))


def test_no_candidate_loss_with_alternative_sources(monkeypatch):
    pytest.importorskip("cv2")

    def stub(a, b, row):
        s = [0.0] * 37
        s[0] = a
        s[8] = 0.95
        return s

    monkeypatch.setattr(priority, "evidence", stub)
    monkeypatch.setattr(priority, "score", lambda *args: np.ones(1))
    quad = [[0, 0], [0, 0.2], [0.2, 0.2], [0.2, 0]]
    pairs = [
        {"kind": "tiny", "a": i, "b": j, "alignment": {"quad": quad}}
        for i, j in [(0, 3), (1, 3), (2, 3), (0, 4)]
    ]
    pairs.append({"kind": "exact", "a": 0, "b": 5})
    result = priority.prioritize([8, 1, 2, 10, 11, 12], pairs)
    assert len(result) == 5
    assert result[-1]["review"]["reason"] == "competing" and result[-1]["b"] == 3
    assert all(not p.get("review", {}).get("reason") for p in result[:-1])
    assert not next(x for x in result if x["kind"] == "exact").get("review")


def test_margin_and_rule_reasons(monkeypatch):
    monkeypatch.setattr(priority, "score", lambda *_: np.array([-2.0]))
    r = [0.0] * 37
    r[0] = 15.0
    out = priority.assess(
        [((2, 3), "tiny", r), ((2, 4), "rectified", r), ((2, 5), "tiny", None)]
    )
    assert out[2, 3]["reason"] == "weak"
    assert out[2, 4]["reason"] == "margin" and (2, 5) not in out


def test_evidence_on_identity_and_unavailable_projection(tmp_path):
    pytest.importorskip("cv2")
    a = tmp_path / "sample.jpg"
    x = np.random.default_rng(56).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    Image.fromarray(x).save(a)
    row = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    raw = priority.evidence(a, a, row)
    assert len(raw) == 37 and np.isfinite(raw).all()
    assert raw[8] > 0.999 and priority.error(raw) < 0.1
    row["quad"] = (np.array(row["quad"]) + 2).tolist()
    assert priority.evidence(a, a, row) is None


def test_totals_and_coverage():
    with (DATA / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    for row in pairs:
        assert int(row["all"]) == int(row["priority"]) + int(row["extra"])
        assert bool(row["reason"]) == bool(int(row["extra"]))
    with (DATA / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            hits = [
                p for p in pairs if p["scope"] == r["scope"] and p[r["method"]] == "1"
            ]
            tp = sum(int(p["truth"]) for p in hits)
            assert tp == int(r["tp"]) and len(hits) - tp == int(r["fp"])
            assert len({p["q"] for p in hits if p["present"] == "0"}) == int(
                r["alerts"]
            )
    assert set(json.loads((DATA / "intervals.json").read_text())) == {"open", "blind"}


def test_dashboard_and_threshold_replay():
    from research.phase75.report import render

    assert render() == (ROOT / "docs/priority.html").read_text(encoding="utf8")
    with (DATA / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["all"] == "0":
                continue
            weak = r["reason"] in ("weak", "competing") or (
                r["margin"] != "" and float(r["margin"]) < -1
            )
            assert weak == bool(int(r["extra"]))
