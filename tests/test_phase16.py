import csv
import json
from pathlib import Path

import numpy as np
import pytest

from dataleak import priority, realign, verifier


def test_distinct_competitors_and_weak_edges(monkeypatch):
    def check(g, q, v, outer=0.8):
        return {"g": g, "q": q, "z": v, "outer": outer, "detail": 0.6}, np.full(37, 0.8)

    checks = [
        check(1, 7, 1),
        check(1, 7, 1.1),
        check(2, 8, 1),
        check(0, 8, 0.7),
        check(0, 9, np.nan),
        check(2, 10, 5, 0.58),
        check(0, 11, 0.4),
    ]
    monkeypatch.setattr(verifier, "logits", lambda batch: [r["z"] for r, s in batch])
    monkeypatch.setattr(
        priority, "assess", lambda batch: {k: {"margin": 1} for k, _, _ in batch}
    )
    (p,) = realign.decide(checks)
    assert (p["a"], p["b"]) == (1, 7)
    assert (
        p["alignment"]["verifier_logit"] == 1.1 and p["review"]["reason"] == "realign"
    )


def test_retry_fair_budget_skip_and_flat(monkeypatch):
    pytest.importorskip("cv2")
    im = np.zeros((64, 64), np.uint8)
    assert realign.improve(im, im, 1.0, 0, 0, (16,), 1) is None
    monkeypatch.setattr(
        realign.evidence, "photo", lambda p: np.zeros((10, 10, 3), np.uint8)
    )
    monkeypatch.setattr(realign, "improve", lambda *a: {"detail": 0.5, "outer": 0.7})
    tables = {
        s: {(g, q): (1, 0, float(g)) for q in [6, 7] for g in range(6)}
        for s in ("micro", "chroma", "fine")
    }
    rows = realign.retry([None] * 8, tables, {6}, budget=6)
    assert len(rows) == 6 and {r["q"] for r in rows} == {7}
    assert {r["descriptor"] for r in rows} == set(tables)
    assert {r["g"] for r in rows} == {4, 5}


@pytest.mark.parametrize("name,n", [("pets", 300), ("flowers", 240)])
def test_identical_candidate_universe(name, n):
    folder = Path(__file__).resolve().parents[1] / "research/results/phase16" / name
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["truth"]) for r in rows) == n
    assert sum(int(r["truth"]) * int(r["entered"]) for r in rows) == summary["entered"]
    assert all(
        r["base"] <= r["new"] <= r["entered"] and r["rank4"] == r["new"] for r in rows
    )
    assert all(r["local"] == "1" for r in rows if r["base"] != r["new"])
