import csv
from pathlib import Path

import numpy as np

from dataleak import soft


def test_smooth_path_is_narrow_and_preserves_prior_matches(monkeypatch):
    row = {
        "gray": 0.97,
        "detail": 0.7,
        "outer": 0.90,
        "contrast": 0.7,
        "g": 1,
        "q": 3,
        "quad": [],
    }
    assert soft.eligible(row)
    assert not any(
        soft.eligible({**row, **change})
        for change in (
            {"gray": 0.9},
            {"outer": 0.78},
            {"contrast": 0.1},
            {"contrast": 1.5},
            {"detail": 0.12},
        )
    )
    stats = np.full(37, 0.75)
    stats[32] = 0.05
    monkeypatch.setattr(soft.micro, "adjust", lambda paths, r: (r, stats))
    monkeypatch.setattr(soft.evidence, "photo", lambda _: None)
    local = np.full(15, 0.8)
    local[13] = 0.1
    monkeypatch.setattr(soft.footprint, "measure", lambda *a: local)
    paths = [None] * 4
    assert not list(soft.recover(paths, [row], {3}))
    assert not list(soft.recover(paths, [row, {**row, "g": 2}], set()))
    (p,) = list(soft.recover(paths, [row, row], set()))
    assert p["review"]["reason"] == "soft" and p["alignment"]["refined"]


def test_weak_evidence_benchmark():
    root = Path(__file__).resolve().parents[1] / "research/results/phase15"
    with (root / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["truth"]) for r in rows) == 300
    assert all(r["before"] <= r["after"] for r in rows)
    changes = [r for r in rows if r["before"] != r["after"]]
    assert len(changes) == 4 and sum(int(r["truth"]) for r in changes) == 3
    assert sum(int(r["truth"]) == 0 for r in changes) == 1


def test_strict_has_separate_detail_gate(monkeypatch):
    row = {
        "g": 0,
        "q": 1,
        "contrast": 0.6,
        "gray": 0.96,
        "detail": 0.8,
        "outer": 0.9,
        "quad": [],
    }
    stats = np.full(37, 0.75)
    stats[8], stats[32] = 0.10, 0.05
    monkeypatch.setattr(soft.micro, "adjust", lambda paths, r: (r, stats))
    monkeypatch.setattr(soft.evidence, "photo", lambda _: None)
    f = np.full(15, 0.8)
    f[13] = 0.1
    monkeypatch.setattr(soft.footprint, "measure", lambda *a: f)
    assert not list(soft.recover([None] * 2, [row], set(), strict=True))
    assert len(list(soft.recover([None] * 2, [row], set(), strict=False))) == 1
