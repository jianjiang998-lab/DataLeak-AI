import csv
from pathlib import Path

from dataleak import guard


def test_local_ambiguity():
    local = [0.0] * 15
    assert guard.reject("soft", 0.15, local, 2.1, 0.4)
    assert guard.reject("soft", 0.15, local, 1.0, 0.99)
    assert not guard.reject("soft", 0.15, local, 2.0, 0.98)
    assert guard.reject("native", 0.2, local, 4.1, 0.98)
    local[1], local[13] = 0.8, 0.19
    assert guard.reject("native", 0.2, local, 1.0, 0.8)
    local[3] = 0.3
    assert not guard.reject("native", 0.2, local, 1.0, 0.8)
    safe = [
        {"kind": "exact"},
        {
            "kind": "tiny",
            "alignment": {"detail": 0.91},
            "review": {"reason": "soft", "detail": 0.17},
        },
    ]
    assert guard.filter_pairs([], safe) == safe


def test_guard_replay_and_unseen_scene_errors():
    root = Path(__file__).resolve().parents[1] / "research/results/phase22"
    for name, correct, wrong, misplaced in [
        ("flowers", 81, 0, 0),
        ("pets", 53, 0, 0),
        ("scenes", 71, 2, 2),
    ]:
        with (root / name / "pairs.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert all(r["guard"] <= r["native"] <= r["entered"] for r in rows)
        selected = [r for r in rows if int(r["guard"])]
        errors = [float(r["guard_err"]) for r in selected if r["truth"] == "1"]
        assert len(selected) - len(errors) == wrong
        assert sum(d <= 0.1 for d in errors) == correct
        assert sum(d > 0.1 for d in errors) == misplaced
