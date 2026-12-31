import csv
import json
from pathlib import Path

import numpy as np
import pytest

from research.phase29.learn import COLUMNS, additions, predict

ROOT = Path(__file__).resolve().parents[1] / "research/results/phase29"


@pytest.mark.parametrize("name", ["linear", "mlp"])
def test_score_ignores_identifiers(name):
    model = json.loads((ROOT / (name + ".json")).read_text())
    row = dict.fromkeys(COLUMNS, 0.5)

    def sample(g, q):
        return ({**row, "g": g, "q": q}, [0.1] * 37, [0.2] * 15, [0.3] * 2)

    result = predict([sample(1, 2), sample(10, 200)], model)
    assert np.isfinite(result).all()
    assert result[0] == pytest.approx(result[1])
    assert predict([], model).size == 0


def test_shadow_scoring_never_overrides_existing_match(monkeypatch):
    from dataleak import guard, peak

    monkeypatch.setattr(guard, "ambiguous", lambda *args: False)
    monkeypatch.setattr(peak, "ambiguous", lambda *args: False)
    records = [({"g": i, "q": j},) for i, j in enumerate([3, 4, 4, 5, 6])]
    assert list(additions([], records, [20, 1, 2, -1, float("nan")], {3}, 1)) == [2]


def test_scoring_ablation():
    with (ROOT / "transfer.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    for row in rows:
        assert 0 < float(row["ap"]) <= 1
        assert int(row["added"]) == sum(
            int(row[k]) for k in ("wrong", "misplaced", "localized")
        )


def test_field_results_are_paired():
    with (ROOT / "field.csv").open() as f:
        metrics = [r for r in csv.DictReader(f) if r["scene"] == "all"]
    with (ROOT / "pairs.csv").open() as f:
        detail = list(csv.DictReader(f))
    assert len(metrics) == 7
    for row in metrics:
        chosen = [item for item in detail if item[row["method"]] == "1"]
        assert sum(int(item["truth"]) for item in chosen) == int(row["correct"])
        assert len(chosen) == int(row["correct"]) + int(row["wrong"])
        assert int(row["positive"]) + int(row["absent"]) == 480
