import csv
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from dataleak.adaptive import NAMES, predict
from dataleak.angles import supported
from research.phase5.report import render
from research.phase5.train import weights

ROOT = Path(__file__).resolve().parents[1]


def test_mining_only_resamples_training_negatives():
    scores = np.arange(101, dtype=float)
    labels = scores == 100
    rng = np.random.default_rng(43)
    w, chosen = weights(scores, labels, "primary", rng)
    assert chosen.tolist() == [99, 98]
    assert w[100] == 1 and w.sum() == 105
    rand, others = weights(scores, labels, "random", rng)
    assert len(others) == 2 and not labels[others].any() and rand.sum() == w.sum()
    assert weights(scores, labels, "uniform", rng)[0].sum() == 101


def test_angle_thresholds():
    good = {"box": [2, 6, 24, 24], "detail": 0.7}
    assert supported(good)
    assert not supported({**good, "detail": 0.69999})
    assert not supported({**good, "box": [4, 5, 23, 23]})
    assert not supported({**good, "box": None})


def test_scorer_inference():
    model = json.loads(files("dataleak").joinpath("generalize.json").read_text())
    assert model["features"] == NAMES and model["threshold"] == 0.225
    assert [len(l["bias"]) for l in model["layers"]] == [64, 24, 1]
    batch = np.random.default_rng(54).normal(size=(8, len(NAMES))).astype(np.float32)
    scores = predict(batch, model)
    assert scores.shape == (8,) and np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))
    np.testing.assert_allclose(scores, predict(batch[::-1], model)[::-1], atol=1e-6)


@pytest.mark.parametrize("phase", ["", "confirmation"])
def test_each_source_denominator(phase):
    path = ROOT / "research/results/phase5" / phase

    def read(name):
        with (path / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    pairs = read("pairs")
    for model in ["old_full", "old_lite", "core", "v5"]:
        for row in read("scores"):
            if row["model"] != model or row["domain"] not in (
                "coco",
                "textures",
                "flowers",
            ):
                continue
            group = [r for r in pairs if r["domain"] == row["domain"]]
            assert sum(int(r["truth"]) for r in group) == 300
            for flag, metric in [("0", "fp"), ("1", "tp")]:
                assert sum(int(r[model]) for r in group if r["truth"] == flag) == int(
                    row[metric]
                )
            assert all(int(r["core"]) <= int(r["v5"]) for r in group)


def test_report_does_not_distribute_photos():
    page = render()
    assert '"cases":[]' in page and "__JSON__" not in page
