import numpy as np
from sklearn.datasets import load_digits

from research.experiment import SEEDS, detection, partitions


def test_splits():
    x, y = load_digits(return_X_y=True)
    assert len(np.unique(x, axis=0)) == len(x)
    for seed in SEEDS:
        a, b, c = partitions(y, seed)
        assert len(np.unique(np.r_[a.ravel(), b.ravel(), c.ravel()])) == 1400
        assert np.all(y[a[:, :16]] == y[b[:, :16]])


def test_protocol(tmp_path):
    rows = detection(tmp_path)
    assert rows[0]["tp"] == 20 and rows[0]["fp"] == 0
    assert all(row["tp"] + row["fn"] == 120 for row in rows)
    assert rows[-1]["tp"] >= rows[-2]["tp"]


def test_calibration_keeps_classic_positives():
    from research.vision_benchmark import calibrate, optimize

    d = np.array([[0.1, 0.83, 0.97, 0.68]])
    c = np.array([[0.1, 0.92, 0.84, 0.99]])
    truth = np.array([[True, True, False, False]])
    base = np.array([[True, False, False, False]])
    assert calibrate(d, c, truth, base) == (0.83, 0.92)
    assert optimize(d, truth, base) == 0.83


def test_calibration_no_extras():
    from research.vision_benchmark import calibrate

    scores = np.array([[1.0, 0.999]])
    truth = np.array([[True, False]])
    assert calibrate(scores, scores, truth, truth) == (1.0, 1.0)
