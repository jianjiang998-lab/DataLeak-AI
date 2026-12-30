"""Paired source recovery tests within each panel. No aggregation across galleries."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from research.phase45.fit import write_csv

ROOT = Path(__file__).resolve().parents[1] / "results"


def compute():
    out = []
    for phase, group, old, new in [
        ("11", "test", "robust_candidate", "joint_candidate"),
        ("11", "test", "robust", "joint"),
        ("115", "crop", "joint", "precise"),
        ("12", "test", "precise", "consensus"),
        ("125", "pets", "precise", "consensus"),
        ("13", "textures", "robust", "consensus"),
    ]:
        with (ROOT / ("phase" + phase) / "pairs.csv").open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["dataset"] == group and r["truth"] == "1"
            ]
        assert rows and len({r["q"] for r in rows}) == len(rows)
        gain = sum(r[old] == "0" and r[new] == "1" for r in rows)
        loss = sum(r[old] == "1" and r[new] == "0" for r in rows)
        p = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
        out.append(
            {
                "phase": phase,
                "group": group,
                "old": old,
                "new": new,
                "positives": len(rows),
                "gain": gain,
                "loss": loss,
                "net": gain - loss,
                "exact_p": p,
            }
        )
    order = np.argsort([r["exact_p"] for r in out])
    prev = 0.0
    for j, i in enumerate(order):
        row = out[i]
        prev = max(prev, min(1.0, (len(out) - j) * row["exact_p"]))
        row["holm_p"] = prev
    return out


if __name__ == "__main__":
    write_csv(ROOT / "phase14/paired.csv", compute())
