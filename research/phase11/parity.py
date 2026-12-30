"""Compare all 31 model inputs against the prior offline implementation."""

import argparse
from pathlib import Path

import numpy as np

from dataleak import cascade, joint
from research.phase10.ranking import extract


def parity(base):
    rows, _, pairs, x = extract(base, "test")
    root = base / "p9/test"
    banks = []
    for p in ("micro", "chroma"):
        with np.load(root / (p + ".npz")) as z:
            bank = cascade.Winners(10000, len(rows))
            bank.update(0, z["scores"], z["loc"])
            banks.append(bank)
    with np.load(root / "neighbors.npz") as z:
        ranks = {name: (z[name],) for name in ("global", "patch", "trained", "tile")}
    offset = 0
    for j, q, g, lists, order, score, a, b in joint.order(
        banks, ranks, 10000, list(range(10000, 10000 + len(rows)))
    ):
        idx = slice(offset, offset + len(g))
        np.testing.assert_array_equal(g, pairs[idx, 0])
        np.testing.assert_array_equal(j, pairs[idx, 1])
        np.testing.assert_allclose(
            joint.features(g, lists, banks, j), x[idx], rtol=1e-6, atol=1e-6
        )
        offset += len(g)
    assert offset == len(x)
    print("Matched", x.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    parity(p.parse_args().base)
