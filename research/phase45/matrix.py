"""Build exact image-pair features from cached, label-blind matching runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak.adaptive import features, key, want_glue
from dataleak.geometry import passes


def assemble(run, folder):
    def read(path):
        return json.loads(path.read_text())

    kp, base = run / "kp", run / "base"
    z = np.load(folder / "tiles.npz")
    for cache in [kp, base]:
        assert np.array_equal(z["paths"], np.load(cache / "paths.npy"))
    n = z["scores"].shape[0]
    sift = read(kp / "sift.json")["rows"]
    glue = read(kp / "lightglue.json")["rows"]
    control = read(base / "hits.json")
    aligned = read(folder / "aligned.json")["pairs"]

    def orient(r):
        return (*key(r), r["flip"])

    keep = {orient(r) for r in sift if want_glue(r)}
    assert {orient(r) for r in sift} == {orient(r) for r in glue}
    gated = [r for r in glue if orient(r) in keep]
    pre = {(r["a"], r["b"]) for r in control}
    pool = pre | {key(r) for r in sift}
    exact = {(r["a"], r["b"]) for r in control if r["kind"] == "exact"}
    v4 = pre | {key(r) for r in sift if passes(r)}
    lg = {key(r) for r in glue if passes(r)}
    strong = {key(r) for r in aligned if r["aligned"] >= 0.965 and r["detail"] >= 0.55}
    pairs, x = features(
        np.load(base / "dinov2.npy"),
        np.load(base / "clip.npy"),
        n,
        control,
        sift,
        gated,
        z["scores"],
        aligned,
    )
    masks = {
        name: np.array([tuple(p) in subset for p in pairs])
        for name, subset in {
            "v4": v4,
            "exact": exact,
            "pool": pool,
            "geometry": {key(r) for r in sift},
            "lg8": lg,
            "fixed": v4 | strong,
            "tile_pool": {key(r) for r in aligned},
        }.items()
    }
    for limit in [8, 10, 12, 16, 20, 24]:
        valid = {key(r) for r in gated if passes(r) and r["inliers"] >= limit}
        valid.update(v4)
        masks[f"gate{limit}"] = np.array([tuple(p) in valid for p in pairs])
    np.savez(
        folder / "matrix.npz",
        pairs=pairs,
        x=x,
        paths=z["paths"],
        n=n,
        checks=len(sift),
        gated=len(gated),
        **masks,
    )
    print(len(pairs), x.shape, len(sift), len(gated))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("tiles", type=Path)
    a = p.parse_args()
    assemble(a.run, a.tiles)
