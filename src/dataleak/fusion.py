"""Local copy verification using bidirectional retrieval and learned late fusion."""

import json
from importlib.resources import files
from itertools import combinations

import numpy as np
from scipy.special import expit

from .audit import MAX_PAIRS, SPLITS

CHANNELS = ("dinov2", "clip", "structure")
NAMES = CHANNELS + tuple(f"{k}_gap" for k in CHANNELS)
K = 8


def similarities(left, right, a, b, pixels):
    """Three score matrices. Use the strongest one-sided alignment in either direction."""
    d = np.clip(left @ right.T, -1, 1)
    c = np.clip(a @ b.T, -1, 1)
    x, y = pixels
    g = x[:, 0] @ y[:, 0].T
    for view in range(1, x.shape[1]):
        for i in range(0, len(x), 256):
            rows = slice(i, i + 256)
            np.maximum(g[rows], x[rows, view] @ y[:, 0].T, out=g[rows])
            np.maximum(g[rows], x[rows, 0] @ y[:, view].T, out=g[rows])
    return d, c, np.clip(g, -1, 1)


def _neighbors(values, mask, k):
    """Mark row-wise top-k and return best and runner-up scores with bounded scratch memory."""
    n = min(values.shape[1], k)
    best = np.empty(len(values), np.float32)
    second = best.copy()
    for offset in range(0, len(values), 128):
        row = slice(offset, offset + 128)
        block = values[row]
        idx = np.argpartition(block, -n, axis=1)[:, -n:]
        np.put_along_axis(mask[row], idx, True, axis=1)
        tops = np.sort(np.take_along_axis(block, idx, axis=1), axis=1)
        best[row] = tops[:, -1]
        second[row] = tops[:, -2] if n > 1 else tops[:, -1]
    return best, second


def candidates(mats, k=K):
    """Union across directions and modalities. A gap compares to the best *other* match."""
    if k < 2 or not mats or min(mats[0].shape) < 1:
        raise ValueError("Empty split or k < 2")
    found = np.zeros_like(mats[0], dtype=bool)
    summaries = []
    for mat in mats:
        summaries.append((_neighbors(mat, found, k), _neighbors(mat.T, found.T, k)))
    i, j = np.where(found)
    vals, gaps = [], []
    for mat, ((r1, r2), (c1, c2)) in zip(mats, summaries, strict=True):
        s = mat[i, j]
        # If there is a tie for first place, the runner-up is also tied.
        row = s - np.where(s == r1[i], r2[i], r1[i])
        col = s - np.where(s == c1[j], c2[j], c1[j])
        if mat.shape[1] == 1:
            row = col
        if mat.shape[0] == 1:
            col = row
        vals.append(s)
        gaps.append(np.maximum(row, col))
    return i, j, np.column_stack(vals + gaps)


def score(features, model):
    """Lightweight inference. No serialized Python objects or training dependency."""
    cols = [NAMES.index(col) for col in model["features"]]
    x = features[:, cols].astype(np.float64)
    return expit(x @ np.asarray(model["weights"]) + model["bias"])


def scan(items, base, vectors):
    model = json.loads(
        files("dataleak").joinpath("fusion.json").read_text(encoding="utf8")
    )
    groups = [
        np.array([i for i, x in enumerate(items) if x.split == s], dtype=int)
        for s in SPLITS
    ]
    hits = {(p["a"], p["b"]): dict(p) for p in base}
    pixels = np.stack([x.pixels for x in items]).astype(np.float32)
    d, c = vectors["dinov2"], vectors["clip"]
    for lft, rgt in combinations([g for g in groups if g.size], 2):
        mats = similarities(d[lft], d[rgt], c[lft], c[rgt], (pixels[lft], pixels[rgt]))
        rows, cols, features = candidates(mats, model["k"])
        scores = score(features, model)
        for pos in np.flatnonzero(scores >= model["threshold"]):
            i, j = int(lft[rows[pos]]), int(rgt[cols[pos]])
            if (i, j) not in hits:
                hits[i, j] = {
                    "a": i,
                    "b": j,
                    "kind": "embedding",
                    "fusion": float(scores[pos]),
                    "structure": float(features[pos, 2]),
                    "gaps": features[pos, 3:].tolist(),
                }
            if len(hits) > MAX_PAIRS:
                raise ValueError("Over 5,000 pairs. Try a smaller dataset.")
        del mats
    for (i, j), p in hits.items():
        p["scores"] = {
            k: float(np.clip(x[i] @ x[j], -1, 1)) for k, x in vectors.items()
        }
    return sorted(
        hits.values(), key=lambda p: (p["kind"] != "exact", -p.get("fusion", 0))
    ), {"threshold": model["threshold"], "k": model["k"], "version": model["version"]}
