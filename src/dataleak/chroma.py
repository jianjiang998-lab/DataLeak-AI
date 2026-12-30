"""Fallback for unknown colour shifts and rotations in normalized image coordinates."""

import numpy as np

from . import micro, tiny

GRIDS = (82, 65, 51, 40, 31, 24, 19)
ANGLES = (0, -15, 15, -30, 30)
ZOOM = 1.28
K = 12


def network():
    from torch import nn

    return nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, 64))


def normalize_rgb(x):
    from torch.nn import functional as F

    z = x - x.mean(-2, keepdim=True)
    # Per-channel contrast with a floor tied to the whole window.
    z = (
        z
        / (
            z.square().mean(-2, keepdim=True)
            + 0.35 * z.square().mean((-2, -1), keepdim=True)
            + 16
        ).sqrt()
    )
    return F.normalize(z.flatten(-2), dim=-1)


def bank(gallery, query, device, progress=None):
    return micro.bank(
        gallery,
        query,
        [1.0] * len(query),
        device,
        progress=progress,
        grids=GRIDS,
        angles=ANGLES,
        zoom=ZOOM,
        normalizer=normalize_rgb,
        model_factory=network,
        weights="chroma.npz",
    )


def search(rgb, n, covered, device):
    pending = [j for j in range(n, len(rgb)) if j not in covered]
    extra = {}
    for i in range(0, len(pending), 384):
        ids = pending[i : i + 384]
        scores, loc = bank(rgb[:n], rgb[ids], device)
        for (g, j), window in micro.windows(scores, loc, 0, K, ANGLES).items():
            extra[g, ids[j]] = window
        del scores, loc
    return extra


def align(paths, extra, n):
    if not extra:
        return []
    return tiny.align(paths, extra, n, GRIDS, zoom=ZOOM, square=True)


def overlap(row):
    """Return projected intersection over union, excluding degenerate quadrilaterals."""
    import cv2

    box = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    quad = np.float32(row["quad"])
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        return 0.0
    common, _ = cv2.intersectConvexConvex(box, quad)
    return max(0.0, common) / max(1.0, 1.0 + abs(cv2.contourArea(quad)) - common)


def disambiguate(pairs):
    """Suppress weaker shifted views only alongside a strong, nearly full-frame match."""
    from .retrieval import area

    anchors = {}
    views = {}
    for p in pairs:
        r = p.get("registration")
        if r is None or not 0.7 <= area(r) <= 1.4:
            continue
        j = p["b"]
        score = min(r["gray"], r["detail"])
        iou = overlap(r)
        if iou >= 0.93 and score >= 0.96:
            anchors[j] = max(score, anchors.get(j, 0))
        elif iou < 0.75:
            views[p["a"], j] = score
    return [
        p for p in pairs if views.get((p["a"], p["b"]), 1.0) >= anchors.get(p["b"], 0.0)
    ]


def accept(checked):
    return micro.rescue((r, s) for r, s in checked if s[28] >= 0.97 and s[32] < 0.15)


def extend(paths, pairs, rows):
    out = disambiguate(pairs)
    covered = {p["b"] for p in out}
    checked = micro.check(paths, [{**r, "descriptor": "chroma"} for r in rows], covered)
    out.extend(accept(checked))
    return sorted(out, key=lambda p: bool(p.get("review", {}).get("reason")))
