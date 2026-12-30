"""Shortlist square crop hypotheses from two opposing shear corrections."""

import numpy as np

from dataleak import cascade, chroma, micro

GRIDS = (106, 84, 67, 53, 42, 33, 26, 20)
ANGLES = (-29, -13, 13, 29)
ZOOM = 1.12


def propose(rgb, n, ids, device, limit=12):
    """Search both tilts. Keep one location per image across all eight views."""
    import cv2

    if not ids:
        return {}
    batch = []
    for sign in (-1, 1):
        mat = np.float32([[1, 0.18 * sign, -95.5 * 0.18 * sign], [0, 1, 0]])
        batch.extend(
            cv2.warpAffine(rgb[j], mat, (192, 192), borderMode=cv2.BORDER_REFLECT_101)
            for j in ids
        )
    winner = cascade.Winners(n, len(batch))
    micro.bank(
        rgb[:n],
        np.stack(batch),
        [1.0] * len(batch),
        device,
        winners=winner,
        angles=ANGLES,
        grids=GRIDS,
        zoom=ZOOM,
        normalizer=chroma.normalize_rgb,
        model_factory=chroma.network,
        weights="chroma.npz",
    )
    m = len(ids)
    left, right = winner.score[:, :m], winner.score[:, m:]
    scores = np.maximum(left, right)
    out = {}
    for col, j in enumerate(ids):
        for i in np.argsort(-scores[:, col], kind="stable")[:limit]:
            idx = col + m * int(left[i, col] < right[i, col])
            out[int(i), j] = (
                int(winner.location[i, idx]),
                ANGLES[winner.rotation[i, idx]],
                float(scores[i, col]),
            )
    return out


def verify(files, windows):
    """Refine against the unmodified query, leaving prior decisions untouched."""
    from . import realign

    rows = realign.retry(
        files,
        {"shear": windows},
        set(),
        budget=12,
        extra_grids={"shear": (GRIDS, ZOOM)},
    )
    for pair in realign.decide(micro.check(files, rows, set())):
        pair["review"]["reason"] = "shear"
        yield pair
