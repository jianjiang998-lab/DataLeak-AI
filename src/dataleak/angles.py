"""Additional hypothesis search for cropped images rotated after enlargement."""

import numpy as np

from . import tiles

ANGLES = (-25, -15, 15, 25)


def straighten(im, angle, aspect):
    """Account for the aspect ratio before thumbnail normalization."""
    import cv2

    length = im.shape[0]
    mat = cv2.getRotationMatrix2D(((length - 1) / 2,) * 2, angle, 1.12)
    mat[0, 1] /= aspect
    mat[1, 0] *= aspect
    mat[:, 2] = (length - 1) / 2 * (1 - mat[:, :2].sum(axis=1))
    return cv2.warpAffine(im, mat, (length, length), borderMode=cv2.BORDER_REFLECT_101)


def search(images, n, ratios, device):
    import cv2

    views = [
        straighten(q, angle, ratio)
        for angle in ANGLES
        for q, ratio in zip(images[n:], ratios, strict=True)
    ]
    aug = np.concatenate([images[:n], views])
    scores, loc = tiles.retrieve(aug, n, device)
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in aug])
    small = tiles.resample(gray, 48)
    m = len(images) - n
    k = min(n, 2)
    top = np.argpartition(scores, -k, axis=0)[-k:]
    for j, ids in enumerate(top.T):
        for g in ids:
            info = tiles.align(gray[g], gray[n + j], small[g], small[n + j], loc[g, j])
            if info["aligned"] >= 0.94 and info["detail"] >= 0.58:
                yield {
                    "g": int(g),
                    "q": int(n + j % m),
                    "angle": ANGLES[j // m],
                    "tile": float(scores[g, j]),
                    **info,
                }


def supported(row):
    """Pre-specified for the second cohort after inspecting first-cohort failures."""
    return (
        row["box"] is not None and min(row["box"][2:]) >= 24 and row["detail"] >= 0.70
    )
