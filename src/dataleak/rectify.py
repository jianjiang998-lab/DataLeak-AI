"""Trainable RootSIFT correspondences and photometric checks after registration."""

import json
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files

import numpy as np
from PIL import Image, ImageOps
from scipy.special import expit

FEATURES = [
    "similarity",
    "margin",
    "ratio",
    "reverse_margin",
    "mutual",
    "scale",
    "support",
    "weighted_support",
]


def describe(im, limit):
    import cv2

    image = im.convert("L")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    gray = np.array(image)
    kp, d = cv2.SIFT_create(
        nfeatures=limit * 2, contrastThreshold=0.008
    ).detectAndCompute(gray, None)
    seen = set()
    ids = []
    for i in sorted(range(len(kp)), key=lambda i: -kp[i].response):
        point = tuple(round(x) for x in kp[i].pt)
        if point in seen:
            continue
        ids.append(i)
        seen.add(point)
        if len(ids) == limit:
            break
    xy = np.array(
        [(*kp[i].pt, kp[i].size, np.deg2rad(kp[i].angle)) for i in ids], np.float32
    ).reshape(-1, 4)
    ds = d[ids] if ids else np.empty((0, 128), np.float32)
    ds = np.sqrt(ds / np.maximum(ds.sum(1, keepdims=True), 1e-8))
    return gray, xy, ds


def candidates(left, right):
    """Rank mutual appearance and similarity-transform agreement without image labels."""
    _, a, x = left
    _, b, y = right
    if min(len(a), len(b)) < 3:
        return np.empty((0, 2), int), np.empty((0, len(FEATURES)), np.float32)
    sim = x @ y.T
    i = np.arange(len(a))
    j = sim.argmax(1)
    score = sim[i, j].copy()
    sim[i, j] = -1
    second = sim.max(1)
    sim[i, j] = score
    best = sim.argmax(0)
    sim[best, np.arange(len(b))] = -1
    reverse = sim.max(0)[j]
    mutual = best[j] == i
    margin = score - second
    ratio = np.sqrt(np.maximum(1 - score, 0) / np.maximum(1 - second, 1e-6))
    keep = np.argsort(ratio + 0.10 * (~mutual) - 0.16 * score, kind="stable")[:96]
    u, v = a[keep], b[j[keep]]
    scale = v[:, 2] / u[:, 2]
    angle = v[:, 3] - u[:, 3]
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    dx, dy = (u[None, :, :2] - u[:, None, :2]).T
    px, py = (v[None, :, :2] - v[:, None, :2]).T
    err = np.hypot(c * dx - s * dy - px, s * dx + c * dy - py)
    dist = np.hypot(px, py)
    agree = (dist > 6) & (err < 7 + 0.17 * dist)
    support = agree.sum(1)
    w = agree @ np.maximum(0, 1 - ratio[keep])
    feat = np.column_stack(
        (
            score[keep],
            margin[keep],
            ratio[keep],
            (score - reverse)[keep],
            mutual[keep],
            np.abs(np.log(scale)),
            np.log1p(support),
            np.log1p(w),
        )
    )
    return np.column_stack((keep, j[keep])), feat


def model():
    m = json.loads(files("dataleak").joinpath("correspondence.json").read_text())
    if m["features"] != FEATURES:
        raise ValueError("Correspondence model feature mismatch")
    return np.asarray(m["weights"]), m["bias"]


def project(left, right, ij, mode):
    import cv2

    if len(ij) < (5 if mode == "affine" else 7):
        return None
    a, b = left[0], right[0]
    x, y = left[1][ij[:, 0], :2], right[1][ij[:, 1], :2]
    if mode == "affine":
        H, mask = cv2.estimateAffine2D(x, y, ransacReprojThreshold=4, maxIters=400)
        if H is not None:
            H = np.vstack([H, [0.0, 0.0, 1.0]])
    else:
        H, mask = cv2.findHomography(
            x, y, cv2.RANSAC, 4, maxIters=600, confidence=0.995
        )
    if H is None or mask is None or not np.isfinite(H).all():
        return None
    use = mask.ravel().astype(bool)
    good = int(use.sum())
    if good < (5 if mode == "affine" else 7) or good < 0.3 * len(ij):
        return None
    spread = cv2.contourArea(cv2.convexHull(y[use])) / b.size
    if spread < 0.014 or cv2.contourArea(cv2.convexHull(x[use])) < 80:
        return None
    # Avoid singular projections or a pole crossing the matched region.
    if np.linalg.cond(H) > 1e9:
        return None
    inverse = np.linalg.inv(H)
    corners = (
        np.float64(
            [
                [0, 0, 1],
                [b.shape[1], 0, 1],
                [b.shape[1], b.shape[0], 1],
                [0, b.shape[0], 1],
            ]
        )
        @ inverse.T
    )
    if np.min(corners[:, 2]) * np.max(corners[:, 2]) <= 0:
        return None
    quad = corners[:, :2] / corners[:, 2:] / [a.shape[1], a.shape[0]]
    if np.abs(quad).max() > 8:
        return None
    size = (b.shape[1], b.shape[0])
    valid = cv2.warpPerspective(np.full_like(a, 255), H, size)
    valid = cv2.erode(valid, np.ones((11, 11), np.uint8)) == 255
    if valid.mean() < 0.09:
        return None
    warp = cv2.warpPerspective(a, H, size, flags=cv2.INTER_CUBIC)

    def corr(i, j):
        u = i[valid].astype(np.float64)
        v = j[valid].astype(np.float64)
        u -= u.mean()
        v -= v.mean()
        return float((u * v).sum() / max(1e-8, np.sqrt((u * u).sum() * (v * v).sum())))

    def detail(im):
        im = im.astype(np.float32)
        return cv2.GaussianBlur(im, (0, 0), 1.1) - cv2.GaussianBlur(im, (0, 0), 4.0)

    gray = corr(warp, b)
    fine = corr(detail(warp), detail(b))
    return {
        "method": mode,
        "inliers": good,
        "matched": len(ij),
        "spread": spread,
        "gray": gray,
        "detail": fine,
        "quad": quad.tolist(),
        "matrix": H.tolist(),
    }


def accepted(r):
    return r is not None and r["gray"] >= 0.74 and r["detail"] >= 0.43


def verify(a, b, params, ij, ft, reference=False):
    weights, bias = params
    p = expit(ft @ weights + bias)
    keep = (ft[:, 2] < 0.8) & (ft[:, 4] > 0) if reference else p >= 0.35
    pairs = ij[keep]
    return [
        r for k in ("affine", "perspective") if accepted(r := project(a, b, pairs, k))
    ]


def run(paths, pairs, n, ablate=False):
    import cv2

    params = model()
    ids = sorted({i for pair in pairs for i in pair})

    def one(i):
        with Image.open(paths[i]) as im:
            return describe(ImageOps.exif_transpose(im), 768 if i < n else 384)

    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(3) as pool:
            cache = dict(zip(ids, pool.map(one, ids), strict=True))

            def check(pair):
                i, j = map(int, pair)
                a, b = cache[i], cache[j]
                ij, ft = candidates(a, b)
                rows = []
                for ref in (True, False):
                    for r in verify(a, b, params, ij, ft, ref):
                        rows.append(dict(g=i, q=j, reference=ref, **r))
                    if rows and not ablate:
                        return [max(rows, key=lambda r: r["detail"])]
                return rows

            return [r for rows in pool.map(check, pairs) for r in rows]
    finally:
        cv2.setNumThreads(prev)
