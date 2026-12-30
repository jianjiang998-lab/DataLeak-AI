"""Photometric evidence for prioritizing ambiguous detections. No pairs discarded."""

import numpy as np
from PIL import Image, ImageOps


def evidence(left, right, row):
    import cv2

    def image(path):
        with Image.open(path) as img:
            if img.width * img.height > 40_000_000:
                raise ValueError("Image too large")
            im = ImageOps.exif_transpose(img).convert("RGB")
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            return np.asarray(im)

    ref = image(left)
    q = image(right)
    quad = (
        np.array(row["quad"], np.float32) * np.float32([ref.shape[1], ref.shape[0]])
        - 0.5
    )
    target = np.float32([[0, 0], [96, 0], [96, 96], [0, 96]]) - 0.5
    mat = cv2.getPerspectiveTransform(quad, target)
    a = cv2.warpPerspective(ref, mat, (96, 96), flags=cv2.INTER_CUBIC).astype(
        np.float32
    )
    b = cv2.resize(q, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = (
        cv2.warpPerspective(np.ones(ref.shape[:2], np.uint8) * 255, mat, (96, 96))
        == 255
    )
    mask[:12] = False
    mask[-12:] = False
    mask[:, :12] = False
    mask[:, -12:] = False
    if mask.sum() < 96:
        return None

    def correlation(x, y):
        x = x[mask].copy()
        y = y[mask].copy()
        x -= x.mean(0)
        y -= y.mean(0)
        return (x * y).sum(0) / np.maximum(
            1e-3, np.sqrt((x * x).sum(0) * (y * y).sum(0))
        )

    def residual(x, y):
        x = x[mask].copy()
        y = y[mask].copy()
        scale = np.clip((y.std(0) + 0.5) / (x.std(0) + 0.5), 0.72, 1.35)
        offset = np.clip(y.mean(0) - scale * x.mean(0), -24, 24)
        return np.array(
            [
                np.mean(abs(x * scale + offset - y)),
                np.quantile(abs(x * scale + offset - y), 0.9),
            ]
        )

    def blur(x, k):
        return cv2.GaussianBlur(x, (0, 0), k)

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)

    ga = gray(a)
    gb = gray(b)
    stats = [
        *residual(blur(a, 1), blur(b, 1)),
        *correlation(a, b),
        np.mean(abs(a[mask] - b[mask])),
        np.mean(abs(a[mask].mean(0) - b[mask].mean(0))),
        np.mean(abs(a[mask].std(0) - b[mask].std(0))),
    ]
    for k in [0.6, 1, 2, 4]:
        x, y = blur(ga, k) - blur(ga, 2 * k), blur(gb, k) - blur(gb, 2 * k)
        stats.extend(
            [
                correlation(x, y),
                np.mean(abs(x[mask] - y[mask])),
                np.std(x[mask]),
                np.std(y[mask]),
            ]
        )
    stats.extend(refined(a, b, mask))
    return list(map(float, stats))


def error(stats):
    return stats[0] + 0.1 * stats[5] + 4 * (1 - stats[8])


def assess(records, learned=True):
    """Separate ambiguous crops while preserving every accepted match."""
    weights = model() if learned else None
    low = {}
    for key, kind, stats in records:
        if stats is None:
            continue
        j = key[1]
        low[j] = min(low.get(j, float("inf")), error(stats))
    result = {}
    for key, kind, stats in records:
        if stats is None:
            continue
        gap = error(stats) - low[key[1]]
        reason = None
        margin = float(score([stats], weights)[0]) if learned else None
        if gap > 1:
            reason = "competing"
        elif kind == "tiny" and error(stats) > 12 and stats[8] < 0.8:
            reason = "weak"
        elif learned and margin < weights["threshold"]:
            reason = "margin"
        result[key] = {
            "margin": round(margin, 5) if learned else None,
            "reason": reason,
            "error": round(error(stats), 5),
            "gap": round(gap, 5),
            "detail": round(stats[8], 5),
        }
    return result


def prioritize(paths, pairs):
    from .retrieval import area

    records = []
    for p in pairs:
        row = p.get("alignment") or p.get("registration")
        if not row or area(row) > 0.3:
            continue
        key = p["a"], p["b"]
        records.append((key, p["kind"], evidence(paths[key[0]], paths[key[1]], row)))
    decisions = assess(records)
    for p in pairs:
        key = p["a"], p["b"]
        if key in decisions:
            p["review"] = decisions[key]
    return sorted(pairs, key=lambda p: bool(p.get("review", {}).get("reason")))


def refined(a, b, mask):
    """Estimate remaining subpixel shift, then compare bandpass and colour residuals."""
    import cv2

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)

    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    def corr(x, y):
        u = x[mask].astype(np.float64)
        v = y[mask].astype(np.float64)
        u -= u.mean()
        v -= v.mean()
        return np.clip((u * v).mean() / max(1e-5, u.std() * v.std()), -1, 1)

    identity = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            gray(b),
            gray(a),
            identity.copy(),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 1e-4),
            mask.astype(np.uint8) * 255,
            3,
        )
        if (
            not np.isfinite(warp).all()
            or abs(warp[:, :2] - identity[:, :2]).max() > 0.075
            or abs(warp[:, 2]).max() > 4
        ):
            warp = identity
    except cv2.error:
        warp = identity
    aligned = cv2.warpAffine(
        a, warp, (96, 96), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC
    )
    if corr(gray(aligned), gray(b)) > corr(gray(a), gray(b)):
        a = aligned
    x = gray(a)
    y = gray(b)
    stats = []
    for k in [0.55, 1.0, 2.0]:
        u, v = blur(x, k) - blur(x, 2 * k), blur(y, k) - blur(y, 2 * k)
        stats.extend(
            [corr(u, v), np.mean(abs(u[mask] - v[mask])) / (1 + np.std(v[mask]))]
        )
    aa = blur(a, 0.7)[mask].astype(float)
    bb = blur(b, 0.7)[mask].astype(float)
    da = aa - aa.mean(0)
    db = bb - bb.mean(0)
    gains = np.clip((da * db).mean(0) / (0.1 + (da * da).mean(0)), 0.7, 1.4)
    delta = bb.mean(0) - gains * aa.mean(0)
    diff = abs(aa * gains + np.clip(delta, -28, 28) - bb)
    stats.extend(
        [
            diff.mean(),
            np.quantile(diff, 0.9),
            diff.mean() / (2 + bb.std(0).mean()),
            np.std(gains),
            np.max(abs(delta)),
        ]
    )
    for color in (0, 2):
        u = a[:, :, color] - a[:, :, 1]
        v = b[:, :, color] - b[:, :, 1]
        stats.append(corr(blur(u, 1.4), blur(v, 1.4)))
    return stats


def features(x):
    """Log transform residuals, correlation distances and bandpass ratios."""
    x = np.asarray(x, dtype=np.float64)
    values = [
        np.log1p(x[:, i]) for i in [0, 1, 5, 6, 7, 25, 27, 29, 30, 31, 32, 33, 34]
    ]
    values.extend(
        np.log(np.maximum(1.005 - x[:, i], 0.001))
        for i in [8, 12, 16, 20, 24, 26, 28, 35, 36]
    )
    values.extend(
        np.log((0.1 + x[:, i]) / (0.1 + x[:, i + 1])) for i in [10, 14, 18, 22]
    )
    return np.column_stack(values)


def model():
    import json
    from importlib.resources import files

    return json.loads(files("dataleak").joinpath("priority.json").read_text())


def score(x, weights):
    return features(x) @ np.array(weights["weights"]) + weights["bias"]
