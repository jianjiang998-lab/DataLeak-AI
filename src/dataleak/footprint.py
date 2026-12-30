"""Check detail at the resolution of the matched source region."""

import numpy as np

from . import evidence


def measure(a, b, quad):
    import cv2

    corners = np.float32(quad) * [a.shape[1], a.shape[0]] - 0.5
    side = np.sqrt(abs(cv2.contourArea(corners.astype(np.float32))))
    size = int(np.clip(np.rint(side / 8), 4, 12)) * 8
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]]) - 0.5
    H = cv2.getPerspectiveTransform(dst, corners.astype(np.float32))
    x = cv2.warpPerspective(
        a,
        H,
        (size, size),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    y = cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA)

    def center(z):
        return z[size // 8 : -size // 8, size // 8 : -size // 8]

    def normalize(z):
        u = z.astype(np.float32)
        c = center(u)
        return (u - c.mean((0, 1))) / np.maximum(8, c.std((0, 1)))

    u, v = normalize(x), normalize(y)

    def blur(z, k):
        return cv2.GaussianBlur(z, (0, 0), k)

    def cells(z):
        return (
            center(z)
            .reshape(3, size // 4, 3, size // 4, -1)
            .transpose(0, 2, 1, 3, 4)
            .reshape(9, -1)
        )

    def corr(p, q):
        return (p * q).mean(-1) / np.sqrt(
            (0.00001 + (p * p).mean(-1)) * (0.00001 + (q * q).mean(-1))
        )

    features = [np.log1p(side)]
    for scale in (0.55, 1.05, 2.1):
        p, q = [cells(blur(im, scale) - blur(im, scale * 2.2)) for im in (u, v)]
        scores = corr(p, q)
        p, q = p.flatten(), q.flatten()
        features.extend(
            [
                corr(p, q),
                np.median(scores),
                np.sort(scores)[2],
                np.log((0.01 + p.std()) / (0.01 + q.std())),
            ]
        )
    d = abs(cells(blur(u, 0.9) - blur(v, 0.9))).mean(-1)
    features.extend([np.median(d), np.sort(d)[-3]])
    return np.asarray(features)


def batch(paths, checks):
    from concurrent.futures import ThreadPoolExecutor
    from functools import lru_cache

    @lru_cache(maxsize=32)
    def load(i):
        return evidence.photo(paths[i])

    def one(record):
        r = record[0]
        return measure(load(r["g"]), load(r["q"]), r["quad"])

    with ThreadPoolExecutor(3) as pool:
        return np.array(list(pool.map(one, checks)))


def repetitions(a, b, quad):
    """Competing translations in the source image, excluding extrapolated pixels."""
    import cv2

    sz = 64
    corners = np.float32(quad) * [a.shape[1], a.shape[0]] - 0.5
    dst = np.float32([[0, 0], [64, 0], [64, 64], [0, 64]]) + 63.5
    H = cv2.getPerspectiveTransform(dst, corners.astype(np.float32))
    flag = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    region = cv2.warpPerspective(
        cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), H, (192, 192), flags=flag
    )
    mask = cv2.warpPerspective(
        np.ones(a.shape[:2], np.uint8), H, (192, 192), flags=flag
    )
    region = cv2.GaussianBlur(region, (5, 5), 1.1)
    photo = region[72:120, 72:120]
    query = cv2.resize(
        cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), (sz, sz), interpolation=cv2.INTER_AREA
    )
    query = cv2.GaussianBlur(query, (5, 5), 1.1)[8:-8, 8:-8]
    legal = (
        cv2.boxFilter(mask, cv2.CV_32S, (48, 48), normalize=False)[24:-23, 24:-23]
        >= 48**2
    )
    yy, xx = np.ogrid[-72:73, -72:73]
    legal &= xx * xx + yy * yy >= 22**2

    def peak(target):
        if target.std() < 4 or not legal.any():
            return 0.0
        sim = cv2.matchTemplate(region, target, cv2.TM_CCOEFF_NORMED)
        return float(np.max(sim[legal]))

    return peak(photo), peak(query)


def logits(local, values, checks):
    import json
    from importlib.resources import files

    from . import priority, verifier

    if not checks:
        return np.empty(0)
    p = json.loads(files("dataleak").joinpath("footprint.json").read_text())
    margin = priority.score([s for r, s in checks], priority.model())
    x = np.column_stack([local, values, margin, verifier.logits(checks)])
    return np.clip((x - p["mean"]) / p["scale"], -6, 6) @ p["weight"] + p["bias"]


def decide(paths, pairs, checks, values):
    if not checks:
        return pairs
    local = batch(paths, checks)
    scores = logits(local, values, checks)
    return select(paths, pairs, checks, local, scores)


def select(paths, pairs, checks, local, scores):
    from . import priority

    best = {}
    for i, ((r, s), v) in enumerate(zip(checks, scores, strict=True)):
        if not np.isfinite(v):
            continue
        group = best.setdefault(r["q"], {})
        if r["g"] not in group or v > scores[group[r["g"]]]:
            group[r["g"]] = i

    def valid(i, margin):
        r, _s = checks[i]
        if scores[i] < -1.5 and margin < 0:
            return False
        if margin < -3 and local[i, 5] < 0.72 and local[i, 7] < 0.60:
            return False
        if margin < -2 and scores[i] < 1.5:
            x, y = repetitions(
                evidence.photo(paths[r["g"]]), evidence.photo(paths[r["q"]]), r["quad"]
            )
            if min(x, y) > 0.96:
                return False
        return True

    out = []
    seen = set()
    for p in pairs:
        j = p["b"]
        seen.add(j)
        i = best.get(j, {}).get(p["a"])
        if i is not None and p.get("alignment", {}).get("refined"):
            if not valid(i, p["review"]["margin"]):
                continue
            p = {
                **p,
                "alignment": {
                    **p["alignment"],
                    "footprint_logit": round(float(scores[i]), 5),
                },
            }
        out.append(p)
    for j in sorted(best.keys() - seen):
        ranked = sorted(best[j].values(), key=lambda i: -scores[i])
        i = ranked[0]
        if scores[i] < 0.6 or (len(ranked) > 1 and scores[i] - scores[ranked[1]] < 1.0):
            continue
        r, s = checks[i]
        if local[i, 1] < 0.55 or local[i, 5] < 0.70:
            continue
        key = r["g"], j
        review = priority.assess([(key, "tiny", s)])[key]
        if not valid(i, review["margin"]):
            continue
        review["reason"] = "footprint"
        out.append(
            {
                "a": r["g"],
                "b": j,
                "kind": "tiny",
                "alignment": {
                    **r,
                    "refined": True,
                    "footprint_logit": round(float(scores[i]), 5),
                },
                "review": review,
            }
        )
    return out
