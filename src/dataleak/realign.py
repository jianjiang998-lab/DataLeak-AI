"""Subpixel refinement from independent rotation and scale starts."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from dataleak import chroma, evidence, joint, micro, tiny


def improve(a, b, aspect, loc, angle, grids, zoom):
    import cv2

    size, x, y = tiny.position(loc, grids)
    scale = np.array([a.shape[1], a.shape[0]]) / size
    origin = scale * [x + 2, y + 2] - 0.5
    template = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
    if template[12:-12, 12:-12].std() < 5:
        return
    small = cv2.resize(template, (32, 32), interpolation=cv2.INTER_AREA)
    patch = small[6:-6, 6:-6].copy()

    def band(z):
        a = z.astype(np.float32)
        return a - cv2.GaussianBlur(a, (0, 0), 2.7)

    high = band(small)[6:-6, 6:-6].copy()
    best = None
    for delta in (0, -12, 12):
        for ratio in (0.81, 1.0, 1.22):
            R = cv2.getRotationMatrix2D((0, 0), angle + delta, zoom * ratio)[:, :2]
            R[0, 1] /= aspect
            R[1, 0] *= aspect
            basis = scale[:, None] * R * (4 / 32)
            shift = origin - basis @ np.full(2, 21.5)
            mat = np.column_stack([basis, shift])
            view = cv2.warpAffine(
                a,
                mat,
                (44, 44),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            sim = cv2.matchTemplate(view, patch, cv2.TM_CCOEFF_NORMED)
            sim += cv2.matchTemplate(band(view), high, cv2.TM_CCOEFF_NORMED)
            _, score, _, xy = cv2.minMaxLoc(sim)
            if best is None or score > best[0]:
                best = score, basis, shift, xy, delta
    if best[0] < 1.32:
        return
    score, basis, shift, xy, delta = best
    # 96-pixel view with the best 64-pixel query centred at 47.5
    m = np.column_stack(
        [basis * 0.5, shift + basis @ (np.array(xy) + 9.5 - 47.5 * 0.5)]
    )
    v = cv2.warpAffine(
        a,
        m,
        (96, 96),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warp = np.float32([[1, 0, 28], [0, 1, 28]])
    try:
        _, warp = cv2.findTransformECC(
            template[12:-12, 12:-12].copy(),
            v,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, 1e-5),
            None,
            5,
        )
    except cv2.error:
        return
    if not np.isfinite(warp).all() or np.linalg.det(warp[:, :2]) <= 0:
        return
    s = np.linalg.svd(warp[:, :2], compute_uv=False)
    if s.min() < 0.62 or s.max() > 1.5:
        return
    H = (
        m
        @ np.vstack([warp, [0, 0, 1]])
        @ np.float64([[1, 0, -12], [0, 1, -12], [0, 0, 1]])
    )
    corners = np.float32([[0, 0], [64, 0], [64, 64], [0, 64]]) - 0.5
    quad = (corners @ H[:, :2].T + H[:, 2] + 0.5) / [a.shape[1], a.shape[0]]
    if quad.min() < -0.06 or quad.max() > 1.06:
        return
    aligned = cv2.warpAffine(
        a,
        H,
        (64, 64),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    def corr(x, y):
        return float(cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0])

    def core(x):
        return x[10:-10, 10:-10]

    def detail(im):
        z = im.astype(np.float32)
        return core(
            cv2.GaussianBlur(z, (0, 0), 0.85) - cv2.GaussianBlur(z, (0, 0), 2.4)
        )

    gray = corr(core(aligned), core(template))
    if gray < 0.85:
        return
    u, w = detail(aligned), detail(template)
    return {
        "angle": int(angle + delta),
        "quad": quad.tolist(),
        "gray": gray,
        "outer": corr(aligned, template),
        "contrast": float(min(u.std(), w.std())),
        "detail": corr(u, w),
    }


def retry(files, groups, covered, budget=4, *, extra_grids=None):
    import cv2

    pool = {}
    for channel, hypotheses in groups.items():
        for (i, j), args in hypotheses.items():
            if j in covered:
                continue
            pool.setdefault(j, {}).setdefault(channel, []).append((i, args))
    tasks = []
    for j, lists in pool.items():
        # Round robin preserves a quota for each window bank.
        options = []
        for key, rows in lists.items():
            for rank, (i, (loc, theta, score)) in enumerate(
                sorted(rows, key=lambda p: -p[1][2])[:budget]
            ):
                options.append((rank, key, i, loc, theta, score))
        for rank, key, i, loc, theta, score in sorted(options)[:budget]:
            tasks.append((i, j, key, loc, theta, score, rank))

    @lru_cache(maxsize=32)
    def load(i):
        return cv2.cvtColor(evidence.photo(files[i]), cv2.COLOR_RGB2GRAY)

    def one(task):
        i, j, key, loc, theta, score, rank = task
        a, b = load(i), load(j)
        config = {
            "micro": (micro.GRIDS, 1.06),
            "chroma": (chroma.GRIDS, chroma.ZOOM),
            "fine": (joint.FINE, joint.ZOOM),
        }
        if extra_grids:
            config.update(extra_grids)
        row = improve(
            a,
            b,
            b.shape[1] / b.shape[0] if key == "micro" else 1,
            loc,
            theta,
            *config[key],
        )
        if row and row["detail"] > 0.35 and row["outer"] > 0.5:
            return dict(g=i, q=j, descriptor=key, tile=score, bank_rank=rank + 1, **row)

    with ThreadPoolExecutor(3) as executor:
        return [r for r in executor.map(one, tasks) if r]


def decide(checked):
    """Compare distinct gallery sources, including runners-up below the decision threshold."""
    from . import priority, verifier

    groups = {}
    for (r, s), logit in zip(checked, verifier.logits(checked), strict=True):
        if not np.isfinite(logit):
            continue
        g = r["g"]
        choices = groups.setdefault(r["q"], {})
        if g not in choices or logit > choices[g][0]:
            choices[g] = (float(logit), r, s)
    for j, choices in sorted(groups.items()):
        order = sorted(choices.values(), key=lambda p: -p[0])
        score, r, s = order[0]
        if score < -0.5 or (len(order) > 1 and score - order[1][0] < 0.85):
            continue
        key = r["g"], j
        review = priority.assess([(key, "tiny", s)])[key]
        if not (review["margin"] >= 0 and (score >= 0.5 or review["margin"] >= 4)):
            continue
        if not (r["outer"] >= 0.60 and s[28] >= 0.60 and r["detail"] >= 0.50):
            continue
        review["reason"] = "realign"
        yield {
            "a": key[0],
            "b": j,
            "kind": "tiny",
            "alignment": {**r, "refined": True, "verifier_logit": round(score, 5)},
            "review": review,
        }


def recover(files, groups, covered):
    rows = retry(files, groups, covered, budget=12)
    return decide(micro.check(files, rows, covered))
