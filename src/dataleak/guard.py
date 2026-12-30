"""Check local evidence before reporting a weak or repetitive region."""

import numpy as np

from . import evidence, footprint, priority


def reject(reason, detail, local, residual, repeat):
    """Suppress ambiguous smooth or spatially concentrated evidence."""
    if reason == "soft" and detail < 0.16:
        return residual > 2.0 or repeat > 0.98
    if local[3] >= 0.30:
        return False
    return (residual > 4.0 and repeat > 0.97) or (local[1] > 0.70 and local[13] > 0.15)


def concentrated(local, repeat, residual):
    """A strong correlation on a very small region may come from one edge."""
    if np.expm1(local[0]) > 48:
        return False
    return (
        local[1] - local[2] > 0.50
        or (repeat > 0.99 and local[3] < 0.50)
        or (repeat > 0.93 and residual > 5.0 and local[13] > 0.15)
    )


def ambiguous(files, pair):
    if pair["kind"] != "tiny":
        return False
    r = pair["alignment"]
    review = pair.get("review", {})
    reason = review.get("reason")
    if reason == "soft" and review.get("detail", 1) >= 0.16:
        return False

    i, j = pair["a"], pair["b"]
    x, y = evidence.photo(files[i]), evidence.photo(files[j])
    f = footprint.measure(x, y, r["quad"])
    if reason != "soft" and r["detail"] >= 0.90:
        if np.expm1(f[0]) > 48:
            return False
        repeat = min(footprint.repetitions(x, y, r["quad"]))
        if repeat <= 0.93 or f[13] <= 0.15:
            return concentrated(f, repeat, 0)
        s = priority.evidence(files[i], files[j], r)
        return s is None or not np.isfinite(s[30]) or concentrated(f, repeat, s[30])
    if reason != "soft" and f[3] >= 0.30:
        return False
    s = priority.evidence(files[i], files[j], r)
    if s is None or not np.isfinite([s[8], s[30]]).all():
        return True
    repeat = min(footprint.repetitions(x, y, r["quad"]))
    return reject(reason, review.get("detail", s[8]), f, s[30], repeat)


def filter_pairs(files, pairs):
    return [p for p in pairs if not ambiguous(files, p)]
