"""Bidirectional crop verification for pairs that v0.3 did not accept."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps

SIZES = [(w, w) for w in range(6, 16)] + [
    (a, b) for w in (7, 9, 11) for h in (11, 13) if w < h for a, b in ((w, h), (h, w))
]
COARSE_MIN = 0.80


def _norm(v):
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def _area(n):
    # Separable area averaging from sixteen pixels down to n.
    a = np.arange(16)[None, :]
    lo = (np.arange(n) * 16 / n)[:, None]
    return (
        np.maximum(0, np.minimum(a + 1, lo + 16 / n) - np.maximum(a, lo)) * n / 16
    ).astype(np.float32)


def propose(tiles, first, second):
    """Return best normalized coarse subwindow across both images and reflections."""
    n = len(first)
    best = np.zeros(n, np.float32)
    boxes = np.zeros((n, 6), np.int16)
    if not n:
        return best, boxes
    ids = np.r_[first, second]
    order = np.argsort(ids)
    src = ids[order]
    tgt = np.r_[second, first][order]
    starts = np.r_[0, np.flatnonzero(np.diff(src)) + 1, len(src)]
    # Compare all the candidates for each source with one bank of source windows.
    for w, h in SIZES:
        tmp = _area(h) @ tiles @ _area(w).T
        templates = _norm(
            np.stack([tmp, tmp[:, :, ::-1]], axis=1).reshape(len(tiles), 2, w * h)
        )
        all_windows = sliding_window_view(tiles, (h, w), axis=(1, 2))
        for low in range(0, len(starts) - 1, 64):
            ends = starts[low : low + 65]
            source = src[ends[:-1]]
            windows = _norm(all_windows[source].reshape(len(source), -1, w * h))
            for bank, s, e in zip(windows, ends[:-1], ends[1:], strict=True):
                resp = templates[tgt[s:e]].reshape(-1, w * h) @ bank.T
                resp = resp.reshape(e - s, -1)
                loc = resp.argmax(axis=1)
                val = resp[np.arange(e - s), loc]
                ix = order[s:e] % n
                mask = val > best[ix]
                if not mask.any():
                    continue
                ix = ix[mask]
                best[ix] = val[mask]
                win = loc[mask]
                boxes[ix, 0] = win % (17 - w)
                boxes[ix, 1] = win // (17 - w) % (17 - h)
                boxes[ix, 2] = w
                boxes[ix, 3] = h
                boxes[ix, 4] = win // ((17 - w) * (17 - h))
                boxes[ix, 5] = order[s:e][mask] >= n
    return best, boxes


def thumbnails(paths):
    images = np.empty((len(paths), 96, 96), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            if src.width * src.height > 40_000_000:
                raise ValueError("Image too large")
            images[i] = np.asarray(
                ImageOps.exif_transpose(src)
                .convert("L")
                .resize((96, 96), Image.Resampling.LANCZOS)
            )
    return images


def _corr(a, b):
    u = a.astype(np.float32).ravel()
    v = b.astype(np.float32).ravel()
    u -= u.mean()
    v -= v.mean()
    return float(
        np.clip((u @ v) / max(1e-7, np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)
    )


def refine(src, tgt, box):
    """Refine a crop's shape and location, then compare high-frequency detail."""
    import cv2

    x, y, w, h, mirror, _ = map(int, box)
    if mirror:
        tgt = np.ascontiguousarray(tgt[:, ::-1])
    if tgt.std() < 4:
        return None
    x, y, w, h = x * 6, y * 6, w * 6, h * 6
    # Use a 48-pixel pyramid level for a fast shape search.
    a = cv2.resize(src, (48, 48), interpolation=cv2.INTER_AREA)
    b = cv2.resize(tgt, (48, 48), interpolation=cv2.INTER_AREA)

    def search(orig, template, widths, px, py, radius):
        opt = (-1.0, 0, 0, 0, 0)
        L = len(orig)
        for width, height in widths:
            if not (14 <= width <= L and 14 <= height <= L):
                continue
            left, top = (
                max(0, min(px - radius, L - width)),
                max(0, min(py - radius, L - height)),
            )
            region = orig[top : py + radius + height, left : px + radius + width]
            thumb = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
            response = cv2.matchTemplate(region, thumb, cv2.TM_CCOEFF_NORMED)
            _, val, _, (dx, dy) = cv2.minMaxLoc(response)
            if val > opt[0]:
                opt = (val, left + dx, top + dy, width, height)
        return opt

    widths = [(w // 2 + j, h // 2 + j) for j in (-3, -2, -1, 0, 1, 2, 3)]
    if w != h:
        widths.extend(
            (w // 2 + j, h // 2 + k)
            for j in (-4, -2, 0, 2, 4)
            for k in (-4, -2, 0, 2, 4)
            if k != j
        )
    sim, X, Y, W, H = search(a, b, widths, x // 2, y // 2, 5)
    if sim < 0.72:
        return None
    refine_sizes = [
        (2 * W + j, 2 * H + k)
        for j in range(-2, 3)
        for k in range(-2, 3)
        if w != h or j == k
    ]
    _, x, y, w, h = search(src, tgt, refine_sizes, 2 * X, 2 * Y, 4)
    if w == 0:
        return None
    crop = src[y : y + h, x : x + w]
    if crop.std() < 4:
        return None
    resized = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC)

    def highpass(m):
        m = m.astype(np.float32)
        return m - cv2.GaussianBlur(m, (0, 0), 1.6)

    return (x, y, w, h), _corr(resized, tgt), _corr(highpass(resized), highpass(tgt))


def aligned_tokens(a, b, box, mirror):
    """Bilinear correspondence of the inner six-by-six descriptor grid."""
    x, y, w, h = box
    t = (np.arange(1, 7) + 0.5) / 8
    px = np.clip((x + w * t) / 12 - 0.5, 0, 6.99999)
    py = np.clip((y + h * t) / 12 - 0.5, 0, 6.99999)
    u, v = px.astype(int), py.astype(int)
    dx, dy = (px - u)[None, :, None], (py - v)[:, None, None]
    a = a.astype(np.float32)
    top = a[v[:, None], u] * (1 - dx) + a[v[:, None], u + 1] * dx
    bottom = a[v[:, None] + 1, u] * (1 - dx) + a[v[:, None] + 1, u + 1] * dx
    z = top * (1 - dy) + bottom * dy
    z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    ref = b[1:7, 1:7].astype(np.float32)
    if mirror:
        ref = ref[:, ::-1]
    return float(np.clip((z * ref).sum(axis=-1).mean(), -1, 1))


def evidence(tiles, images, tokens, i, j):
    coarse, boxes = propose(tiles, i, j)
    for pos in np.flatnonzero(coarse >= COARSE_MIN):
        box = boxes[pos]
        a, b = (j[pos], i[pos]) if box[5] else (i[pos], j[pos])
        res = refine(images[a], images[b], box)
        if res is None:
            continue
        xywh, intensity, detail = res
        token = aligned_tokens(tokens[a], tokens[b], xywh, box[4])
        yield (
            int(pos),
            {
                "side": "right" if box[5] else "left",
                "box": list(xywh),
                "mirror": bool(box[4]),
                "coarse": float(coarse[pos]),
                "intensity": intensity,
                "detail": detail,
                "token": token,
            },
        )


def accepts(row, mode="local"):
    """Thresholds selected on dev and pilot only, shared by every test set."""
    pixel = row["intensity"] >= 0.97 and row["detail"] >= 0.80
    if mode == "pixel":
        return pixel
    if mode == "relaxed":
        return row["intensity"] >= 0.97 and row["detail"] >= 0.55
    if mode != "local":
        raise ValueError("Unknown comparison")
    return pixel or (
        row["intensity"] >= 0.97 and row["detail"] >= 0.55 and row["token"] >= 0.35
    )


def scan_local(items, base, vectors, paths, tokens):
    from itertools import combinations
    from time import perf_counter

    from .audit import MAX_PAIRS, SPLITS
    from .fusion import candidates, scan, similarities

    previous, meta = scan(items, base, vectors)
    accepted = {(p["a"], p["b"]) for p in previous}
    t = perf_counter()
    # Recompute the v0.3 retrieval pool without changing its acceptance logic.
    groups = [
        np.array([i for i, x in enumerate(items) if x.split == s], dtype=int)
        for s in SPLITS
    ]
    pixels = np.stack([x.pixels for x in items]).astype(np.float32)
    images = thumbnails(paths)
    d, c = vectors["dinov2"], vectors["clip"]
    added = []
    count = 0
    for left, right in combinations([g for g in groups if g.size], 2):
        mats = similarities(
            d[left], d[right], c[left], c[right], (pixels[left], pixels[right])
        )
        rows, cols, _ = candidates(mats, meta["k"])
        del mats
        ii, jj = left[rows], right[cols]
        keep = np.array([(i, j) not in accepted for i, j in zip(ii, jj, strict=True)])
        ii, jj = ii[keep], jj[keep]
        count += len(ii)
        for pos, row in evidence(
            pixels[:, 0].reshape(-1, 16, 16), images, tokens, ii, jj
        ):
            if accepts(row):
                i, j = int(ii[pos]), int(jj[pos])
                added.append(
                    {
                        "a": i,
                        "b": j,
                        "kind": "local",
                        "local": row,
                        "scores": {
                            k: float(np.clip(x[i] @ x[j], -1, 1))
                            for k, x in vectors.items()
                        },
                    }
                )
                if len(added) + len(previous) > MAX_PAIRS:
                    raise ValueError("Over 5,000 pairs. Use a smaller subset.")
    added.sort(key=lambda p: -p["local"]["detail"])
    return (
        previous + added,
        meta,
        {
            "tested": count,
            "added": len(added),
            "seconds": round(perf_counter() - t, 3),
            "side_px": 96,
        },
    )
