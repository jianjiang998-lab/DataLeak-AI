"""Measure local agreement after fitting an independent gain per colour channel."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps


def photo(path):
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise ValueError("Image too large")
        x = ImageOps.exif_transpose(im).convert("RGB")
        x.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return np.asarray(x)


def evidence(photo, query, quad):
    import cv2

    a = photo
    size = np.float32([a.shape[1], a.shape[0]])
    dst = np.float32([[0, 0], [96, 0], [96, 96], [0, 96]]) - 0.5
    H = cv2.getPerspectiveTransform(dst, np.float32(quad) * size - 0.5)
    x = cv2.warpPerspective(
        a,
        H,
        (96, 96),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    ).astype(np.float32)
    y = cv2.resize(query, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)

    def smooth(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    def crop(x):
        return x[12:-12, 12:-12]

    def corr(x, y):
        return (x * y).mean(1) / np.sqrt((1 + (x * x).mean(1)) * (1 + (y * y).mean(1)))

    def cells(x):
        return (
            crop(x).reshape(4, 18, 4, 18, -1).transpose(0, 2, 1, 3, 4).reshape(16, -1)
        )

    def center(x):
        return x - crop(x).mean((0, 1))

    a, b = (center(smooth(t, 1.3)) for t in (x, y))
    gain = np.clip(
        (crop(a) * crop(b)).mean((0, 1)) / (1 + (crop(a) ** 2).mean((0, 1))), 0.35, 2.2
    )
    a *= gain
    f = []
    for scale in [1.0, 2.5]:

        def grad(im, scale=scale):
            z = smooth(im, scale)
            return cells(
                np.concatenate(
                    [cv2.Sobel(z, -1, dx, 1 - dx, ksize=3) for dx in [0, 1]], axis=2
                )
            )

        u, v = grad(a), grad(b)
        c = corr(u, v)
        f.extend(np.quantile(c, [0.1, 0.5, 0.9]))
        f.append((u * v).mean() / np.sqrt((1 + (u * u).mean()) * (1 + (v * v).mean())))
    for u, v in [(a, b), (a - smooth(a, 3), b - smooth(b, 3))]:
        d = cells(abs(u - v)).mean(1) / (2 + cells(v).std(1))
        f.extend(np.quantile(d, [0.1, 0.5, 0.9]))
    return np.asarray(f)


def batch(paths, records):
    @lru_cache(maxsize=32)
    def load(i):
        return photo(paths[i])

    def one(r):
        return evidence(load(r["g"]), load(r["q"]), r["quad"])

    with ThreadPoolExecutor(3) as pool:
        return np.array(list(pool.map(one, records)))
