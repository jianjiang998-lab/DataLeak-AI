"""Check for an intact photo embedded inside a larger interface."""

import numpy as np
from PIL import Image, ImageOps


def gray(path):
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise ValueError("Image too large")
        im = ImageOps.exif_transpose(im).convert("L")
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        return np.asarray(im)


def likely_screen(screen):
    # UI backgrounds commonly occupy a large contiguous flat area.
    core = screen[:-1, :-1]
    flat = (core == screen[:-1, 1:]) & (core == screen[1:, :-1])
    return (
        min(screen.shape) >= 64
        and np.bincount(core[flat], minlength=256).max() > 0.07 * screen.size
    )


def locate(photo, screen):
    import cv2

    if min(photo.shape) < 32 or photo.std() < 10 or not likely_screen(screen):
        return None
    h, w = screen.shape
    aspect = photo.shape[0] / photo.shape[1]

    def sweep(target, widths):
        best = (0.0, 0, 0, 0, 0)
        for a in widths:
            b = round(a * aspect)
            if (
                min(a, b) < 12
                or a > target.shape[1]
                or b > target.shape[0]
                or not 0.04 <= a * b / target.size <= 0.85
            ):
                continue
            template = cv2.resize(photo, (a, b), interpolation=cv2.INTER_AREA)
            sim = cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(sim)
            if score > best[0]:
                best = score, x, y, a, b
        return best

    coarse = cv2.resize(screen, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    score, _, _, a, _ = sweep(coarse, range(12, w // 2 + 1, 2))
    if score < 0.72:
        return None
    score, x, y, a, b = sweep(screen, range(2 * a - 5, 2 * a + 6))
    if score < 0.96:
        return None
    template = cv2.resize(photo, (a, b), interpolation=cv2.INTER_AREA)

    def detail(im):
        z = im.astype(np.float32)
        return (z - cv2.GaussianBlur(z, (0, 0), 1.6))[2:-2, 2:-2]

    first, second = detail(template), detail(screen[y : y + b, x : x + a])
    if min(first.std(), second.std()) < (1.5 if score > 0.99 else 2):
        return None
    corr = float(cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED)[0, 0])
    if corr < 0.8:
        return None
    return {
        "side": "right",
        "box": [96 * x / w, 96 * y / h, 96 * a / w, 96 * b / h],
        "mirror": False,
        "intensity": score,
        "detail": corr,
    }


def match(paths, neighbors, n):
    for j, indices in enumerate(neighbors):
        screen = gray(paths[n + j])
        if not likely_screen(screen):
            continue
        for i in indices[:3]:
            local = locate(gray(paths[i]), screen)
            if local:
                yield {"a": int(i), "b": n + j, "kind": "embedded", "local": local}
