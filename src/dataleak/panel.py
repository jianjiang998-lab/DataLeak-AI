"""Find framed photos by the surrounding flat background and check local residuals."""

import numpy as np
from PIL import Image, ImageOps


def load(path):
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise ValueError("Image too large")
        img = ImageOps.exif_transpose(im).convert("L")
        img.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        return np.asarray(img)


def frames(image, threshold=6):
    import cv2

    h, w = image.shape
    if min(h, w) < 96:
        return
    m = image[:-1, :-1]
    flat = (m == image[1:, :-1]) & (m == image[:-1, 1:])
    hist = np.bincount(m[flat], minlength=256)
    for bg in np.argsort(-hist)[:3]:
        if hist[bg] < 0.065 * image.size:
            break
        fg = cv2.absdiff(image, int(bg)) > threshold
        mask = cv2.morphologyEx(
            fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        for x, y, a, b, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if (
                not 0.04 <= a * b / (w * h) <= 0.85
                or area < 0.75 * a * b
                or min(a, b) < 50
            ):
                continue
            if min(x, y, w - x - a, h - y - b) < 6:
                continue
            border = fg[y - 6 : y + b + 6, x - 6 : x + a + 6]
            if (border.sum() - fg[y : y + b, x : x + a].sum()) > 0.22 * (
                border.size - a * b
            ):
                continue
            yield tuple(map(int, (x, y, a, b)))


def quality(photo, target):
    import cv2

    def standard(x):
        return cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )

    a, b = map(standard, (photo, target))
    a = cv2.GaussianBlur(a, (0, 0), 1.05)
    b = cv2.GaussianBlur(b, (0, 0), 1.05)
    p, q = (x[4:-4, 4:-4] for x in (a, b))
    d = cv2.absdiff(p, q)
    local = d.reshape(10, 12, 10, 12).mean((1, 3))

    def detail(x):
        return (x - cv2.GaussianBlur(x, (0, 0), 3.0))[4:-4, 4:-4]

    def corr(x, y):
        return float(cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0])

    return (
        corr(p, q),
        corr(detail(a), detail(b)),
        float(d.mean()),
        float(np.sort(local.ravel())[-3:].mean()),
    )


def signature(x):
    import cv2

    if x.ndim == 3:
        x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    z = (
        cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        .reshape(-1)
    )
    z -= z.mean()
    return z / max(float(np.linalg.norm(z)), 1.0e-6)


def match(paths, rgb, n, pairs):
    from dataleak import embedded

    known = {}
    for p in pairs:
        if p["kind"] == "embedded" or (
            "registration" in p and np.abs(p["registration"]["quad"]).max() > 1.2
        ):
            known.setdefault(p["b"], set()).add(p["a"])
    gallery = None
    candidates = set()
    blocked = set()
    results = {}
    for j in range(n, len(paths)):
        if not embedded.likely_screen(embedded.gray(paths[j])):
            continue
        image = load(paths[j])
        h, w = image.shape
        frameset = sorted(set(frames(image, 9)) | set(frames(image, 6)))
        if not frameset:
            continue
        if gallery is None:
            gallery = np.stack([signature(x) for x in rgb[:n]])
        for x, y, a, b in frameset:
            target = image[y : y + b, x : x + a]
            scores = gallery @ signature(target)
            ids = {
                int(i)
                for i in np.argsort(-scores, kind="stable")[:4]
                if scores[i] > 0.85
            }
            for i in sorted(ids | known.get(j, set())):
                photo = load(paths[i])
                if abs(np.log((photo.shape[1] * b) / (a * photo.shape[0]))) > 0.06:
                    continue
                candidates.add((i, j))
                gray, detail, mean, tail = quality(photo, target)
                if (
                    gray > 0.93
                    and detail > 0.85
                    and (tail > 28 or (mean > 6 and tail > 14 and detail < 0.98))
                ):
                    blocked.add((i, j))
                if (
                    gray < 0.985
                    or detail < 0.955
                    or mean > 5
                    or tail > 13
                    or photo.std() < 10
                ):
                    continue
                box = [96 * x / w, 96 * y / h, 96 * a / w, 96 * b / h]
                evidence = {
                    "side": "right",
                    "box": box,
                    "mirror": False,
                    "intensity": gray,
                    "detail": detail,
                    "residual": mean,
                    "worst_tiles": tail,
                }
                p = {"a": i, "b": j, "kind": "embedded", "local": evidence}
                if (i, j) not in results or results[i, j]["local"]["residual"] > mean:
                    results[i, j] = p
    output = {}
    for p in pairs:
        key = p["a"], p["b"]
        if key not in blocked or key[0] not in known.get(key[1], set()):
            output[key] = p
    for key, p in results.items():
        output.setdefault(key, p)
    return list(output.values()), candidates
