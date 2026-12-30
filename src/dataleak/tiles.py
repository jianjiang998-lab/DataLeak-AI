"""Training-free multiscale RGB retrieval and coarse-to-fine crop verification."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

GRIDS = (32, 24, 19, 15, 12, 9)
SIDE = 192
K = 4


def load_images(paths):
    def one(path):
        with Image.open(path) as im:
            if im.width * im.height > 40000000:
                raise ValueError("Image too large")
            return np.asarray(
                ImageOps.exif_transpose(im)
                .convert("RGB")
                .resize((SIDE, SIDE), Image.Resampling.BILINEAR)
            )

    images = np.empty((len(paths), SIDE, SIDE, 3), np.uint8)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(paths), 128):
            for j, im in enumerate(pool.map(one, paths[i : i + 128])):
                images[i + j] = im
    return images


def describe(x):
    # Retain a fraction of mean colour. Most energy should describe spatial contrast.
    x = x.astype(np.float32)
    avg = x.mean(axis=(-3, -2), keepdims=True)
    x = x - 0.8 * avg - 0.2 * avg.mean(axis=-1, keepdims=True)
    x = x.reshape(*x.shape[:-3], 75)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 40)


def resample(images, w):
    import cv2

    return np.stack(
        [cv2.resize(x, (w, w), interpolation=cv2.INTER_AREA) for x in images]
    )


def tiles(images):
    pieces = []
    for size in GRIDS:
        x = resample(images, size)
        grid = np.lib.stride_tricks.sliding_window_view(x, (5, 5), axis=(1, 2))
        pieces.append(
            describe(grid.transpose(0, 1, 2, 4, 5, 3)).reshape(len(x), -1, 75)
        )
    return np.concatenate(pieces, axis=1)


def retrieve(images, n, device, progress=False):
    import torch

    if not 0 < n < len(images):
        raise ValueError("Need a gallery and queries")
    qs = resample(images[n:], 5)
    queries = describe(np.concatenate([qs, qs[:, :, ::-1]]))
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    m = len(qs)
    scores = np.empty((n, m), np.float32)
    locations = np.empty((n, m), np.int16)
    with torch.inference_mode():
        tgt = torch.from_numpy(queries).to(device=device, dtype=dtype)
        for start in range(0, n, 16):
            size = min(16, n - start)
            desc = torch.from_numpy(tiles(images[start : start + size])).to(
                device=device, dtype=dtype
            )
            length = desc.shape[1]
            vv = []
            ii = []
            for q in tgt.split(512):
                values, inds = (
                    (q @ desc.flatten(0, 1).T).view(len(q), size, length).max(dim=-1)
                )
                vv.append(values)
                ii.append(inds.to(torch.int16))
            v = torch.cat(vv).float().cpu().numpy()
            ids = torch.cat(ii).cpu().numpy()
            scores[start : start + size] = np.maximum(v[:m], v[m:]).T
            locations[start : start + size] = np.where(
                v[m:] > v[:m], -ids[m:] - 1, ids[:m]
            ).T
            if progress and start % 320 == 0:
                print("gallery", start + size, "/", n, flush=True)
    return scores, locations


def position(index):
    index = int(index)
    flip = index < 0
    i = -index - 1 if flip else index
    for w in GRIDS:
        if i < (w - 4) ** 2:
            return w, i % (w - 4), i // (w - 4), flip
        i -= (w - 4) ** 2
    raise ValueError("Unknown tile")


def align(a, b, small, target, index):
    """Verify the coarse scale at 48 px, then align the full 192 px thumbnail."""
    import cv2

    from .local import _corr

    grid, _, _, flip = position(index)
    if flip:
        b = cv2.flip(b, 1)
        target = cv2.flip(target, 1)
    size = round(48 * 5 / grid)
    best = (-1, 0, 0, 0)
    for w in range(max(6, size - 4), min(34, size + 5) + 1):
        template = cv2.resize(target, (w, w), interpolation=cv2.INTER_AREA)
        if template.max() == template.min():
            continue
        _, s, _, (x, y) = cv2.minMaxLoc(
            cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
        )
        if s > best[0]:
            best = s, x, y, w
    coarse, x, y, w = best
    if w == 0 or coarse < 0.50:
        return {
            "coarse": float(coarse),
            "detail": 0.0,
            "aligned": 0.0,
            "box": None,
            "mirror": flip,
        }
    left, top = max(0, 4 * x - 7), max(0, 4 * y - 7)
    roi = a[top : 4 * (y + w) + 7, left : 4 * (x + w) + 7]
    best = (-1, 0, 0, 0)
    for edge in range(4 * w - 5, 4 * w + 6):
        if min(roi.shape) < edge:
            continue
        template = cv2.resize(b, (edge, edge), interpolation=cv2.INTER_AREA)
        if template.max() == template.min():
            continue
        _, s, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        )
        if s > best[0]:
            best = s, dx, dy, edge
    sim, dx, dy, edge = best
    if edge == 0:
        return {
            "coarse": float(coarse),
            "detail": 0.0,
            "aligned": 0.0,
            "box": None,
            "mirror": flip,
        }
    crop = roi[dy : dy + edge, dx : dx + edge]
    template = cv2.resize(b, (edge, edge), interpolation=cv2.INTER_AREA)

    def high(x):
        x = x.astype(np.float32)
        return x - cv2.GaussianBlur(x, (0, 0), 1.4)

    return {
        "coarse": float(coarse),
        "aligned": float(sim),
        "detail": _corr(high(crop), high(template)),
        "box": [int(left + dx), int(top + dy), int(edge), int(edge)],
        "mirror": flip,
    }


def verify(images, scores, loc):
    import cv2

    n, m = scores.shape
    k = min(n, K)
    chosen = np.argpartition(scores, -k, axis=0)[-k:]
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in images])
    small = resample(gray, 48)
    for j in range(m):
        for g in chosen[:, j]:
            yield {
                "g": int(g),
                "q": n + j,
                **align(gray[g], gray[n + j], small[g], small[n + j], loc[g, j]),
            }
