"""Search tiny image patches and refine their locations using photometric alignment."""

import numpy as np

from . import tiles

GRIDS = (46, 35, 26, 19, 14)
ANGLES = (0, -21, 21)


def desc(x):
    import torch

    avg = x.mean(-2, keepdim=True)
    x = x - avg * 0.83 - 0.17 * avg.mean(-1, keepdim=True)
    return torch.nn.functional.normalize(x.flatten(-2), dim=-1, eps=30.0)


def bank(images, query, ratios, device, grids=GRIDS, angles=ANGLES):
    import cv2
    import torch

    views = []
    for angle in angles:
        for q, r in zip(query, ratios, strict=True):
            mat = cv2.getRotationMatrix2D((95.5, 95.5), angle, 1.06)
            mat[0, 1] /= r
            mat[1, 0] *= r
            mat[:, 2] = 95.5 * (1 - mat[:, :2].sum(axis=1))
            views.append(
                cv2.warpAffine(q, mat, (192, 192), borderMode=cv2.BORDER_REFLECT_101)
            )
    t = torch.as_tensor(tiles.resample(views, 4), device=device, dtype=torch.float32)
    dtype = torch.float16 if device == "mps" else torch.float32
    target = desc(t.reshape(len(views), 16, 3)).to(dtype)
    scores = np.empty((len(images), len(views)), np.float32)
    loc = np.empty(scores.shape, np.int16)
    for j in range(0, len(images), 16):
        block = images[j : j + 16]
        pieces = []
        for w in grids:
            x = torch.as_tensor(
                tiles.resample(block, w), device=device, dtype=torch.float32
            )
            patches = (
                x.unfold(1, 4, 1)
                .unfold(2, 4, 1)
                .permute(0, 1, 2, 4, 5, 3)
                .reshape(len(x), -1, 16, 3)
            )
            pieces.append(desc(patches).to(dtype))
        keys = torch.cat(pieces, dim=1).flatten(0, 1)
        for start in range(0, len(target), 256):
            q = target[start : start + 256]
            v, i = (q @ keys.T).reshape(len(q), len(block), -1).max(-1)
            scores[j : j + len(block), start : start + len(q)] = (
                v.T.float().cpu().numpy()
            )
            loc[j : j + len(block), start : start + len(q)] = i.T.short().cpu().numpy()

    return scores.reshape(len(images), len(angles), len(query)), loc.reshape(
        len(images), len(angles), len(query)
    )


def position(index, grids=GRIDS):
    index = int(index)
    for size in grids:
        if 0 <= index < (size - 3) ** 2:
            return size, index % (size - 3), index // (size - 3)
        index -= (size - 3) ** 2
    raise ValueError("Unknown mini tile")


def hypotheses(scores, loc, n, k=4):
    from .retrieval import top

    ranks = top(scores.max(1), k)
    result = {}
    for j, row in enumerate(ranks):
        for i in row:
            turn = int(scores[i, :, j].argmax())
            result[(int(i), n + j)] = (
                int(loc[i, turn, j]),
                ANGLES[turn],
                float(scores[i, turn, j]),
            )
    return result


def refine(a, b, aspect, index, angle, grids=GRIDS, zoom=1.06):
    """Solve a small affine correction from the retrieved window. Work in pixel centres."""
    import cv2

    size, x, y = position(index, grids)
    transform = cv2.getRotationMatrix2D((0.0, 0.0), angle, zoom)[:, :2]
    transform[0, 1] /= aspect
    transform[1, 0] *= aspect
    span = 64
    centre = 47.5
    scale = np.array([a.shape[1], a.shape[0]]) / size
    basis = scale[:, None] * transform * (4 / span)
    origin = scale * [x + 2, y + 2] - 0.5 - basis @ np.full(2, centre)
    coarse = np.column_stack([basis, origin])
    roi = cv2.warpAffine(
        a,
        coarse,
        (96, 96),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    query = cv2.resize(b, (span, span), interpolation=cv2.INTER_AREA)
    template = query[8:-8, 8:-8].copy()
    if template.std() < 6:
        return None
    warp = np.float32([[1, 0, 24], [0, 1, 24]])
    try:
        _, warp = cv2.findTransformECC(
            template,
            roi,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-4),
            None,
            5,
        )
    except cv2.error:
        return None
    if not np.isfinite(warp).all() or np.linalg.det(warp[:, :2]) <= 0:
        return None
    s = np.linalg.svd(warp[:, :2], compute_uv=False)
    if s.min() < 0.58 or s.max() > 1.62:
        return None
    H = (
        np.vstack([coarse, [0, 0, 1]])
        @ np.vstack([warp, [0, 0, 1]])
        @ np.array([[1, 0, -8], [0, 1, -8], [0, 0, 1]])
    )
    matched = cv2.warpAffine(
        a,
        H[:2],
        (span, span),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    corners = np.array([[-0.5, -0.5], [63.5, -0.5], [63.5, 63.5], [-0.5, 63.5]])
    quad = (corners @ H[:2, :2].T + H[:2, 2] + 0.5) / [a.shape[1], a.shape[0]]
    if quad.min() < -0.06 or quad.max() > 1.06:
        return None

    def corr(u, v):
        return float(cv2.matchTemplate(u, v, cv2.TM_CCOEFF_NORMED)[0, 0])

    def detail(z):
        z = z.astype(np.float32)
        return cv2.GaussianBlur(z, (0, 0), 0.85) - cv2.GaussianBlur(z, (0, 0), 2.4)

    fine, target = detail(matched)[8:-8, 8:-8], detail(query)[8:-8, 8:-8]
    return {
        "angle": int(angle),
        "quad": quad.tolist(),
        "gray": corr(matched[8:-8, 8:-8], template),
        "detail": corr(fine, target),
        "contrast": float(min(fine.std(), target.std())),
        "outer": corr(matched, query),
    }


def align(paths, hypotheses, n, grids=GRIDS, *, zoom=1.06, square=False):
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    from PIL import Image, ImageOps

    def image(i):
        with Image.open(paths[i]) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("Image too large")
            im = ImageOps.exif_transpose(im).convert("L")
            aspect = im.width / im.height
            im.thumbnail((768, 768) if i < n else (192, 192), Image.Resampling.LANCZOS)
            return np.asarray(im), aspect

    # The same gallery image can be proposed for many queries. Keep its
    # grayscale thumbnail only for the lifetime of a single worker task.
    grouped = {}
    for i, j in sorted(hypotheses):
        grouped.setdefault(i, []).append(j)

    def solve(i):
        a, _ = image(i)
        found = []
        for j in grouped[i]:
            index, angle, score = hypotheses[i, j]
            b, aspect = queries[j]
            row = refine(a, b, 1.0 if square else aspect, index, angle, grids, zoom)
            if row:
                found.append({"g": i, "q": j, "tile": score, **row})
        return found

    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(3) as pool:
            ids = sorted({j for _, j in hypotheses})
            queries = dict(zip(ids, pool.map(image, ids), strict=True))
            return [r for result in pool.map(solve, grouped) for r in result]
    finally:
        cv2.setNumThreads(prev)


def choose(rows, covered):
    """Add at most one high-confidence photometric rescue per unmatched query."""
    from collections import defaultdict

    by_query = defaultdict(list)
    for r in rows:
        if r["q"] in covered or r["contrast"] < 2:
            continue
        score = 0.35 * r["gray"] + 0.45 * r["detail"] + 0.2 * r["outer"]
        by_query[r["q"]].append((score, r))
    for j, group in sorted(by_query.items()):
        group.sort(key=lambda x: -x[0])
        score, r = group[0]
        if len(group) > 1 and score - group[1][0] < 0.06:
            continue
        if r["gray"] >= 0.95 and r["detail"] >= 0.80 and r["outer"] >= 0.75:
            yield {"a": r["g"], "b": j, "kind": "tiny", "alignment": r}


def search(rgb, n, ratios, device):
    """Limit memory by retaining only the four winning windows per query."""
    import torch

    found = {}
    with torch.inference_mode():
        for start in range(n, len(rgb), 1024):
            end = min(start + 1024, len(rgb))
            scores, loc = bank(
                rgb[:n], rgb[start:end], ratios[start - n : end - n], device
            )
            found.update(hypotheses(scores, loc, start))
            del scores, loc
    return found


def previews(root, images, pairs):
    """Resample small projected footprints directly from the source for local review."""
    import base64
    from pathlib import Path

    import cv2
    from PIL import Image, ImageOps

    result = {}
    for k, p in enumerate(pairs):
        row = p.get("alignment") or p.get("registration")
        if not row:
            continue
        quad = np.array(row["quad"], np.float32)
        if not np.isfinite(quad).all() or abs(cv2.contourArea(quad)) > 0.30:
            continue
        ref = images[p["a"]]
        with Image.open(Path(root) / ref["path"]) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("Image too large")
            image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        w, h = images[p["b"]]["size"]
        x, y = (max(1, round(side * 240 / max(w, h))) for side in (w, h))
        target = np.float32([[0, 0], [x, 0], [x, y], [0, y]]) - 0.5
        H = cv2.getPerspectiveTransform(quad * np.float32(ref["size"]) - 0.5, target)
        patch = cv2.warpPerspective(
            image, H, (x, y), flags=cv2.INTER_CUBIC, borderValue=(49, 56, 64)
        )
        ok, enc = cv2.imencode(
            ".jpg",
            cv2.cvtColor(patch, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if ok:
            result[str(k)] = base64.b64encode(enc).decode("ascii")
    return result
