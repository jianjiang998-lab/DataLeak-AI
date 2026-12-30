"""Small-window descriptors and affine alignment for severe crops."""

import numpy as np

GRIDS = (72, 56, 44, 34, 26, 20)
ANGLES = (0, -22, 22)


def normalize_rgb(x):
    """Retain weak colour context while standardizing local contrast."""
    from torch.nn import functional as F

    mean = x.mean(-2, keepdim=True)
    z = x - 0.86 * mean - 0.14 * mean.mean(-1, keepdim=True)
    return F.normalize(z.flatten(-2), dim=-1, eps=18.0)


def network():
    from torch import nn

    return nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 48))


def load_model(device, model_factory=network, weights="micro.npz"):
    from importlib.resources import files

    import torch

    model = model_factory()
    with (
        files("dataleak").joinpath(weights).open("rb") as f,
        np.load(f, allow_pickle=False) as z,
    ):
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()})
    return model.eval().to(device)


def bank(
    images,
    query,
    ratios,
    device,
    learned=True,
    progress=None,
    *,
    grids=GRIDS,
    angles=ANGLES,
    zoom=1.06,
    normalizer=normalize_rgb,
    model_factory=network,
    weights="micro.npz",
    winners=None,
):
    """Compare all gallery windows with all requested views, retaining one location per image."""
    import cv2
    import torch
    from torch.nn.functional import normalize

    from . import tiles

    if not len(images) or not len(query) or len(query) != len(ratios):
        raise ValueError("Expected gallery, queries and one aspect ratio per query")
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    views = []
    for angle in angles:
        for q, ratio in zip(query, ratios, strict=True):
            mat = cv2.getRotationMatrix2D((95.5, 95.5), angle, zoom)
            mat[0, 1] /= ratio
            mat[1, 0] *= ratio
            mat[:, 2] = 95.5 * (1 - mat[:, :2].sum(axis=1))
            rotated = cv2.warpAffine(
                q, mat, (192, 192), borderMode=cv2.BORDER_REFLECT_101
            )
            views.append(cv2.resize(rotated, (4, 4), interpolation=cv2.INTER_AREA))
    model = load_model(device, model_factory, weights) if learned else None

    def project(x):
        z = normalizer(x)
        if model is not None:
            z = normalize(model(z), dim=-1)
        return z.to(dtype)

    if winners is None:
        scores = np.empty((len(images), len(views)), np.float32)
        loc = np.empty(scores.shape, np.int16)
    with torch.inference_mode():
        targets = project(
            torch.as_tensor(
                np.stack(views), device=device, dtype=torch.float32
            ).reshape(-1, 16, 3)
        )
        for i in range(0, len(images), 8):
            block = images[i : i + 8]
            windows = []
            for w in grids:
                a = torch.as_tensor(
                    tiles.resample(block, w), device=device, dtype=torch.float32
                )
                grid = a.unfold(1, 4, 1).unfold(2, 4, 1).permute(0, 1, 2, 4, 5, 3)
                windows.append(grid.reshape(len(a), -1, 16, 3))
            codes = project(torch.cat(windows, dim=1)).flatten(0, 1)
            values = []
            locations = []
            for start in range(0, len(targets), 256):
                q = targets[start : start + 256]
                v, k = (q @ codes.T).reshape(len(q), len(block), -1).max(-1)
                values.append(v)
                locations.append(k)
            # One transfer per tensor for each gallery block, even with many query views.
            v = torch.cat(values).T.float().cpu().numpy()
            k = torch.cat(locations).T.short().cpu().numpy()
            if winners is None:
                scores[i : i + len(block)] = v
                loc[i : i + len(block)] = k
            else:
                dims = (len(block), len(angles), len(query))
                winners.update(i, v.reshape(dims), k.reshape(dims))
            if progress and i % 1000 == 0:
                progress(i)
    if winners is not None:
        return winners
    return scores.reshape(len(images), len(angles), len(query)), loc.reshape(
        len(images), len(angles), len(query)
    )


def windows(scores, loc, n, k=8, angles=ANGLES):
    from .retrieval import top

    ranks = top(scores.max(1), k)
    out = {}
    for j, ids in enumerate(ranks):
        for i in ids:
            v = int(scores[i, :, j].argmax())
            out[int(i), n + j] = (int(loc[i, v, j]), angles[v], float(scores[i, v, j]))
    return out


def adjust(paths, r):
    """Refine a coarse alignment using only the centre, reserving the edges for verification."""
    import cv2
    from PIL import Image, ImageOps

    from . import priority

    def load(i):
        with Image.open(paths[i]) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("Image too large")
            im = ImageOps.exif_transpose(im).convert("L")
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            return np.asarray(im)

    a = load(r["g"])
    b = load(r["q"])
    rect = np.float32([[0, 0], [96, 0], [96, 96], [0, 96]]) - 0.5
    size = np.float32([a.shape[1], a.shape[0]])
    H = cv2.getPerspectiveTransform(rect, np.float32(r["quad"]) * size - 0.5)

    def warp(M):
        return cv2.warpPerspective(
            a,
            M,
            (96, 96),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    roi = warp(H)
    target = cv2.resize(b, (96, 96), interpolation=cv2.INTER_AREA)

    def corr(u):
        return cv2.matchTemplate(
            u[12:-12, 12:-12], target[12:-12, 12:-12], cv2.TM_CCOEFF_NORMED
        )[0, 0]

    try:
        _, delta = cv2.findTransformECC(
            target[12:-12, 12:-12].copy(),
            roi,
            np.float32([[1, 0, 12], [0, 1, 12], [0, 0, 1]]),
            cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-5),
            None,
            5,
        )
        delta = delta @ np.array([[1, 0, -12], [0, 1, -12], [0, 0, 1]])
        edges = cv2.perspectiveTransform(rect[None], delta)[0]
        if np.isfinite(delta).all() and np.max(abs(edges - rect)) < 18:
            alt = warp(H @ delta)
            if corr(alt) > corr(roi):
                quad = (cv2.perspectiveTransform(edges[None], H)[0] + 0.5) / size
                if quad.min() > -0.08 and quad.max() < 1.08:
                    r = {**r, "quad": quad.tolist()}
    except cv2.error:
        pass
    stats = priority.evidence(paths[r["g"]], paths[r["q"]], r)
    return r, stats


def check(paths, rows, covered):
    from concurrent.futures import ThreadPoolExecutor

    eligible = [
        r
        for r in rows
        if r["q"] not in covered
        and r["gray"] > 0.65
        and r["detail"] > 0.35
        and r["contrast"] > 1
        and r["outer"] > 0.45
    ]
    with ThreadPoolExecutor(3) as pool:
        return [
            (r, s)
            for r, s in pool.map(lambda row: adjust(paths, row), eligible)
            if s is not None
        ]


def search(rgb, n, ratios, device):
    found = {}
    for start in range(n, len(rgb), 512):
        end = min(start + 512, len(rgb))
        scores, loc = bank(rgb[:n], rgb[start:end], ratios[start - n : end - n], device)
        found.update(windows(scores, loc, start))
        del scores, loc
    return found


def keep(pair):
    """Retain exact and embedded matches. Require strong evidence for displaced scenes."""
    import cv2

    from .retrieval import area

    r = pair.get("registration")
    if r and area(r) >= 0.30:
        if min(r["gray"], r["detail"]) >= 0.96:
            return True
        box = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        quad = np.float32(r["quad"])
        if not cv2.isContourConvex(quad):
            return False
        overlap, _ = cv2.intersectConvexConvex(box, quad)
        return overlap / min(1.0, area(r)) >= 0.90
    if pair["kind"] not in ("tiny", "rectified"):
        return True
    review = pair.get("review", {})
    if review.get("reason") in ("weak", "competing"):
        return False
    if review.get("reason") == "margin":
        return review["error"] <= 8 and review["detail"] >= 0.90
    return True


def rescue(checked):
    """Choose a single location only if the colour residual and bandpass gates agree."""
    from . import priority

    by_query = {}
    for r, s in checked:
        if s[28] < 0.95 or s[32] >= 0.20 or s[30] >= 7:
            continue
        key = (r["g"], r["q"])
        # Avoid counting two window scales of the same image as competitors.
        costs = by_query.setdefault(r["q"], {})
        cost = s[32] + 1 - s[28] + s[30] / 100
        if key not in costs or cost < costs[key][0]:
            costs[key] = (cost, r, s)
    for j, costs in sorted(by_query.items()):
        ranked = sorted(costs.values(), key=lambda x: x[0])
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.03:
            continue
        _, r, s = ranked[0]
        key = (r["g"], j)
        review = priority.assess([(key, "tiny", s)])[key]
        yield {
            "a": key[0],
            "b": j,
            "kind": "tiny",
            "alignment": {**r, "refined": True},
            "review": review,
        }


def extend(paths, results, previous, extra):
    from .priority import prioritize

    out = [p for p in prioritize(paths, results) if keep(p)]
    covered = {p["b"] for p in out}
    rows = [
        {**r, "descriptor": name}
        for name, bank_rows in [("tiny", previous), ("micro", extra)]
        for r in bank_rows
    ]
    out.extend(rescue(check(paths, rows, covered)))
    return sorted(out, key=lambda p: bool(p.get("review", {}).get("reason")))
