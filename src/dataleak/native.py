"""High-resolution localization on a shortlist of unresolved pairs."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dataleak import evidence

SIZES = (158, 202, 254, 308, 360)
ZOOM = 1.37
VIEWS = tuple((a, s) for a in (-30, -13, 13, 30) for s in (0, -0.19, 0.19))


def rotation(angle, shear):
    import cv2

    return (
        np.array([[1, shear], [0, 1]])
        @ cv2.getRotationMatrix2D((0, 0), angle, ZOOM)[:, :2]
    )


def templates(photo):
    import cv2

    rgb = cv2.resize(photo, (128, 128), interpolation=cv2.INTER_AREA)
    out = []
    for angle, skew in VIEWS:
        A = rotation(angle, skew)
        t = np.column_stack([A, (np.eye(2) - A) @ np.full(2, 63.5)])
        z = cv2.warpAffine(rgb, t, (128, 128), borderMode=cv2.BORDER_REFLECT_101)
        out.append(cv2.resize(z, (8, 8), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def vectors(rgb, query=False, side=8):
    import torch
    import torch.nn.functional as F

    # Normalized gray samples plus smooth penalties for extreme contrast and colour changes
    rgb = rgb.permute(0, 3, 1, 2).contiguous()
    gray = 0.30 * rgb[:, 0] + 0.59 * rgb[:, 1] + 0.11 * rgb[:, 2]
    raw = gray.unfold(1, side, 1).unfold(2, side, 1).reshape(len(rgb), -1, side * side)
    z = raw - raw.mean(-1, keepdim=True)
    norm = (z.square().mean(-1, keepdim=True) + 2.25).sqrt()
    x = z / (side * norm)
    avg = F.avg_pool2d(rgb, side, stride=1).flatten(2).transpose(1, 2)
    # Dot product of the two augmented vectors is normalized correlation minus squared distance.
    features = torch.cat([0.0015 * avg, 0.14 * norm.log()], -1)
    offset = -features.square().sum(-1, keepdim=True)
    one = torch.ones_like(offset)
    special = (offset, one) if query else (one, offset)
    return torch.cat((x, features * 1.41421356, *special), -1)


def locate(files, pairs, device, *, sizes=SIZES, progress=None):
    import cv2
    import torch

    if not pairs:
        return []
    grouped = defaultdict(list)
    ids = sorted({j for i, j in pairs})
    lookup = {j: k for k, j in enumerate(ids)}
    for i, j in sorted(pairs):
        grouped[i].append(j)

    def load(i):
        return evidence.photo(files[i])

    def query(j):
        return templates(load(j))

    def gallery(i):
        photo = load(i)
        return [cv2.resize(photo, (s, s), interpolation=cv2.INTER_AREA) for s in sizes]

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    order = sorted(grouped, key=lambda i: len(grouped[i]))
    results = []
    with torch.inference_mode(), ThreadPoolExecutor(3) as reader:
        x = np.concatenate(list(reader.map(query, ids)))
        targets = vectors(tensor(x), True).reshape(len(ids), len(VIEWS), -1).to(dtype)
        for start in range(0, len(order), 32):
            block = order[start : start + 32]
            images = list(reader.map(gallery, block))
            for begin in range(0, len(block), 4):
                group = block[begin : begin + 4]
                m = max(len(grouped[i]) for i in group)
                idx = np.zeros((len(group), m), np.int64)
                for t, i in enumerate(group):
                    idx[t, : len(grouped[i])] = [lookup[j] for j in grouped[i]]
                q = targets[torch.as_tensor(idx, device=device)].flatten(1, 2)
                out = []
                for level, size in enumerate(sizes):
                    rgb = tensor(
                        np.stack([a[level] for a in images[begin : begin + len(group)]])
                    )
                    bank = vectors(rgb).to(dtype).transpose(1, 2)
                    batches = []
                    for off in range(0, q.shape[1], 64):
                        sim = torch.bmm(q[:, off : off + 64], bank)
                        v, k = sim.max(-1)
                        batches.append(torch.stack([v.float(), k.float()], -1))
                        del sim
                    out.append(torch.cat(batches, 1))
                    del bank
                ans = (
                    torch.stack(out, 2)
                    .cpu()
                    .numpy()
                    .reshape(len(group), m, len(VIEWS), len(sizes), 2)
                )
                for t, i in enumerate(group):
                    for col, j in enumerate(grouped[i]):
                        results.append((i, j, ans[t, col]))
            if progress:
                progress(start + len(block))
    return results


def seeds(found, limit=8, starts=3):
    by_query = defaultdict(list)
    for i, j, v in found:
        by_query[j].append((float(v[..., 0].max()), i, v))
    for j, items in sorted(by_query.items()):
        for rank, (score, i, v) in enumerate(
            sorted(items, key=lambda p: (-p[0], p[1]))[:limit], 1
        ):
            if score < 0.48:
                break
            points = []
            for view, s in zip(
                *np.unravel_index(
                    np.argsort(-v[..., 0], axis=None, kind="stable"), v.shape[:2]
                ),
                strict=True,
            ):
                z, idx = v[view, s]
                size = SIZES[s]
                x = (int(idx) % (size - 7) + 4) / size
                y = (int(idx) // (size - 7) + 4) / size
                span = 8 * ZOOM / size
                if any(
                    (x - u) ** 2 + (y - w) ** 2 < (0.12 * span) ** 2 for u, w in points
                ):
                    continue
                points.append((x, y))
                yield i, j, rank, len(points), float(z), x, y, size, *VIEWS[view]
                if len(points) == starts:
                    break


def align(a, b, x, y, size, angle, skew):
    import cv2

    base = np.array([a.shape[1], a.shape[0]])
    basis = (base[:, None] * rotation(angle, skew)) / (size * 8)
    origin = base * [x, y] - 0.5
    mat = np.column_stack([basis, origin - basis @ np.full(2, 47.5)])
    flags = cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC
    view = cv2.warpAffine(
        a, mat, (96, 96), flags=flags, borderMode=cv2.BORDER_REFLECT_101
    )
    core = b[12:-12, 12:-12].copy()
    if core.std() < 1.4:
        return

    def fit(kind, warp, k, count):
        return cv2.findTransformECC(
            core,
            view,
            warp,
            kind,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, count, 1e-5),
            None,
            k,
        )

    try:
        corr, aff = fit(cv2.MOTION_AFFINE, np.float32([[1, 0, 28], [0, 1, 28]]), 5, 28)
    except cv2.error:
        return
    if corr < 0.86 or not np.isfinite(aff).all() or np.linalg.det(aff[:, :2]) <= 0:
        return
    singular = np.linalg.svd(aff[:, :2], compute_uv=False)
    if singular.min() < 0.60 or singular.max() > 1.55:
        return
    A = np.vstack([aff, [0.0, 0.0, 1.0]])
    corners = np.float32([[-0.5, -0.5], [63.5, -0.5], [63.5, 63.5], [-0.5, 63.5]]) - 12

    def project(h):
        return cv2.perspectiveTransform(corners[None], h)[0]

    if np.max(abs(project(A) - corners - 28)) > 22:
        return
    try:
        value, h = fit(cv2.MOTION_HOMOGRAPHY, np.float32(A), 5, 18)
        if (
            value > corr
            and np.isfinite(h).all()
            and np.max(abs(project(h) - project(A))) <= 13
        ):
            A = h
    except cv2.error:
        pass
    H = (
        np.vstack([mat, [0, 0, 1]])
        @ A
        @ np.float64([[1, 0, -12], [0, 1, -12], [0, 0, 1]])
    )
    quad = (cv2.perspectiveTransform((corners + 12)[None], H)[0] + 0.5) / base
    if quad.min() < -0.03 or quad.max() > 1.03:
        return
    pred = cv2.warpPerspective(
        a, H, (64, 64), flags=flags, borderMode=cv2.BORDER_REFLECT_101
    )

    def corrcoef(a, b):
        return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])

    def center(z):
        return z[12:-12, 12:-12]

    gray = corrcoef(center(pred), core)
    if gray < 0.86:
        return

    def band(z):
        z = z.astype(np.float32)
        return cv2.GaussianBlur(z, (0, 0), 1) - cv2.GaussianBlur(z, (0, 0), 2.8)

    u, v = map(band, [pred, b])
    detail = corrcoef(center(u), center(v))
    outer = corrcoef(pred, b)
    if detail < 0.30 or outer < 0.40:
        return
    mask = np.zeros((64, 64), bool)
    mask[6:-6, 6:-6] = True
    mask[13:-13, 13:-13] = False
    return {
        "quad": quad.tolist(),
        "gray": gray,
        "detail": detail,
        "outer": outer,
        "contrast": float(min(center(u).std(), center(v).std())),
        "ring": corrcoef(u[mask], v[mask]),
        "ring_gray": corrcoef(pred[mask], b[mask]),
    }


def candidates(files, results, limit=8, starts=3):
    from functools import lru_cache

    import cv2

    @lru_cache(maxsize=16)
    def gray(i):
        return cv2.cvtColor(evidence.photo(files[i]), cv2.COLOR_RGB2GRAY)

    @lru_cache(maxsize=16)
    def small(j):
        return cv2.resize(gray(j), (64, 64), interpolation=cv2.INTER_AREA)

    def one(seed):
        i, j, rank, start, score, x, y, size, angle, skew = seed
        row = align(gray(i), small(j), x, y, size, angle, skew)
        if row:
            return dict(
                g=i,
                q=j,
                angle=angle,
                descriptor="native",
                tile=score,
                bank_rank=rank,
                start=start,
                **row,
            )

    with ThreadPoolExecutor(3) as pool:
        return [row for row in pool.map(one, seeds(results, limit, starts)) if row]


def measure(files, rows):
    """Reserve a ring outside the fitted central 40 pixels for verification."""
    from . import footprint, priority

    def one(row):
        i, j = row["g"], row["q"]
        s = priority.evidence(files[i], files[j], row)
        if s is None:
            return None
        left, right = evidence.photo(files[i]), evidence.photo(files[j])
        local = footprint.measure(left, right, row["quad"])
        repeat = footprint.repetitions(left, right, row["quad"])
        return row, s, local, repeat

    with ThreadPoolExecutor(3) as pool:
        return [item for item in pool.map(one, rows) if item is not None]


def decide(records, *, gap=0.16, minimum=0.84, repeat_guard=True):
    """Compare different images after combining all views of the same image."""
    from . import priority, verifier

    choices = defaultdict(dict)
    checks = [(r, s) for r, s, f, reps in records if s is not None]
    values = iter(verifier.logits(checks))
    for r, s, f, reps in records:
        if s is None:
            continue
        z = float(next(values))
        score = float(
            0.4 * f[1]
            + 0.3 * r["detail"]
            + 0.3 * r["ring"]
            + 0.2 * r["ring_gray"]
            - 0.4 * f[13]
            - 0.12 * s[32]
        )
        if not np.isfinite([score, z, *reps, s[30]]).all():
            continue
        group = choices[r["q"]]
        i = r["g"]
        if i not in group or score > group[i][0]:
            group[i] = score, r, s, z, float(min(reps))
    for j, group in sorted(choices.items()):
        order = sorted(group.values(), key=lambda x: -x[0])
        score, r, s, z, repeat = order[0]
        margin = score - order[1][0] if len(order) > 1 else None
        if score < minimum or (margin is not None and margin < gap):
            continue
        if (
            repeat_guard
            and repeat > 0.96
            and (s[30] > 3 or (margin is not None and margin < 0.28))
        ):
            continue
        if z < -2 and s[30] > 3:
            continue
        key = r["g"], j
        review = priority.assess([(key, "tiny", s)])[key]
        review["reason"] = "native"
        yield {
            "a": key[0],
            "b": j,
            "kind": "tiny",
            "alignment": {
                **r,
                "refined": True,
                "local_score": round(score, 5),
                "local_gap": None if margin is None else round(margin, 5),
                "repeat_peak": round(repeat, 5),
            },
            "review": review,
        }


def recover(files, proposed, existing, device, *, supplement=None):
    """Retain the original shortlist decisions before optional supplemental search."""
    import cv2

    covered = {p["b"] for p in existing}
    remaining = sorted({j for i, j in proposed} - covered)
    if not remaining:
        return []
    tasks = defaultdict(list)
    for i, j in proposed:
        if j not in covered:
            tasks[j].append((i, j))
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    results = []
    try:
        for offset in range(0, len(remaining), 512):
            pairs = [k for j in remaining[offset : offset + 512] for k in tasks[j]]
            found = locate(files, pairs, device)
            rows = candidates(files, found, limit=10, starts=4)
            records = measure(files, rows)
            hits = list(decide(records))
            results.extend(hits)
            if supplement is not None:
                found_ids = {p["b"] for p in hits}
                queries = [
                    j for j in remaining[offset : offset + 512] if j not in found_ids
                ]
                if queries:
                    results.extend(supplement(queries, records))
    finally:
        cv2.setNumThreads(previous)
    return results
