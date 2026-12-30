"""A separate RootSIFT retrieval and geometric verification branch."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

LIMIT = 192
WIDTH = 134  # x, y, scale, orientation, image width, height, RootSIFT
BUCKETS = (192, 160, 128, 96, 64, 48, 32, 24, 16, 8)


def points(gray):
    import cv2

    # Request surplus keypoints because multiple orientations can share a centre.
    model = cv2.SIFT_create(
        nfeatures=LIMIT * 2, contrastThreshold=0.0066667, nOctaveLayers=4
    )
    keys, desc = model.detectAndCompute(gray, None)
    out = np.zeros((LIMIT, WIDTH), np.float32)
    if desc is None:
        return out
    chosen = []
    seen = set()
    for i in sorted(range(len(keys)), key=lambda i: -keys[i].response):
        x, y = keys[i].pt
        loc = round(x), round(y)
        if loc in seen:
            continue
        seen.add(loc)
        k = keys[i]
        out[len(chosen), :6] = (
            x,
            y,
            k.size,
            np.deg2rad(k.angle),
            gray.shape[1],
            gray.shape[0],
        )
        chosen.append(i)
        if len(chosen) == LIMIT:
            break
    d = desc[chosen]
    root = np.sqrt(np.maximum(d / np.maximum(1e-8, d.sum(1, keepdims=True)), 1e-6))
    out[: len(chosen), 6:] = root / np.linalg.norm(root, axis=1, keepdims=True)
    return out


def extract(paths, reflected, out, workers=3):
    """Rows after len(paths) are mirrored versions of the requested indices."""
    import cv2

    def load(i):
        with Image.open(paths[i]) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("Image too large")
            im = ImageOps.exif_transpose(im).convert("L")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            gray = np.asarray(im)
        out[i] = points(gray)
        if i in reflected:
            out[reflected[i]] = points(np.ascontiguousarray(gray[:, ::-1]))

    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(paths), 256):
                list(pool.map(load, range(start, min(start + 256, len(paths)))))
    finally:
        cv2.setNumThreads(prev)


def counts(data):
    sizes = (data[:, :, 2] > 0).sum(1)
    return np.select([sizes >= x for x in BUCKETS], BUCKETS, default=0).astype(int)


def visual_words(data, n, device):
    """Two random gallery vocabularies. No query labels or file identifiers."""
    import torch
    from scipy.sparse import csr_matrix

    sizes = counts(data)
    gi, gj = np.where(np.arange(LIMIT)[None, :] < sizes[:n, None])
    k = min(8192, len(gi) // 2)
    if not k:
        return csr_matrix((len(data), 1), dtype=np.float32)
    select = np.random.default_rng(404).choice(len(gi), 2 * k, replace=False)
    bank = torch.from_numpy(data[gi[select], gj[select], 6:]).to(device)
    rows = []
    cols = []
    with torch.inference_mode():
        for start in range(0, len(data), 16):
            i, j = np.where(np.arange(LIMIT)[None, :] < sizes[start : start + 16, None])
            if not len(i):
                continue
            desc = torch.from_numpy(data[start + i, j, 6:]).to(device)
            for offset in (0, k):
                similarity = desc @ bank[offset : offset + k].T
                word = similarity.max(dim=1).indices.cpu().numpy()
                rows.append(start + i)
                cols.append(offset + word)
                del similarity
    x = csr_matrix(
        (
            np.ones(sum(map(len, rows)), np.float32),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(len(data), 2 * k),
    )
    x.data[:] = 1
    idf = np.log((1 + n) / (1 + np.asarray(x[:n].sum(axis=0)).ravel())) + 1
    x.data *= idf[x.indices]
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return x.multiply((1 / np.maximum(norms, 1e-8))[:, None]).tocsr()


def shortlist(words, n, dino):
    """Two visual-word neighbors, one reflected, plus DINOv2 top one."""
    m = len(dino)
    if words.shape[0] != m + (m - n) or n < 1 or n >= m:
        raise ValueError("Expected gallery, query and reflected query rows")
    picked = {}
    for flip in (False, True):
        begin = m if flip else n
        stop = len(dino) if not flip else words.shape[0]
        sim = (words[begin:stop] @ words[:n].T).toarray()
        k = 1 if flip else min(2, n)
        indices = np.argpartition(sim, -k, axis=1)[:, -k:]
        for q, ids in enumerate(indices):
            for g in ids:
                if sim[q, g] > 0:
                    picked[(int(g), q + n, flip)] = "bow"
    nearest = np.argmax(dino[n:] @ dino[:n].T, axis=1)
    for q, g in enumerate(nearest):
        key = (int(g), q + n, False)
        picked[key] = "both" if key in picked else "dino"
    return [(*key, source) for key, source in sorted(picked.items())]


def check_geometry(a, b, indices):
    """Measure homography agreement and spatial spread in both images."""
    import cv2

    count = len(indices)
    result = {"matched": count, "inliers": 0, "spread": 0.0}
    if count < 8:
        return result
    x, y = a[indices[:, 0], :2], b[indices[:, 1], :2]
    H, ok = cv2.findHomography(x, y, cv2.RANSAC, 3.0, maxIters=1000, confidence=0.995)
    if H is None or ok is None or not np.isfinite(H).all():
        return result
    mask = ok.ravel().astype(bool)

    def cover(pts, size):
        return (
            cv2.contourArea(cv2.convexHull(pts[mask])) / float(np.prod(size))
            if mask.sum() >= 3
            else 0
        )

    result.update(
        inliers=int(mask.sum()),
        spread=round(min(cover(x, a[0, 4:6]), cover(y, b[0, 4:6])), 7),
    )
    return result


def passes(evidence):
    n = evidence["inliers"]
    return n >= 8 and n >= 0.35 * evidence["matched"] and evidence["spread"] >= 0.003


def ratio_pairs(a, b):
    """Mutual nearest neighbors with Lowe's ratio test on gallery descriptors."""
    import cv2

    if min(len(a), len(b)) < 2:
        return np.empty((0, 2), int)
    x, y = np.ascontiguousarray(a[:, 6:]), np.ascontiguousarray(b[:, 6:])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(y, x)}
    return np.asarray(
        [
            (m.queryIdx, m.trainIdx)
            for m, second in matcher.knnMatch(x, y, k=2)
            if m.distance < 0.8 * second.distance
            and reverse.get(m.trainIdx) == m.queryIdx
        ],
        int,
    ).reshape(-1, 2)


def sample_pairs(data, pairs, n, m):
    sizes = counts(data)
    for g, q, flip, source in pairs:
        r = m + q - n if flip else q
        a = data[g, : sizes[g]]
        b = data[r, : sizes[r]]
        yield a, b, {"g": g, "q": q, "flip": flip, "source": source}


def scan_hybrid(items, previous, paths, vectors, device):
    from itertools import combinations
    from time import perf_counter

    import cv2

    from .audit import MAX_PAIRS, SPLITS

    start = perf_counter()
    accepted = {(p["a"], p["b"]) for p in previous}
    groups = [[i for i, x in enumerate(items) if x.split == split] for split in SPLITS]
    new = {}
    tested = 0
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for left, right in combinations([g for g in groups if g], 2):
            ids = left + right
            n, m = len(left), len(ids)
            data = np.empty((m + len(right), LIMIT, WIDTH), np.float32)
            extract(
                [paths[i] for i in ids], {n + j: m + j for j in range(len(right))}, data
            )
            words = visual_words(data, n, device)
            pairs = shortlist(words, n, vectors["dinov2"][ids])
            for a, b, info in sample_pairs(data, pairs, n, m):
                i, j = ids[info["g"]], ids[info["q"]]
                if (i, j) in accepted:
                    continue
                tested += 1
                evidence = check_geometry(a, b, ratio_pairs(a, b))
                if not passes(evidence):
                    continue
                prior = new.get((i, j))
                if prior and prior["geometry"]["inliers"] >= evidence["inliers"]:
                    continue
                new[i, j] = {
                    "a": i,
                    "b": j,
                    "kind": "geometry",
                    "geometry": {
                        **evidence,
                        "flip": info["flip"],
                        "source": info["source"],
                    },
                    "scores": {
                        k: float(np.clip(v[i] @ v[j], -1, 1))
                        for k, v in vectors.items()
                    },
                }
                if len(previous) + len(new) > MAX_PAIRS:
                    raise ValueError("Over 5,000 pairs. Use a smaller subset.")
            del data
    finally:
        cv2.setNumThreads(threads)
    ordered = sorted(new.values(), key=lambda p: -p["geometry"]["inliers"])
    return previous + ordered, {
        "tested": tested,
        "added": len(new),
        "seconds": round(perf_counter() - start, 3),
    }
