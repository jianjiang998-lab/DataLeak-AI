"""Pair-level MLP inference, shared between offline experiments and scans."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .geometry import passes

BASE = [
    "dino",
    "clip",
    "dino_gap",
    "clip_gap",
    "legacy",
    "legacy_score",
    "legacy_local",
    "sift_n",
    "sift_good",
    "sift_fraction",
    "sift_spread",
]
PATCH = ["tile", "tile_gap", "verified", "coarse", "aligned", "detail"]
GLUE = ["ran", "glue_n", "glue_good", "glue_fraction", "glue_spread"]
NAMES = BASE + PATCH + GLUE


def key(r):
    return (r["g"], r["q"])


def want_glue(sift):
    """Reserve the learned matcher for plausible, unresolved candidates."""
    return not passes(sift) and (
        sift["source"] in ("dino", "both") or sift["matched"] >= 4
    )


def best(rows):
    out = {}

    def rank(r):
        return passes(r), r["inliers"], r["matched"], r["spread"]

    for r in rows:
        pair = key(r)
        if pair not in out or rank(out[pair]) < rank(r):
            out[pair] = r
    return out


def stats(row):
    if row is None:
        return [0.0] * 4
    return [
        np.log1p(row["matched"]),
        np.log1p(row["inliers"]),
        row["inliers"] / max(1, row["matched"]),
        np.sqrt(row["spread"]),
    ]


def runner_up(matrix):
    if len(matrix) < 2:
        return np.zeros(matrix.shape[1]), np.zeros(matrix.shape[1])
    x = np.partition(matrix, -2, axis=0)
    return x[-1], x[-2]


def features(dino, clip, n, control, sift, glue, scores, aligned):
    """Form the union without labels. Pair indices refer to gallery then query."""
    legacy = {(p["a"], p["b"]): p for p in control}
    sf = best(sift)
    lg = best(glue)
    tiles = {key(r): r for r in aligned}
    pairs = sorted(set(legacy) | set(sf) | set(tiles))
    d = dino[:n] @ dino[n:].T
    c = clip[:n] @ clip[n:].T
    peaks = [runner_up(mat) for mat in (d, c, scores)]
    rows = []
    for pair in pairs:
        i, j = pair
        col = j - n
        dd, cc, tt = d[i, col], c[i, col], scores[i, col]
        gd, gc, gt = [
            v - (second[col] if v == first[col] else first[col])
            for v, (first, second) in zip((dd, cc, tt), peaks, strict=True)
        ]
        prev = legacy.get(pair, {})
        a = tiles.get(pair, {})
        rows.append(
            [
                dd,
                cc,
                gd,
                gc,
                float(bool(prev)),
                prev.get("fusion", 0),
                float("local" in prev),
                *stats(sf.get(pair)),
                tt,
                gt,
                float(bool(a)),
                a.get("coarse", 0),
                a.get("aligned", 0),
                a.get("detail", 0),
                float(pair in lg),
                *stats(lg.get(pair)),
            ]
        )
    return np.asarray(pairs, dtype=int).reshape(-1, 2), np.asarray(
        rows, dtype=np.float32
    ).reshape(-1, len(NAMES))


def predict(x, model):
    cols = [NAMES.index(name) for name in model["features"]]
    z = (x[:, cols] - np.array(model["mean"], np.float32)) / np.array(
        model["scale"], np.float32
    )
    for i, layer in enumerate(model["layers"]):
        z = z @ np.asarray(layer["weights"], np.float32).T + np.array(
            layer["bias"], np.float32
        )
        if i + 1 < len(model["layers"]):
            z = np.maximum(z, 0)
    return expit(z[:, 0])


def scan_group(paths, vectors, control, n, device, variant, model, matcher=None):
    from time import perf_counter

    import cv2

    from . import geometry as geom
    from . import tiles

    t = perf_counter()
    m = len(paths)
    data = np.empty((m + m - n, geom.LIMIT, geom.WIDTH), np.float32)
    geom.extract(paths, {i: m + i - n for i in range(n, m)}, data)
    words = geom.visual_words(data, n, device)
    shortlist = geom.shortlist(words, n, vectors["dinov2"])
    sift = []
    pending = []
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        for a, b, r in geom.sample_pairs(data, shortlist, n, m):
            row = {**r, **geom.check_geometry(a, b, geom.ratio_pairs(a, b))}
            sift.append(row)
            if matcher is not None and want_glue(row):
                pending.append((a, b, r))
        start = perf_counter()
        glue = []
        if pending:
            from .glue import match

            glue = list(match(pending, device, matcher))
        glue_s = perf_counter() - start
        calls = len(pending)
        del pending, data, a, b
        images = tiles.load_images(paths)
        scores, loc = tiles.retrieve(images, n, device)
        aligned = list(tiles.verify(images, scores, loc))
    finally:
        cv2.setNumThreads(threads)
    pairs, x = features(
        vectors["dinov2"], vectors["clip"], n, control, sift, glue, scores, aligned
    )
    probs = predict(x, model)
    lkp = {key(r): r for r in aligned}
    old = {(p["a"], p["b"]): p for p in control}
    sf, lg = best(sift), best(glue)
    result = []
    for pos, ij in enumerate(pairs):
        i, j = pair = tuple(map(int, ij))
        prev = old.get(pair)
        if prev and prev["kind"] == "exact":
            result.append(prev)
            continue
        if probs[pos] < model["threshold"]:
            continue
        detail = lkp.get(pair, {})
        info = {
            "score": float(probs[pos]),
            "tile": float(scores[i, j - n]),
            "aligned": detail.get("aligned"),
            "detail": detail.get("detail"),
            "sift": sf.get(pair, {}).get("inliers", 0),
            "glue": lg.get(pair, {}).get("inliers"),
            "previous": bool(prev or (pair in sf and geom.passes(sf[pair]))),
        }
        p = {
            "a": i,
            "b": j,
            "kind": "adaptive",
            "adaptive": info,
            "scores": {"dinov2": float(x[pos, 0]), "clip": float(x[pos, 1])},
        }
        if detail.get("box") and detail["aligned"] >= 0.85:
            p["local"] = {
                "side": "left",
                "box": [v / 2 for v in detail["box"]],
                "mirror": detail["mirror"],
            }
        result.append(p)
    added = 0
    if variant in ("generalize-angle", "rectify", "retrieve"):
        from PIL import Image, ImageOps

        from .angles import search, supported

        ratios = []
        for path in paths[n:]:
            with Image.open(path) as im:
                w, h = ImageOps.exif_transpose(im).size
                ratios.append(w / h)
        seen = {(p["a"], p["b"]) for p in result}
        for r in search(images, n, ratios, device):
            ij = key(r)
            if ij in seen or not supported(r):
                continue
            seen.add(ij)
            i, j = ij
            result.append({"a": i, "b": j, "kind": "angle", "angle": r})
            added += 1
    registered = 0
    retrieval = {}
    if variant == "retrieve":
        from .retrieval import channels, fusion, register, select, top

        ranks = {
            k: top(matrix, 32)
            for k, matrix in channels(
                {**vectors, "global": vectors["dinov2"]}, n, device
            )
        }
        ranks["tile"] = top(scores, 32)
        rank = fusion(ranks)
        extended = {tuple(map(int, p)) for p in pairs}
        extended.update((int(i), n + j) for j, row in enumerate(rank) for i in row)
        del images, loc, scores
        verified = register(paths, extended, n)
        result = select(result, verified)
        registered = sum(p["kind"] == "rectified" for p in result)
        retrieval = {
            "extended": len(extended),
            "registered": registered,
            "fallback_threshold": 0.8,
        }
    if variant == "rectify":
        from .rectify import run

        pending = [tuple(map(int, p)) for p in pairs if tuple(p) not in seen]
        for row in run(paths, pending, n):
            ij = key(row)
            if ij in seen:
                continue
            seen.add(ij)
            result.append(
                {"a": ij[0], "b": ij[1], "kind": "rectified", "registration": row}
            )
            registered += 1
    return result, {
        **({"registered": registered} if variant == "rectify" else {}),
        **retrieval,
        "angles": added,
        "candidates": len(pairs),
        "checks": len(sift),
        "calls": calls,
        "glue_s": round(glue_s, 3),
        "seconds": round(perf_counter() - t, 3),
    }


def scan_adaptive(items, control, paths, vectors, device, variant, matcher):
    import json
    from importlib.resources import files
    from itertools import combinations

    from .audit import MAX_PAIRS, SPLITS

    if variant in ("generalize", "generalize-angle", "rectify", "retrieve"):
        model = json.loads(
            files("dataleak").joinpath("generalize.json").read_text(encoding="utf8")
        )
    else:
        model = json.loads(
            files("dataleak").joinpath("adaptive.json").read_text(encoding="utf8")
        )[variant]
    groups = [[i for i, x in enumerate(items) if x.split == s] for s in SPLITS]
    results = []
    info = {"variant": variant, "threshold": model["threshold"], "groups": []}
    for left, right in combinations([g for g in groups if g], 2):
        ids = left + right
        idx = {v: k for k, v in enumerate(ids)}
        subset = [
            {**p, "a": idx[p["a"]], "b": idx[p["b"]]}
            for p in control
            if p["a"] in idx and p["b"] in idx
        ]
        hits, stats = scan_group(
            [paths[i] for i in ids],
            {
                k: (v if ids == list(range(len(items))) else v[ids])
                for k, v in vectors.items()
            },
            subset,
            len(left),
            device,
            variant,
            model,
            matcher,
        )
        info["groups"].append(stats)
        results.extend({**p, "a": ids[p["a"]], "b": ids[p["b"]]} for p in hits)
        if len(results) > MAX_PAIRS:
            raise ValueError("Over 5,000 pairs. Use a smaller subset.")
    return sorted(
        results,
        key=lambda p: (
            -p.get("adaptive", {}).get("score", 2.0 if p["kind"] == "exact" else 0.0)
        ),
    ), info
