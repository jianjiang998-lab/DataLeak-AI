"""Score a small union of ranks before decoding high resolution evidence."""

import json
from importlib.resources import files
from itertools import islice, pairwise

import numpy as np
from scipy.special import expit

from .retrieval import channels, top

BRANCHES = ("global", "patch", "trained", "tile")
RANKS = 32


def compact(matrix):
    """Keep relative scores for potentially useful neighbors."""
    neighbors = top(matrix, RANKS)
    raw = np.take_along_axis(matrix, neighbors.T, axis=0).T
    return neighbors, raw


def summaries(arrays, n, device, tiles):
    result = {"tile": compact(tiles)}
    for k, scores in islice(channels(arrays, n, device), 3):
        result[k] = compact(scores)
    return result


def features(results):
    """Pair features contain no image identity or query-specific labels."""
    m = len(results["global"][0])
    arrays = []
    pairs = []
    for q in range(m):
        candidates = np.unique(np.concatenate([results[k][0][q] for k in BRANCHES]))
        rows = []
        memberships = []
        for k in BRANCHES:
            idx, raw = results[k]
            score = raw[q]
            high = score[0]
            low = score[-1]
            where = np.searchsorted(candidates, idx[q])
            rank = np.full(len(candidates), len(score), np.int32)
            rank[where] = np.arange(len(score))
            v = np.full(len(candidates), low, np.float32)
            v[where] = score
            memberships.append(rank < len(score))
            rows.extend(
                [
                    v,
                    v - high,
                    (v - low) / max(0.0001, high - low),
                    1.0 / (rank + 1),
                    np.log1p(rank),
                    np.full_like(v, high - low),
                ]
            )
        arrays.append(np.column_stack([*rows, np.sum(memberships, axis=0)]))
        pairs.append(np.column_stack([candidates, np.full(len(candidates), q)]))
    return np.concatenate(pairs), np.concatenate(arrays).astype(np.float32)


def model():
    return json.loads(files("dataleak").joinpath("ranker.json").read_text())


def predict(x, net):
    z = (x - np.asarray(net["mean"])) / np.asarray(net["scale"])
    for i, (w, b) in enumerate(net["layers"]):
        z = z @ np.asarray(w) + np.asarray(b)
        if i + 1 < len(net["layers"]):
            z = np.maximum(z, 0.0)
    return expit(z[:, 0])


def order(results, net):
    pairs, x = features(results)
    scores = predict(x, net)
    offsets = np.r_[0, np.nonzero(np.diff(pairs[:, 1]))[0] + 1, len(pairs)]
    for q, (a, b) in enumerate(pairwise(offsets)):
        idx = np.argsort(-scores[a:b], kind="stable") + a
        yield q, pairs[idx, 0], scores[idx]


def shortlist(results, n):
    """Use a small budget for confident queries and a wider one otherwise."""
    return {
        (int(i), j + n)
        for j, ids, p in order(results, model())
        for i in ids[: 2 if p[0] > 0.60 else 12]
    }


def verification_options(variant):
    """Shared by cold scans and cached batches."""
    if variant not in (
        "micro",
        "robust",
        "joint",
        "precise",
        "consensus",
        "footprint",
        "shear",
        "native",
    ):
        return {}
    return {
        "micro_mode": True,
        "robust": variant == "robust",
        "joint_mode": variant
        in ("joint", "precise", "consensus", "footprint", "shear", "native"),
        "precise": variant in ("precise", "consensus", "footprint", "shear", "native"),
        "consensus": variant in ("consensus", "footprint", "shear", "native"),
        "footprint_mode": variant in ("footprint", "shear", "native"),
        "shear_mode": variant in ("shear", "native"),
        "native_mode": variant == "native",
    }


def group(
    paths,
    arrays,
    n,
    device,
    exact,
    ratios=None,
    counts=None,
    micro_mode=False,
    robust=False,
    joint_mode=False,
    precise=False,
    consensus=False,
    footprint_mode=False,
    shear_mode=False,
    native_mode=False,
):
    from . import embedded, retrieval, tiles, tiny

    rgb = tiles.load_images(paths)
    scores, _ = tiles.retrieve(rgb, n, device)
    windows = tiny.search(rgb, n, ratios, device) if ratios is not None else {}
    if not micro_mode and not joint_mode:
        del rgb
    ranks = summaries(arrays, n, device, scores)
    proposed = shortlist(ranks, n)
    confirmed = {(p["a"], p["b"]): p for p in exact}
    for p in embedded.match(paths, ranks["global"][0], n):
        confirmed.setdefault((p["a"], p["b"]), p)
    proposed.update(windows)
    pending = proposed - confirmed.keys()
    hits = retrieval.select([], retrieval.register(paths, pending, n))
    results = [*confirmed.values(), *hits]
    previous = []
    if windows:
        covered = {p["b"] for p in results}
        missing = {pair: win for pair, win in windows.items() if pair[1] not in covered}
        previous = tiny.align(paths, missing, n)
        results.extend(tiny.choose(previous, covered))
    if joint_mode:
        from . import joint

        results, more = joint.run(
            paths,
            rgb,
            n,
            ratios,
            device,
            results,
            previous,
            ranks,
            precise=precise,
            consensus=consensus,
            footprint_mode=footprint_mode,
            shear_mode=shear_mode,
        )
        proposed.update(more)
    elif micro_mode:
        from . import cascade

        results, more = cascade.run(
            paths, rgb, n, ratios, device, results, previous, robust
        )
        proposed.update(more)
    if native_mode:
        from . import guard, native, peak, rescue

        def supplement(ids, records):
            hits, extra = rescue.expand(paths, rgb, n, device, proposed, ids, records)
            proposed.update(extra)
            return hits

        results.extend(
            native.recover(paths, proposed, results, device, supplement=supplement)
        )
        results = [
            p
            for p in guard.filter_pairs(paths, results)
            if not peak.ambiguous(paths, p)
        ]
    if counts is not None:
        from collections import Counter

        size = Counter(j for _, j in proposed)
        scheduled = Counter(j for _, j in pending)
        counts.update({j: (size[j], scheduled[j]) for j in range(n, len(paths))})
    return results, {
        "aligned": sum(p["kind"] == "tiny" for p in results),
        "gallery": n,
        "queries": len(paths) - n,
        "candidates": len(proposed),
        "registered": len(pending),
        "embedded": sum(p["kind"] == "embedded" for p in results),
    }


def scan(root, items, base, dense, variant="efficient", **options):
    from importlib.util import find_spec
    from itertools import combinations
    from pathlib import Path

    from .audit import MAX_PAIRS, SPLITS
    from .embeddings import encode

    if find_spec("cv2") is None:
        raise RuntimeError(
            'Install local dependencies with python -m pip install ".[local]"'
        )
    paths = [Path(root) / s.path for s in items]
    vectors, stats = encode(paths, "dinov2", dense_sink=dense, **options)
    groups = [[i for i, x in enumerate(items) if x.split == s] for s in SPLITS]
    info = {"variant": variant, "groups": []}
    results = []
    for left, right in combinations([g for g in groups if g], 2):
        ids = left + right
        idx = {i: k for k, i in enumerate(ids)}
        exact = [
            {**p, "a": idx[p["a"]], "b": idx[p["b"]]}
            for p in base
            if p["kind"] == "exact" and p["a"] in idx and p["b"] in idx
        ]
        arrays = {
            "global": vectors[ids],
            "dense": dense if len(ids) == len(items) else dense[ids],
        }
        args = {}
        if variant in (
            "tiny",
            "priority",
            "micro",
            "robust",
            "joint",
            "precise",
            "consensus",
            "footprint",
            "shear",
            "native",
        ):
            args["ratios"] = [items[i].size[0] / items[i].size[1] for i in right]
        args.update(verification_options(variant))
        hits, meta = group(
            [paths[i] for i in ids], arrays, len(left), stats["device"], exact, **args
        )
        if variant == "priority":
            from .priority import prioritize

            hits = prioritize([paths[i] for i in ids], hits)
        if variant in (
            "micro",
            "priority",
            "robust",
            "joint",
            "precise",
            "consensus",
            "footprint",
            "shear",
            "native",
        ):
            meta["uncertain"] = sum(
                bool(p.get("review", {}).get("reason")) for p in hits
            )
        info["groups"].append(meta)
        results.extend({**p, "a": ids[p["a"]], "b": ids[p["b"]]} for p in hits)
        if len(results) > MAX_PAIRS:
            raise ValueError("Over 5,000 pairs. Use a smaller subset.")
    if variant in (
        "priority",
        "micro",
        "robust",
        "joint",
        "precise",
        "consensus",
        "footprint",
        "shear",
        "native",
    ):
        results.sort(key=lambda p: bool(p.get("review", {}).get("reason")))
    return results, {"encoders": {"dinov2": stats}, "adaptive": info}
