"""Delay extra gallery passes until earlier verifiers have identified unresolved queries."""

import numpy as np

from . import chroma, micro, priority, retrieval, tiny


class Winners:
    """Store only the winning orientation for each source, preserving first-view ties."""

    def __init__(self, n, m):
        self.score = np.empty((n, m), np.float32)
        self.location = np.empty((n, m), np.int16)
        self.rotation = np.empty((n, m), np.uint8)

    def update(self, i, scores, locations):
        turn = scores.argmax(axis=1)
        rows = slice(i, i + len(scores))
        self.rotation[rows] = turn
        self.score[rows] = np.take_along_axis(scores, turn[:, None, :], axis=1)[:, 0]
        self.location[rows] = np.take_along_axis(locations, turn[:, None, :], axis=1)[
            :, 0
        ]

    def pick(self, queries, angles, k):
        result = {}
        for start in range(0, len(queries), 128):
            ranks = retrieval.top(self.score[:, start : start + 128], k)
            for idx, ids in enumerate(ranks, start):
                for i in ids:
                    result[int(i), queries[idx]] = (
                        int(self.location[i, idx]),
                        angles[self.rotation[i, idx]],
                        float(self.score[i, idx]),
                    )
        return result


def search(rgb, n, ratios, covered, device, colour=False):
    pending = [j for j in range(n, len(rgb)) if j not in covered]
    args = {}
    angles, k = micro.ANGLES, 8
    if colour:
        angles, k = chroma.ANGLES, chroma.K
        args = {
            "angles": angles,
            "grids": chroma.GRIDS,
            "zoom": chroma.ZOOM,
            "normalizer": chroma.normalize_rgb,
            "model_factory": chroma.network,
            "weights": "chroma.npz",
        }
    found = {}
    for i in range(0, len(pending), 1024):
        ids = pending[i : i + 1024]
        ratio = [1.0 if colour else ratios[j - n] for j in ids]
        winners = Winners(n, len(ids))
        micro.bank(rgb[:n], rgb[ids], ratio, device, winners=winners, **args)
        found.update(winners.pick(ids, angles, k))
        del winners
    return found


def run(paths, rgb, n, ratios, device, pairs, previous, robust):
    kept = [p for p in priority.prioritize(paths, pairs) if micro.keep(p)]
    covered = {p["b"] for p in kept}
    extra = search(rgb, n, ratios, covered, device)
    checked = tiny.align(paths, extra, n, micro.GRIDS) if extra else []
    rows = [
        {**r, "descriptor": key}
        for key, group in (("tiny", previous), ("micro", checked))
        for r in group
    ]
    kept.extend(micro.rescue(micro.check(paths, rows, covered)))
    union = set(extra)
    if robust:
        fallback = search(rgb, n, ratios, {p["b"] for p in kept}, device, True)
        union.update(fallback)
        kept = chroma.extend(paths, kept, chroma.align(paths, fallback, n))
    return sorted(kept, key=lambda p: bool(p.get("review", {}).get("reason"))), union
