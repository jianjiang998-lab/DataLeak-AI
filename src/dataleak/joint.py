"""Label-free joint candidate ranking and geometric verification of difficult crops."""

import json
from functools import lru_cache
from importlib.resources import files

import numpy as np

from . import cascade, chroma, micro, priority, retrieval, tiny

K = 32
BUDGET = 12
FINE = (112, 92, 74, 58, 44, 32)
ANGLES = (0, -24, 24)
ZOOM = 1.05


@lru_cache(maxsize=1)
def model():
    return json.loads(files("dataleak").joinpath("joint.json").read_text())


def logits(x):
    params = model()
    linear = params["scores"]
    a = x[:, :28] @ np.asarray(linear["weight"]) + linear["bias"]
    net = params["network"]
    z = np.clip((x - net["mean"]) / net["scale"], -6.0, 6.0)
    for i, (w, b) in enumerate(net["layers"]):
        z = z @ np.asarray(w) + np.asarray(b)
        if i + 1 < len(net["layers"]):
            z = np.maximum(z, 0.0)
    return a, z[:, 0]


@lru_cache(maxsize=3)
def coordinates(grids):
    return np.array(
        [tiny.position(idx, grids) for idx in range(sum((w - 3) ** 2 for w in grids))]
    )


def features(candidates, lists, banks, j):
    """Match the training order, including candidates absent from a top-32 list."""
    fields = []
    for rank in lists:
        present = candidates[:, None] == rank
        ids = np.where(present.any(1), present.argmax(1), K)
        fields.extend([1 / (1 + ids), np.log1p(ids), ids < K])
    coords = []
    for rank, bank, (grids, angles, zoom) in zip(
        lists[:2],
        banks,
        [(micro.GRIDS, micro.ANGLES, 1.06), (chroma.GRIDS, chroma.ANGLES, chroma.ZOOM)],
        strict=True,
    ):
        v = bank.score[candidates, j]
        best = bank.score[rank[0], j]
        low = bank.score[rank[-1], j]
        fields.extend(
            [
                v,
                np.full_like(v, best) - v,
                v - low,
                (v - low) / np.maximum(np.float32(0.002), best - low),
                np.full_like(v, best - low),
            ]
        )
        size, x, y = coordinates(grids)[bank.location[candidates, j]].T
        coords.append(
            np.column_stack(
                [
                    (x + 2) / size,
                    (y + 2) / size,
                    zoom * 4 / size,
                    np.array(angles)[bank.rotation[candidates, j]],
                ]
            )
        )
    x, y = coords
    sep = np.linalg.norm(x[:, :2] - y[:, :2], axis=1) / np.sqrt(x[:, 2] * y[:, 2])
    fields.extend(
        [np.log1p(sep), np.abs(np.log(x[:, 2] / y[:, 2])), abs(x[:, 3] - y[:, 3])]
    )
    return np.column_stack(fields)


def order(banks, ranks, n, ids):
    first, second = [retrieval.top(b.score, K) for b in banks]
    for j, q in enumerate(ids):
        lists = [first[j], second[j]] + [
            ranks[k][0][q - n] for k in ("global", "tile", "trained", "patch")
        ]
        g = np.union1d(first[j], second[j])
        x = features(g, lists, banks, j)
        a, b = logits(x)
        score = (a + b) * 0.5
        perm = np.argsort(-score, kind="stable")
        yield j, q, g, lists, perm, score, a, b


def windows(rgb, n, ratios, ids, ranks, device):
    banks = []
    for colour in [False, True]:
        winner = cascade.Winners(n, len(ids))
        args = {}
        if colour:
            args = {
                "angles": chroma.ANGLES,
                "grids": chroma.GRIDS,
                "zoom": chroma.ZOOM,
                "normalizer": chroma.normalize_rgb,
                "model_factory": chroma.network,
                "weights": "chroma.npz",
            }
        micro.bank(
            rgb[:n],
            rgb[ids],
            [1.0 if colour else ratios[i - n] for i in ids],
            device,
            winners=winner,
            **args,
        )
        banks.append(winner)
    pools = [{}, {}]
    evidence = {}
    for j, q, g, lists, perm, score, a, b in order(banks, ranks, n, ids):
        for rank, k in enumerate(perm, 1):
            evidence[int(g[k]), q] = (rank, float(score[k]))
        # Keep the original single-branch proposals as well as both locations of the joint list.
        for bank, angles, pool, raw, limit in zip(
            banks,
            [micro.ANGLES, chroma.ANGLES],
            pools,
            lists[:2],
            [8, chroma.K],
            strict=True,
        ):
            for i in np.union1d(raw[:limit], g[perm[:BUDGET]]):
                pool[int(i), q] = (
                    int(bank.location[i, j]),
                    angles[bank.rotation[i, j]],
                    float(bank.score[i, j]),
                )
    return pools[0], pools[1], evidence


def fine_search(rgb, n, ids, device):
    if not ids:
        return {}
    winners = cascade.Winners(n, len(ids))
    micro.bank(
        rgb[:n],
        rgb[ids],
        [1.0] * len(ids),
        device,
        winners=winners,
        grids=FINE,
        angles=ANGLES,
        zoom=ZOOM,
        normalizer=chroma.normalize_rgb,
        model_factory=chroma.network,
        weights="chroma.npz",
    )
    return winners.pick(ids, ANGLES, 8)


def filter_scene(pairs):
    """Check competitors against strong near-identity full-frame references."""
    anchors = set()
    displaced = set()
    for p in pairs:
        row = p.get("registration")
        if row is None or not 0.70 <= retrieval.area(row) <= 1.4:
            continue
        overlap = chroma.overlap(row)
        corr = min(row["gray"], row["detail"])
        if overlap >= 0.95 and corr >= 0.97:
            anchors.add(p["b"])
        if overlap < 0.70 and corr < 0.995:
            displaced.add((p["a"], p["b"]))
    return [
        p
        for p in chroma.disambiguate(pairs)
        if p["b"] not in anchors or (p["a"], p["b"]) not in displaced
    ]


def check(rows, paths, covered, source, scores, smooth=None):
    records = []
    for r in rows:
        rank, score = scores.get((r["g"], r["q"]), (None, None))
        records.append(
            {
                **r,
                "descriptor": source,
                "joint_rank": rank,
                "joint_logit": round(score, 5) if score is not None else None,
            }
        )
    if smooth is not None:
        from .soft import eligible

        smooth.extend(r for r in records if eligible(r))
    return micro.check(paths, records, covered)


def gate(checked):
    for r, s in checked:
        rank = r["joint_rank"]
        strong = rank is not None and rank <= 3 and r["joint_logit"] >= -1
        strict = r["descriptor"] in ("chroma", "fine") and not strong
        if strict and (s[28] < 0.97 or s[32] >= 0.15):
            continue
        if not strong and s[26] < 0.82 and s[32] > 0.12:
            continue
        yield r, s


def run(
    paths,
    rgb,
    n,
    ratios,
    device,
    pairs,
    previous,
    ranks,
    *,
    precise=False,
    consensus=False,
    footprint_mode=False,
    shear_mode=False,
):
    proposals = set()
    if precise:
        from . import panel, verifier

        pairs, extra = panel.match(paths, rgb, n, pairs)
        proposals.update(extra)
    kept = filter_scene([p for p in priority.prioritize(paths, pairs) if micro.keep(p)])
    covered = {p["b"] for p in kept}
    pending = [j for j in range(n, len(paths)) if j not in covered]
    for i in range(0, len(pending), 768):
        ids = pending[i : i + 768]
        a, b, scores = windows(rgb, n, ratios, ids, ranks, device)
        proposals.update(a)
        proposals.update(b)
        batch = set(ids)
        prior = [r for r in previous if r["q"] in batch]
        smooth = [] if footprint_mode else None
        checked = check(prior, paths, covered, "tiny", scores, smooth)
        checked.extend(
            check(
                tiny.align(paths, a, n, micro.GRIDS),
                paths,
                covered,
                "micro",
                scores,
                smooth,
            )
        )
        checked.extend(
            check(chroma.align(paths, b, n), paths, covered, "chroma", scores, smooth)
        )
        accepted = [
            p
            for p in micro.rescue(gate(checked))
            if p["review"]["margin"] >= -4 or (p["alignment"]["joint_rank"] or 99) <= 3
        ]
        if precise:
            accepted.extend(list(verifier.recover(checked, accepted)))
        covered.update(p["b"] for p in accepted)
        fine = fine_search(rgb, n, [j for j in ids if j not in covered], device)
        if fine:
            proposals.update(fine)
            rows = tiny.align(paths, fine, n, FINE, zoom=ZOOM, square=True)
            fine_checked = check(rows, paths, covered, "fine", scores, smooth)
            accepted.extend(micro.rescue(gate(fine_checked)))
            if consensus:
                checked.extend(fine_checked)
        if consensus and checked:
            from . import agreement

            values = agreement.logits(paths, checked)
            accepted = agreement.decide(accepted, checked, values)
            if footprint_mode:
                from . import footprint

                accepted = footprint.decide(paths, accepted, checked, values)
        if smooth:
            from . import soft

            accepted.extend(soft.recover(paths, smooth, {p["b"] for p in accepted}))
        if footprint_mode:
            from . import realign

            groups = {"micro": a, "chroma": b, "fine": fine}
            accepted.extend(realign.recover(paths, groups, {p["b"] for p in accepted}))
        if shear_mode:
            from . import shear

            finished = {p["b"] for p in accepted}
            unresolved = [j for j in ids if j not in finished]
            for start in range(0, len(unresolved), 384):
                windows_extra = shear.propose(
                    rgb, n, unresolved[start : start + 384], device
                )
                proposals.update(windows_extra)
                accepted.extend(shear.verify(paths, windows_extra))
        kept.extend(accepted)
    return sorted(
        kept, key=lambda p: bool(p.get("review", {}).get("reason"))
    ), proposals
