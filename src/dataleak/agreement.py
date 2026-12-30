"""Assess eligible alignments from all window sizes together, after the last pass."""

import json
from functools import lru_cache
from importlib.resources import files

import numpy as np

from . import evidence, priority, verifier


@lru_cache(maxsize=1)
def model():
    return json.loads(files("dataleak").joinpath("agreement.json").read_text())


def logits(paths, checks):
    if not checks:
        return np.empty(0)
    local = evidence.batch(paths, [r for r, s in checks])
    extra = np.asarray(
        [
            [
                np.clip(r.get("joint_logit") if r.get("joint_rank") else -6, -8, 8),
                1 / (r.get("joint_rank") or 64),
                np.log(max(0.001, 1.005 - r["tile"])),
                np.log(max(0.001, 1.005 - s[26])),
                np.log(max(0.001, 1.005 - s[28])),
                np.log1p(s[30]),
                np.log1p(s[32]),
                min(s[35], s[36]),
            ]
            for r, s in checks
        ]
    )
    x = np.column_stack([verifier.logits(checks), extra, local])
    params = model()
    return (
        np.clip((x - params["mean"]) / params["scale"], -6, 6) @ params["weight"]
        + params["bias"]
    )


def decide(pairs, checks, values):
    best = {}
    for (r, s), v in zip(checks, values, strict=True):
        if not np.isfinite(v):
            continue
        group = best.setdefault(r["q"], {})
        if r["g"] not in group or v > group[r["g"]][0]:
            group[r["g"]] = (float(v), r, s)
    kept = []
    seen = set()
    for p in pairs:
        key = p["a"], p["b"]
        item = best.get(key[1], {}).get(key[0])
        if item and p.get("alignment", {}).get("refined"):
            if item[0] < -1:
                continue
            p = {
                **p,
                "alignment": {**p["alignment"], "agreement_logit": round(item[0], 5)},
            }
        kept.append(p)
        seen.add(key[1])
    for j in sorted(best.keys() - seen):
        ordered = sorted(best[j].values(), key=lambda x: -x[0])
        v, r, s = ordered[0]
        if v < 1.5 or (len(ordered) > 1 and v - ordered[1][0] < 1.25):
            continue
        if r["detail"] < 0.60 or s[28] < 0.80:
            continue
        key = r["g"], j
        review = priority.assess([(key, "tiny", s)])[key]
        review["reason"] = "agreement"
        kept.append(
            {
                "a": r["g"],
                "b": j,
                "kind": "tiny",
                "alignment": {**r, "refined": True, "agreement_logit": round(v, 5)},
                "review": review,
            }
        )
    return kept
