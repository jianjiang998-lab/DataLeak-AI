"""Optional learned check for previously rejected, highly ranked alignments."""

import json
from functools import lru_cache
from importlib.resources import files

import numpy as np

from . import priority


@lru_cache(maxsize=1)
def model():
    return json.loads(files("dataleak").joinpath("verifier.json").read_text())


def logits(records):
    if not records:
        return np.empty(0)
    stats = priority.features([s for r, s in records])
    local = np.array(
        [[r[k] for k in ("gray", "detail", "outer", "contrast")] for r, s in records]
    )
    corr = np.log(np.maximum(1.005 - local[:, :3], 0.001))
    x = np.column_stack([stats, corr, np.log1p(local[:, 3])])
    params = model()
    return ((x - params["mean"]) / params["std"]) @ params["weight"] + params["bias"]


def recover(checked, accepted):
    """Keep prior decisions, then admit at most one unambiguous extra per query."""
    covered = {p["b"] for p in accepted}
    pending = [(r, s) for r, s in checked if r["q"] not in covered]
    scores = logits(pending)
    groups = {}
    for (r, s), v in zip(pending, scores, strict=True):
        if not np.isfinite(v):
            continue
        g = r["g"]
        items = groups.setdefault(r["q"], {})
        if g not in items or v > items[g][0]:
            items[g] = (float(v), r, s)
    for j, items in sorted(groups.items()):
        best = sorted(items.values(), key=lambda a: -a[0])
        v, r, s = best[0]
        if v < 0.5 or (len(best) > 1 and v - best[1][0] < 0.85):
            continue
        if r.get("joint_rank") is None or r["joint_rank"] > 3 or r["joint_logit"] < 0:
            continue
        if s[28] < 0.9 or s[32] > 0.24 or s[30] >= 8:
            continue
        key = (r["g"], j)
        review = priority.assess([(key, "tiny", s)])[key]
        review["reason"] = review.get("reason") or "learned"
        yield {
            "a": r["g"],
            "b": j,
            "kind": "tiny",
            "alignment": {**r, "refined": True, "verifier_logit": round(v, 5)},
            "review": review,
        }
