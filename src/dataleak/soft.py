"""Recover smooth crops using local evidence and source-level competition."""

from . import evidence, footprint, micro, priority


def eligible(r):
    return (
        0.25 < r["contrast"] <= 1.0
        and r["gray"] >= 0.94
        and r["detail"] >= 0.38
        and r["outer"] >= 0.85
    )


def recover(paths, raw, covered, *, strict=False):
    best = {}
    for row in raw:
        if row["q"] in covered or not eligible(row):
            continue
        r, s = micro.adjust(paths, row)
        if s is None:
            continue
        if strict and not s[8] >= 0.18:
            continue
        if s[30] > 3 or s[32] > 0.18 or s[28] < 0.62:
            continue
        a, b = evidence.photo(paths[r["g"]]), evidence.photo(paths[r["q"]])
        f = footprint.measure(a, b, r["quad"])
        if f[1] < 0.25 or f[9] < 0.70 or f[13] > 0.22:
            continue
        score = 0.35 * r["detail"] + 0.3 * s[28] + 0.35 * f[9] - s[32]
        g = r["g"]
        group = best.setdefault(r["q"], {})
        if g not in group or score > group[g][0]:
            group[g] = (float(score), r, s)
    for j, candidates in sorted(best.items()):
        choices = sorted(candidates.values(), key=lambda x: -x[0])
        score, r, s = choices[0]
        if score < 0.53 or (len(choices) > 1 and score - choices[1][0] < 0.12):
            continue
        key = r["g"], j
        review = priority.assess([(key, "tiny", s)])[key]
        review["reason"] = "soft"
        yield {
            "a": r["g"],
            "b": j,
            "kind": "tiny",
            "alignment": {**r, "refined": True, "smooth_score": round(score, 5)},
            "review": review,
        }
