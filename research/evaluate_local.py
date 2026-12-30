"""Compare local matching with frozen fusion and report localization IoU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dataleak.local import COARSE_MIN, accepts, propose

LEGACY = ("dev", "test", "external", "stress")
SPLITS = (*LEGACY, "pilot", "fresh")
MODES = ("fusion", "pixel", "relaxed", "local")


def iou(box1, box2):
    x, y, w, h = map(int, box1)
    X, Y, W, H = map(int, box2)
    overlap = max(0, min(x + w, X + W) - max(x, X)) * max(
        0, min(y + h, Y + H) - max(y, Y)
    )
    return overlap / (w * h + W * H - overlap)


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(a, b, truth):
    seed = np.random.default_rng(3553)
    indices = seed.integers(0, truth.shape[1], (2000, truth.shape[1]), dtype=np.int32)

    def f1(hit):
        tp = (hit & truth).sum(0)[indices].sum(1)
        count = (hit.sum(0) + truth.sum(0))[indices].sum(1)
        return 2 * tp / count

    return np.quantile(f1(a) - f1(b), [0.025, 0.975])


def missed_crops(split, d, missed, possible, pairs):
    """Post-hoc failure attribution on the new crops. Never used for ranking."""
    n = len(missed)
    i, j = np.where(missed)
    pix = d["pixels"][:, 0].reshape(-1, 16, 16)
    coarse, _ = propose(pix, i, n + j)
    refined = {(r["a"], r["b"]): r for r in pairs}
    for a, b, score in zip(i, j, coarse, strict=True):
        row = refined.get((a, b))
        if not possible[a, b]:
            stage = "retrieval"
        elif row is None:
            stage = "coarse" if score < COARSE_MIN else "refinement"
        elif row["intensity"] < 0.97:
            stage = "intensity"
        elif row["detail"] < 0.55:
            stage = "detail"
        else:
            stage = "token"
        yield {
            "split": split,
            "source": int(d["source"][a]),
            "edit": d["method"][n + b],
            "stage": stage,
            "coarse": round(float(score), 6) if possible[a, b] else "",
            "iou": (
                round(iou(row["box"], d["boxes"][n + b]), 6)
                if row["side"] == "left"
                else 0
            )
            if row
            else "",
            **{
                key: round(row[key], 6) if row else ""
                for key in ("intensity", "detail", "token")
            },
        }


def evaluate(old, new, cache, out, splits=SPLITS):
    out.mkdir(parents=True, exist_ok=True)
    scores, edits, boxes, times, deltas, failures = [], [], [], [], [], []
    misses = []
    known = {"cifar": set(), "stl": set()}
    with Path(__file__).with_name("results").joinpath("phase3/scores.csv").open() as f:
        ref = {
            r["split"]: (int(r["tp"]), int(r["fp"]))
            for r in csv.DictReader(f)
            if r["method"] == "fusion"
        }
    for split in splits:
        d = np.load(
            (old if split in LEGACY else new) / f"{split}.npz", allow_pickle=False
        )
        seen = known["cifar" if split in ("test", "dev") else "stl"]
        assert seen.isdisjoint(d["source"])
        seen.update(d["source"])
        pool = np.load(cache / f"{split}.npz", allow_pickle=False)
        info = json.loads((cache / f"{split}.json").read_text())
        base = pool["base"]
        n = len(base)
        source = d["source"]
        truth = source[:n, None] == source[None, n:]
        kinds = d["method"][n:]
        possible = base.copy()
        possible[pool["i"], pool["j"]] = True
        pairs = info.pop("matches")
        times.append(dict(**info, refined=len(pairs)))
        tp0 = int((base & truth).sum())
        fp0 = int((base & ~truth).sum())
        if split in ref:
            assert ref[split] == (tp0, fp0)
        for mode in MODES:
            hit = base.copy()
            if mode != "fusion":
                for row in pairs:
                    if accepts(row, mode):
                        hit[row["a"], row["b"]] = True
            tp, fp = int((hit & truth).sum()), int((hit & ~truth).sum())
            count = int(truth.sum())
            scores.append(
                {
                    "split": split,
                    "method": mode,
                    "positive": count,
                    "tp": tp,
                    "fp": fp,
                    "fn": count - tp,
                    "precision": round(tp / (tp + fp), 6),
                    "recall": round(tp / count, 6),
                    "f1": round(2 * tp / (tp + fp + count), 6),
                    "added_tp": tp - tp0,
                    "added_fp": fp - fp0,
                }
            )
            if mode != "local":
                continue
            if split not in LEGACY:
                misses.extend(missed_crops(split, d, truth & ~hit, possible, pairs))
            lo, hi = paired_interval(hit, base, truth)
            deltas.append({"split": split, "low": round(lo, 6), "high": round(hi, 6)})
            for name in sorted(set(kinds) - {"other"}):
                positive = truth & (kinds == name)[None, :]
                edits.append(
                    {
                        "split": split,
                        "edit": name,
                        "total": int(positive.sum()),
                        "baseline": int((positive & base).sum()),
                        "reachable": int((possible & positive).sum()),
                        "local": int((positive & hit).sum()),
                    }
                )
            for row in pairs:
                if not accepts(row):
                    continue
                i, j = row["a"], row["b"]
                same = bool(truth[i, j])
                overlap = ""
                if same and split not in LEGACY:
                    overlap = (
                        round(iou(row["box"], d["boxes"][n + j]), 6)
                        if row["side"] == "left"
                        else 0
                    )
                boxes.append(
                    {
                        "split": split,
                        "gallery": i,
                        "query": j,
                        "same": int(same),
                        "edit": kinds[j],
                        "iou": overlap,
                        "side": row["side"],
                        "mirror": int(row["mirror"]),
                        "xywh": " ".join(map(str, row["box"])),
                        "intensity": round(row["intensity"], 6),
                        "detail": round(row["detail"], 6),
                        "token": round(row["token"], 6),
                    }
                )
            for i, j in zip(*np.where(hit ^ truth), strict=True):
                failures.append(
                    {
                        "split": split,
                        "source_a": int(source[i]),
                        "source_b": int(source[n + j]),
                        "edit": kinds[j],
                        "reason": (
                            "retrieval" if not possible[i, j] else "verification"
                        )
                        if truth[i, j]
                        else ("legacy_fp" if base[i, j] else "local_fp"),
                    }
                )
        print(split, scores[-1], flush=True)
    if misses:
        save(out / "misses.csv", misses)
    for file, tab in [
        ("scores", scores),
        ("edits", edits),
        ("alignment", boxes),
        ("timing", times),
        ("paired_deltas", deltas),
        ("errors", failures),
    ]:
        save(out / f"{file}.csv", tab)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("old", "new", "cache", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    evaluate(a.old, a.new, a.cache, a.out)
