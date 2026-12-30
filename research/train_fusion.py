"""Fit on train, select thresholds on dev, and freeze before any held-out evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from dataleak.fusion import NAMES, K, candidates, score, similarities

if __package__:
    from .prepare_fusion import COPIES, GALLERY, SPLITS
    from .vision_benchmark import calibrate, optimize
else:
    from prepare_fusion import COPIES, GALLERY, SPLITS
    from vision_benchmark import calibrate, optimize

# Each tuple denotes the modalities allowed for retrieval and whether to use gaps.
EXPERIMENTS = {
    "no_clip": ((0, 2), True),
    "no_structure": ((0, 1), True),
    "no_gaps": ((0, 1, 2), False),
    "fusion": ((0, 1, 2), True),
}


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def data(root, split):
    with np.load(root / f"{split}.npz", allow_pickle=False) as file:
        d, c, pix, source, labels, edits, classic, paths = (
            file[k]
            for k in (
                "dinov2",
                "clip",
                "pixels",
                "source",
                "label",
                "method",
                "classic",
                "paths",
            )
        )
    n = GALLERY
    truth = source[:n, None] == source[None, n:]
    assert truth.sum() == COPIES and truth.sum(axis=0).max() == 1
    base = np.zeros_like(truth)
    base[tuple(classic.T)] = True
    mats = similarities(d[:n], d[n:], c[:n], c[n:], (pix[:n], pix[n:]))
    return mats, truth, base, source, labels, edits[n:], paths


def retrieve(mats, channels):
    i, j, x = candidates(tuple(mats[k] for k in channels))
    full = np.zeros((len(i), len(NAMES)), np.float32)
    full[:, list(channels) + [k + 3 for k in channels]] = x
    return i, j, full


def train(x, y, channels, gaps):
    cols = list(channels) + ([k + 3 for k in channels] if gaps else [])
    z = x[:, cols].astype(float)
    scaler = StandardScaler().fit(z)
    z = scaler.transform(z)

    def objective(theta):
        w = theta[:-1]
        logits = z @ w + theta[-1]
        residual = expit(logits) - y
        loss = np.logaddexp(0, logits).sum() - logits @ y + 0.5 * (w @ w)
        return loss, np.r_[z.T @ residual + w, residual.sum()]

    result = minimize(
        objective,
        np.zeros(len(cols) + 1),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * len(cols) + [(None, None)],
        options={"maxiter": 500, "ftol": 1e-11},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x[:-1] / scaler.scale_
    return {
        "version": "0.3.0",
        "k": K,
        "features": [NAMES[k] for k in cols],
        "weights": weights.tolist(),
        "bias": float(result.x[-1] - scaler.mean_ @ weights),
        "fit_positives": int(y.sum()),
        "fit_negatives": int((~y).sum()),
    }


def cutoff(values, y, truth, base):
    """Maximize F1 over non-classical candidate scores, including missed positives."""
    ix = np.argsort(-values)
    s = values[ix]
    tp = np.r_[0, np.cumsum(y[ix])] + (truth & base).sum()
    f = 2 * tp / (truth.sum() + base.sum() + np.arange(len(tp)))
    valid = np.r_[True, s[1:] != s[:-1], True]
    idx = np.argmax(np.where(valid, f, -1))
    return float(s[idx - 1]) if idx else 1.0


def subgroups(mats, truth, base, channels):
    """Recompute neighbors at three scales without moving a positive across groups."""
    xs, ys = [], []
    for width in (40, 200, GALLERY):
        blocks = GALLERY // width
        group = np.arange(truth.shape[1]) % blocks
        rows, cols = np.where(truth)
        group[cols] = rows // width
        for k in range(blocks):
            ix = np.ix_(np.arange(width) + k * width, np.where(group == k)[0])
            i, j, x = retrieve([m[ix] for m in mats], channels)
            keep = ~base[ix][i, j]
            xs.append(x[keep])
            ys.append(truth[ix][i, j][keep])
    return np.vstack(xs), np.concatenate(ys)


def fit(root, out):
    models = {}
    for split in ["train", "dev"]:
        mats, truth, base, src, *_ = data(root, split)
        if split == "train":
            train_ids = set(src)
        else:
            assert train_ids.isdisjoint(set(src))
        for name, (channels, gaps) in EXPERIMENTS.items():
            if split == "train":
                x, y = subgroups(mats, truth, base, channels)
                models[name] = train(x, y, channels, gaps)
            else:
                i, j, x = retrieve(mats, channels)
                eligible = ~base[i, j]
                y = truth[i, j][eligible]
                values = score(x[eligible], models[name])
                models[name]["threshold"] = cutoff(values, y, truth, base)
        if split == "dev":
            models["tuned_dino"] = optimize(mats[0], truth, base)
            models["tuned_both"] = calibrate(*mats[:2], truth, base)
    for name, obj in [("models", models), ("fusion", models["fusion"])]:
        (out / f"{name}.json").write_text(
            json.dumps(obj, indent=2) + "\n", encoding="utf-8"
        )
    print("Frozen", models["fusion"], flush=True)


def bootstrap(hit, ref, truth):
    rng = np.random.default_rng(930)
    indices = rng.integers(
        0, truth.shape[1], size=(2000, truth.shape[1]), dtype=np.int32
    )

    def f1(mask):
        tp = (mask & truth).sum(axis=0)[indices].sum(axis=1)
        total = (mask.sum(axis=0) + truth.sum(axis=0))[indices].sum(axis=1)
        return 2 * tp / total

    return np.quantile(f1(hit) - f1(ref), [0.025, 0.975])


def evaluate(root, out):
    # Reading a frozen artifact ensures held-out data cannot influence fitting.
    models = json.loads((out / "models.json").read_text())
    rows, methods, errors, intervals = [], [], [], []
    seen = {"cifar": set(), "stl": set()}
    for split in SPLITS:
        with np.load(root / f"{split}.npz", allow_pickle=False) as file:
            src = set(file["source"])
        track = seen["stl" if split in ("external", "stress") else "cifar"]
        assert track.isdisjoint(src)
        track.update(src)
        if split == "train":
            continue
        mats, truth, base, source, labels, edits, paths = data(root, split)
        d, c, _ = mats
        a, b = models["tuned_both"]
        hits = {
            "classic": base,
            "v02_dino": base | (d >= 0.746),
            "v02_both": base | ((d >= 0.746) & (c >= 0.875)),
            "tuned_dino": base | (d >= models["tuned_dino"]),
            "tuned_both": base | ((d >= a) & (c >= b)),
        }
        ceilings = {}
        for name, (channels, _) in EXPERIMENTS.items():
            i, j, x = retrieve(mats, channels)
            values = score(x, models[name])
            found = base.copy()
            found[i, j] |= values >= models[name]["threshold"]
            hits[name] = found
            ceilings[name] = int(
                (base & truth).sum() + (truth[i, j] & ~base[i, j]).sum()
            )
        for name, found in hits.items():
            tp = int(np.sum(found & truth))
            fp = int(np.sum(found & ~truth))
            pi, pj = np.where(found & ~truth)
            same = int(np.sum(labels[pi] == labels[pj + GALLERY]))
            rows.append(
                {
                    "split": split,
                    "method": name,
                    "tp": tp,
                    "fp": fp,
                    "fn": COPIES - tp,
                    "same_class_fp": same,
                    "precision": round(tp / max(1, tp + fp), 6),
                    "recall": round(tp / COPIES, 6),
                    "f1": round(2 * tp / (COPIES + tp + fp), 6),
                    "reachable": ceilings.get(name, ""),
                }
            )
            found_col = (found & truth).any(axis=0)
            for edit in sorted(set(edits) - {"other"}):
                mask = edits == edit
                methods.append(
                    {
                        "split": split,
                        "method": name,
                        "edit": edit,
                        "total": int(mask.sum()),
                        "tp": int((mask & found_col).sum()),
                    }
                )
            if name == "fusion":
                for r, t in zip(*np.where(found ^ truth), strict=True):
                    errors.append(
                        {
                            "split": split,
                            "error": "miss" if truth[r, t] else "false_positive",
                            "gallery_id": int(source[r]),
                            "query_source": int(source[GALLERY + t]),
                            "edit": edits[t],
                            "gallery_path": paths[r],
                            "query_path": paths[GALLERY + t],
                        }
                    )
        for name in [
            "v02_dino",
            "tuned_dino",
            "tuned_both",
            "no_clip",
            "no_structure",
            "no_gaps",
        ]:
            lo, hi = bootstrap(hits["fusion"], hits[name], truth)
            intervals.append(
                {
                    "split": split,
                    "reference": name,
                    "lower": round(lo, 6),
                    "upper": round(hi, 6),
                }
            )
        print(split, rows[-1], flush=True)
    for name, tab in [
        ("scores", rows),
        ("edits", methods),
        ("errors", errors),
        ("paired_intervals", intervals),
    ]:
        save(out / f"{name}.csv", tab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["fit", "evaluate"])
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.action == "fit":
        args.out.mkdir(parents=True, exist_ok=False)
        fit(args.features, args.out)
    else:
        evaluate(args.features, args.out)


if __name__ == "__main__":
    main()
