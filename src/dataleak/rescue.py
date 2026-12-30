"""Rescue candidates outside the original shortlist by dense thumbnail matching."""

import numpy as np

from . import native

VIEWS = [(a, s) for a in (-30, -13, 13, 30) for s in (-0.14, 0.14)]


def templates(rgb):
    import cv2

    out = []
    c = np.full(2, (len(rgb) - 1) * 0.5)
    for a, s in VIEWS:
        m = native.rotation(a, s) * (1.22 / native.ZOOM)
        mat = np.column_stack((m, c - m @ c))
        v = cv2.warpAffine(rgb, mat, rgb.shape[:2], borderMode=cv2.BORDER_REFLECT_101)
        out.append(cv2.resize(v, (6, 6), interpolation=cv2.INTER_AREA))
    return out


def score(rgb, n, ids, device):
    """Search every 6x6 window with bounded gallery and query batches."""
    import torch

    with torch.inference_mode():
        return _score(rgb, n, ids, device)


def _score(rgb, n, ids, device):
    import torch

    dtype = torch.float32 if device == "cpu" else torch.float16

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    q = (
        native.vectors(
            tensor(np.asarray([templates(rgb[j]) for j in ids]).reshape(-1, 6, 6, 3)),
            True,
            6,
        )
        .flatten(0, 1)
        .to(dtype)
    )
    scores = []
    for start in range(0, n, 4):
        images = rgb[start : min(n, start + 4)]
        bank = native.vectors(tensor(images), side=6).to(dtype).flatten(0, 1).T
        top = []
        for view in q.split(128):
            sim = (view @ bank).view(len(view), len(images), -1)
            top.append(sim.amax(-1))
            del sim
        scores.append(
            torch.cat(top)
            .reshape(len(ids), len(VIEWS), -1)
            .amax(1)
            .cpu()
            .float()
            .numpy()
        )
        del bank

    return np.column_stack(scores)


def select(scores, ids, entry, count):
    extra = []
    for j, row in zip(ids, scores, strict=True):
        if count <= 0:
            break
        kept = 0
        for index in np.argsort(-row, kind="stable"):
            key = (int(index), int(j))
            if key not in entry and np.isfinite(row[index]):
                extra.append(key)
                kept += 1
                if kept == count:
                    break
    return extra


def expand(files, rgb, n, device, proposed, ids, records):
    """Score new positions against competitors from both passes."""
    added = set(select(score(rgb, n, ids, device), ids, proposed, 5))
    if not added:
        return [], added
    found = native.locate(files, added, device)
    rows = native.candidates(files, found, limit=5, starts=4)
    extra = native.measure(files, rows)
    active = set(ids)
    combined = [r for r in records if r[0]["q"] in active] + extra
    hits = [p for p in native.decide(combined) if (p["a"], p["b"]) in added]
    for p in hits:
        p["alignment"]["supplemental"] = True
    return hits, added
