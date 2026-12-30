"""Local descriptor banks for offline image retrieval. No weights fetched during scans."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .embeddings import sha256

POINTS = {
    "superpoint": (
        "checkpoints/superpoint_v1.pth",
        "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
        256,
    ),
    "disk": (
        "depth-save.safetensors",
        "1cbf1c0b991f9363e6973e0e68e01eefcdbe0b4cdf93e03f704bd278419c2087",
        128,
    ),
}
K = 48


def load_points(name, model_dir, device):
    import torch

    home = Path(model_dir).resolve() / "points"
    file, digest, _ = POINTS[name]
    path = home / file
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing or invalid {name} weights. See research/PHASE6.md")
    if name == "superpoint":
        from lightglue import SuperPoint

        old = torch.hub.get_dir()
        try:
            torch.hub.set_dir(str(home))
            net = SuperPoint()
        finally:
            torch.hub.set_dir(old)
    else:
        from kornia.feature import DISK
        from safetensors.torch import load_file

        net = DISK()
        net.load_state_dict(load_file(str(path)))
    return net.eval().to(device)


def batch_points(net, name, x):
    """Keep a fixed, padded descriptor bank even on blank images."""
    import torch
    from torch.nn import functional as F

    if name == "superpoint":
        from lightglue.superpoint import sample_descriptors, simple_nms

        x = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
            1, keepdim=True
        )
        for i in range(1, 5):
            x = net.relu(getattr(net, f"conv{i}a")(x))
            x = net.relu(getattr(net, f"conv{i}b")(x))
            if i < 4:
                x = net.pool(x)
        logits = net.convPb(net.relu(net.convPa(x)))
        scores = F.pixel_shuffle(logits.softmax(1)[:, :64], 8)[:, 0]
        scores = simple_nms(scores, net.conf.nms_radius)
        desc = F.normalize(net.convDb(net.relu(net.convDa(x))), dim=1)
        threshold = net.conf.detection_threshold
    else:
        logits, desc = net.heatmap_and_dense_descriptors(x)
        scores = logits[:, 0]
        scores = torch.where(
            scores == F.max_pool2d(logits, 5, 1, 2)[:, 0], scores, -1.0
        )
        threshold = 0.0
    scores[:, :4] = -1
    scores[:, -4:] = -1
    scores[:, :, :4] = -1
    scores[:, :, -4:] = -1
    values, idx = scores.flatten(1).topk(K, dim=1)
    width = scores.shape[-1]
    if name == "superpoint":
        xy = torch.stack((idx % width, idx // width), dim=-1).float()
        out = sample_descriptors(xy, desc, 8).transpose(1, 2)
    else:
        out = (
            desc.flatten(2)
            .transpose(1, 2)
            .gather(1, idx[:, :, None].expand(-1, -1, desc.shape[1]))
        )
    return F.normalize(out, dim=-1) * (values > threshold)[:, :, None]


def extract_points(
    paths, outputs, device, model_dir=".models", batch=16, progress=None
):
    import torch

    def read(path):
        with Image.open(path) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("Image too large")
            return np.asarray(
                ImageOps.exif_transpose(im)
                .convert("RGB")
                .resize((160, 160), Image.Resampling.BILINEAR)
            )

    networks = {k: load_points(k, model_dir, device) for k in outputs}
    with ThreadPoolExecutor(3) as pool, torch.inference_mode():
        for i in range(0, len(paths), batch):
            rgb = np.stack(list(pool.map(read, paths[i : i + batch])))
            x = torch.from_numpy(rgb).to(device).movedim(3, 1).float() / 255.0
            for name, net in networks.items():
                y = batch_points(net, name, x)
                outputs[name][i : i + len(x)] = y.cpu().numpy()
            if progress:
                progress(i + len(x))


def local_model(device):
    from importlib.resources import files

    import torch
    from torch import nn

    net = nn.Sequential(nn.Linear(384, 160), nn.GELU(), nn.Linear(160, 64))
    with (
        files("dataleak").joinpath("local_descriptor.npz").open("rb") as f,
        np.load(f, allow_pickle=False) as z,
    ):
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
        mean = torch.from_numpy(z["mean"]).to(device)
        scale = torch.from_numpy(z["scale"]).to(device)
    net = net.eval().to(device)

    def apply(x):
        return net(((x - mean) / scale).clamp(-5, 5))

    return apply


def banks(dense, n, device, learned):
    """Build gallery patch banks and 16 query probes per image."""
    import torch
    from torch.nn.functional import normalize

    fn = local_model(device) if learned else None
    count, width = (256, 64) if learned else (64, 384)
    a = np.empty((n, count, width), np.float16)
    b = np.empty((len(dense) - n, 16, width), np.float16)
    with torch.inference_mode():
        for query, target, values in ((False, a, dense[:n]), (True, b, dense[n:])):
            for j in range(0, len(target), 64):
                x = torch.from_numpy(np.array(values[j : j + 64], dtype=np.float32)).to(
                    device
                )
                if learned:
                    if query:
                        x = x[:, 2:14:3, 2:14:3]
                    z = fn(x)
                else:
                    size = 4 if query else 8
                    span = 16 // size
                    z = x.reshape(len(x), size, span, size, span, 384).mean((2, 4))
                out = normalize(z.flatten(1, 2), dim=-1)
                target[j : j + len(x)] = out.cpu().numpy()
    return a, b


def vote(gallery, queries, device):
    """Mean maximum cosine over valid query probes. Bound temporary products."""
    import torch

    if not len(gallery) or not len(queries):
        raise ValueError("Need gallery and queries")
    dtype = torch.float32 if device == "cpu" else torch.float16
    step = 128 if gallery.shape[1] <= 64 else 64
    result = np.empty((len(gallery), len(queries)), np.float32)
    with torch.inference_mode():
        q = torch.as_tensor(np.array(queries), device=device, dtype=dtype)
        valid = (q.abs().sum(-1) > 0).float().sum(-1).clamp_min(1)
        flat = q.flatten(0, 1)
        for i in range(0, len(gallery), step):
            block = torch.as_tensor(
                np.array(gallery[i : i + step]), device=device, dtype=dtype
            )
            scores = []
            for sub in flat.split(1024):
                products = sub @ block.flatten(0, 1).T
                scores.append(products.view(len(sub), len(block), -1).amax(-1))
            sim = (
                torch.cat(scores).reshape(len(q), q.shape[1], -1).float().sum(1)
                / valid[:, None]
            )
            result[i : i + len(block)] = sim.T.cpu().numpy()
    return result


def top(scores, k):
    k = min(len(scores), k)
    ids = np.argpartition(-scores, k - 1, axis=0)[:k]
    values = np.take_along_axis(scores, ids, axis=0)
    order = np.argsort(-values, axis=0, kind="stable")
    return np.take_along_axis(ids, order, axis=0).T.copy()


def channels(arrays, n, device):
    """Yield one score matrix at a time. All inputs are label-free."""
    vectors = arrays["global"]
    yield "global", vectors[:n] @ vectors[n:].T
    for name in ("patch", "trained"):
        a, b = banks(arrays["dense"], n, device, name == "trained")
        yield name, vote(a, b, device)
        del a, b
    for name in POINTS:
        x = arrays[name]
        yield name, vote(x[:n], x[n:, :16], device)


def fusion(ranks, size=8, omit=()):
    """Weighted reciprocal rank fusion. Reserve one place each for global and RGB retrieval."""
    weights = {
        "patch": 1.0,
        "global": 0.46,
        "trained": 0.52,
        "superpoint": 0.20,
        "disk": 0.16,
        "tile": 0.88,
    }
    result = []
    for q in range(len(ranks["patch"])):
        tally = {}
        for name, weight in weights.items():
            if name in omit:
                continue
            for j, i in enumerate(ranks[name][q, :32]):
                tally[int(i)] = tally.get(int(i), 0.0) + weight / (2 + j)
        seeds = [
            int(ranks[k][q, 0]) for k in ("tile", "patch", "global") if k not in omit
        ]
        order = sorted(tally, key=lambda k: (-tally[k], k))
        result.append(list(dict.fromkeys(seeds + order))[:size])
    return np.asarray(result, int)


def pools(ranks, shortlist, n):
    rank = fusion(ranks)
    original = {(int(i), n + j) for j, gs in enumerate(ranks["tile"]) for i in gs[:4]}
    original.update((int(i), int(j)) for i, j, *_ in shortlist)
    extra = {(int(i), n + j) for j, gs in enumerate(rank) for i in gs}
    return original, extra


def register(paths, pairs, n, progress=None):
    """Cache query descriptors and process one gallery image per worker."""
    from collections import defaultdict

    import cv2

    from . import rectify

    by_image = defaultdict(list)
    queries = set()
    for i, j in sorted(pairs):
        by_image[i].append(j)
        queries.add(j)
    params = rectify.model()

    def one(i):
        with Image.open(paths[i]) as im:
            return rectify.describe(ImageOps.exif_transpose(im), 768 if i < n else 384)

    def verify(i):
        results = []
        a = one(i)
        for j in by_image[i]:
            b = cache[j]
            ij, features = rectify.candidates(a, b)
            for ref in (True, False):
                found = rectify.verify(a, b, params, ij, features, ref)
                if found:
                    row = max(found, key=lambda x: x["detail"])
                    results.append({"g": int(i), "q": int(j), "reference": ref, **row})
                    break
        return results

    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(3) as pool:
            qs = sorted(queries)
            cache = dict(zip(qs, pool.map(one, qs), strict=True))
            hits = []
            for j, rows in enumerate(pool.map(verify, sorted(by_image))):
                hits.extend(rows)
                if progress and j % 500 == 0:
                    progress(j, len(by_image))
            return hits
    finally:
        cv2.setNumThreads(prev)


def area(row):
    """Projected query footprint as a fraction of the gallery rectangle."""
    x, y = np.asarray(row["quad"]).T
    return float(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) * 0.5)


def trusted(row):
    # Large projected footprints often correspond to adjacent frames of the same scene.
    if area(row) >= 0.30:
        return row["gray"] >= 0.90 and row["detail"] >= 0.90
    return row["gray"] >= 0.74 and row["detail"] >= 0.43


def select(previous, verified, compete=True):
    """Preserve exact matches, allow multiple sources and reject weak near-scene hits."""
    good = {(r["g"], r["q"]): r for r in verified if trusted(r)}
    seen = {(r["g"], r["q"]) for r in verified}
    # Only compare near-full views if the query has a near-identical registered source.
    # A strict top-one rule would lose genuine matches to several gallery images.
    if compete:
        strong = {
            r["q"]
            for r in good.values()
            if 0.80 <= area(r) <= 1.20 and min(r["gray"], r["detail"]) >= 0.985
        }
        good = {
            key: r
            for key, r in good.items()
            if r["q"] not in strong
            or area(r) < 0.30
            or min(r["gray"], r["detail"]) >= 0.965
        }
    result = []
    for p in previous:
        key = p["a"], p["b"]
        if p["kind"] == "exact" or (
            key not in seen
            and (p["kind"] == "angle" or p.get("adaptive", {}).get("score", 0) >= 0.80)
        ):
            good.pop(key, None)
            result.append(p)
    for (i, j), row in sorted(good.items()):
        result.append({"a": i, "b": j, "kind": "rectified", "registration": row})
    return result
