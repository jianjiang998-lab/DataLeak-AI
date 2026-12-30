"""Optional, local vision encoders. Only fetch pinned weights on explicit request."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from itertools import combinations
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from .audit import MAX_PAIRS, SPLITS

# repo, revision, safetensors filename, expected SHA-256, output dimension
MODELS = {
    "dinov2": (
        "vit_small_patch14_dinov2.lvd142m",
        "4610ca143709d58a633b6397a74412c2c3842454",
        "model.safetensors",
        "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
        384,
    ),
    "clip": (
        "vit_base_patch32_clip_224.openai",
        "a6f597a30f7b82c51704746581f9a4e41421e878",
        "open_clip_model.safetensors",
        "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31",
        512,
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def weights(key, directory, download=False):
    repo, rev, name, digest, _ = MODELS[key]
    path = Path(directory) / (digest + ".safetensors")
    if path.is_file():
        if sha256(path) != digest:
            raise ValueError(f"{key} weight checksum mismatch: {path}")
        return path
    if not download:
        raise ValueError(
            f"Missing {key} weights in {directory}. Use --download once or set --model-dir."
        )
    path.parent.mkdir(exist_ok=True, parents=True)
    url = f"https://huggingface.co/timm/{repo}/resolve/{rev}/{name}"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as src, partial.open("wb") as dest:
            shutil.copyfileobj(src, dest, 1 << 20)
        if sha256(partial) != digest:
            raise ValueError(f"Invalid {key} download. Check the network and retry.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def select_device(torch, device):
    if device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable. Try --device cpu.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Try --device cpu.")
    return device


def encode(
    paths,
    key,
    *,
    model_dir=".models",
    download=False,
    device="auto",
    batch_size=16,
    patch_sink=None,
    dense_sink=None,
):
    """Return unit-normalized image vectors and per-run diagnostics."""
    if not 1 <= batch_size <= 256 or not paths:
        raise ValueError("Need at least one image and a batch size of 1–256.")
    try:
        import timm
        import torch
        from safetensors.torch import load_file
        from timm.models.vision_transformer import checkpoint_filter_fn
        from torchvision import transforms as T
    except ImportError as err:
        raise RuntimeError(
            'Install the vision dependencies with python -m pip install ".[vision]"'
        ) from err
    device = select_device(torch, device)
    checkpoint = weights(key, model_dir, download)
    repo, rev, _, _, dim = MODELS[key]
    options = {"act_layer": "quick_gelu"} if key == "clip" else {}
    start = perf_counter()
    model = timm.create_model(
        repo,
        pretrained=False,
        img_size=224,
        num_classes=dim if key == "clip" else 0,
        **options,
    )
    state = checkpoint_filter_fn(load_file(str(checkpoint)), model)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().to(device)
    cfg = model.pretrained_cfg
    preprocess = T.Compose(
        [
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(cfg["mean"], cfg["std"]),
        ]
    )

    def prepare(path):
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError(f"Image too large: {path}")
            return preprocess(ImageOps.exif_transpose(image).convert("RGB"))

    rows = []
    driver = 0
    if device == "mps":
        torch.mps.synchronize()
    loaded = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([prepare(p) for p in paths[i : i + batch_size]]).to(
                device
            )
            # Copy each completed batch to host before sampling memory or timing.
            if (patch_sink is not None or dense_sink is not None) and key == "dinov2":
                tokens = model.forward_features(batch)
                output = model.forward_head(tokens)
                if dense_sink is not None:
                    dense_sink[i : i + len(batch)] = (
                        tokens[:, model.num_prefix_tokens :]
                        .cpu()
                        .numpy()
                        .reshape(len(batch), 16, 16, dim)
                    )
                if patch_sink is not None:
                    # 16 x 16 DINOv2 spatial tokens. Pool 2 x 2 neighbors, then
                    # remove the image-wide component to compare spatial details.
                    patches = (
                        tokens[:, model.num_prefix_tokens :]
                        .reshape(len(batch), 8, 2, 8, 2, dim)
                        .mean((2, 4))
                    )
                    patches = patches - patches.mean((1, 2), keepdim=True)
                    patches = torch.nn.functional.normalize(patches, dim=-1)
                    patch_sink[i : i + len(batch)] = patches.cpu().numpy()
            else:
                output = model(batch)
            rows.append(output.float().cpu().numpy())
            if device == "mps":
                driver = max(driver, torch.mps.driver_allocated_memory())
    x = np.concatenate(rows)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (
        x.shape != (len(paths), dim)
        or not np.isfinite(norms).all()
        or np.any(norms < 1e-8)
    ):
        raise RuntimeError(f"Invalid output from {key} on {device}")
    x /= norms
    elapsed = perf_counter() - loaded
    meta = {
        "repo": "timm/" + repo,
        "revision": rev,
        "dim": dim,
        "device": device,
        "batch_size": batch_size,
        "images": len(paths),
        "load_s": round(loaded - start, 3),
        "extract_s": round(elapsed, 3),
        "images_s": round(len(paths) / elapsed, 2),
        "max_sampled_driver_mib": round(driver / 2**20, 1) if driver else None,
    }
    del model, batch
    if device == "mps":
        torch.mps.empty_cache()
    return x, meta


def merge(items, base, vectors, thresholds):
    """Union classic evidence with model hits. Two models require consensus."""
    if not vectors or set(vectors) != set(thresholds):
        raise ValueError("Specify a threshold per active encoder.")
    if any(not 0 <= v <= 1 for v in thresholds.values()):
        raise ValueError("Cosine thresholds must be 0–1.")

    def evidence(i, j):
        return {k: float(np.clip(x[i] @ x[j], -1, 1)) for k, x in vectors.items()}

    pairs = {(p["a"], p["b"]): dict(p, scores=evidence(p["a"], p["b"])) for p in base}

    splits = [[i for i, item in enumerate(items) if item.split == s] for s in SPLITS]
    for left, right in combinations([g for g in splits if g], 2):
        for start in range(0, len(left), 128):
            block = left[start : start + 128]
            sims = {
                k: np.clip(x[block] @ x[right].T, -1, 1) for k, x in vectors.items()
            }
            mask = np.logical_and.reduce([v >= thresholds[k] for k, v in sims.items()])
            for r, c in zip(*np.where(mask)):
                i, j = block[r], right[c]
                if (i, j) not in pairs:
                    pairs[i, j] = {
                        "a": i,
                        "b": j,
                        "kind": "embedding",
                        "scores": {k: float(v[r, c]) for k, v in sims.items()},
                    }
                if len(pairs) > MAX_PAIRS:
                    raise ValueError(
                        "Over 5,000 pairs. Increase the similarity thresholds or use a smaller dataset."
                    )
    return sorted(
        pairs.values(), key=lambda p: (p["kind"] != "exact", -min(p["scores"].values()))
    )


def augment(root, items, base, encoder, dino_min, clip_min, cache_dir=None, **options):
    if encoder in (
        "retrieve",
        "efficient",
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
        with tempfile.TemporaryDirectory(prefix="dataleak-") as tmp:
            dense = np.memmap(
                Path(tmp) / "dense.dat",
                mode="w+",
                shape=(len(items), 16, 16, 384),
                dtype=np.float16,
            )
            try:
                if cache_dir is not None:
                    from .cache import scan as cached_scan

                    return cached_scan(
                        root, items, base, dense, encoder, cache_dir, **options
                    )
                if encoder in (
                    "efficient",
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
                    from .budget import scan

                    return scan(root, items, base, dense, variant=encoder, **options)
                return _augment(
                    root, items, base, encoder, dino_min, clip_min, dense, **options
                )
            finally:
                del dense
    return _augment(root, items, base, encoder, dino_min, clip_min, None, **options)


def _augment(root, items, base, encoder, dino_min, clip_min, dense, **options):
    keys = (
        list(MODELS)
        if encoder
        in (
            "both",
            "fusion",
            "local",
            "hybrid",
            "adaptive",
            "adaptive-glue",
            "generalize",
            "generalize-angle",
            "rectify",
            "retrieve",
        )
        else [encoder]
    )
    thresholds = {k: {"dinov2": dino_min, "clip": clip_min}[k] for k in keys}
    if any(not 0 <= v <= 1 for v in thresholds.values()):
        raise ValueError("Cosine thresholds must be 0–1.")
    paths = [Path(root) / s.path for s in items]
    vectors, stats = {}, {}
    if encoder in (
        "local",
        "hybrid",
        "adaptive",
        "adaptive-glue",
        "generalize",
        "generalize-angle",
        "rectify",
        "retrieve",
    ):
        from importlib.util import find_spec

        if find_spec("cv2") is None:
            raise RuntimeError(
                'Install local dependencies with python -m pip install ".[local]"'
            )
        patches = np.empty((len(items), 8, 8, 384), dtype=np.float16)
        options["patch_sink"] = patches
    matcher = None
    if encoder in (
        "adaptive-glue",
        "generalize",
        "generalize-angle",
        "rectify",
        "retrieve",
    ):
        import torch

        from .glue import load_model

        matcher = load_model(
            options["model_dir"], select_device(torch, options["device"])
        )
    if dense is not None:
        from .retrieval import POINTS, K, extract_points

        options["dense_sink"] = dense
        vectors["dense"] = dense
        arrays = {
            k: np.empty((len(paths), K, v[2]), np.float16) for k, v in POINTS.items()
        }
        import torch

        extract_points(
            paths, arrays, select_device(torch, options["device"]), options["model_dir"]
        )
        vectors.update(arrays)
    for k in keys:
        vectors[k], stats[k] = encode(paths, k, **options)
    if encoder in (
        "local",
        "hybrid",
        "adaptive",
        "adaptive-glue",
        "generalize",
        "generalize-angle",
        "rectify",
        "retrieve",
    ):
        from .local import scan_local

        pairs, meta, summary = scan_local(
            items, base, {k: vectors[k] for k in keys}, paths, patches
        )
        settings = {"encoders": stats, "fusion": meta, "local": summary}
        if encoder in (
            "adaptive",
            "adaptive-glue",
            "generalize",
            "generalize-angle",
            "rectify",
            "retrieve",
        ):
            from .adaptive import scan_adaptive

            del patches, options["patch_sink"]
            variant = {"adaptive": "lite", "adaptive-glue": "full"}.get(
                encoder, encoder
            )
            pairs, summary = scan_adaptive(
                items,
                pairs,
                paths,
                vectors,
                stats["dinov2"]["device"],
                variant,
                matcher,
            )
            return pairs, {"encoders": stats, "adaptive": summary}
        if encoder == "hybrid":
            from .geometry import scan_hybrid

            del patches, options["patch_sink"]
            pairs, settings["geometry_branch"] = scan_hybrid(
                items, pairs, paths, vectors, stats["dinov2"]["device"]
            )
        return pairs, settings
    if encoder == "fusion":
        from .fusion import scan

        pairs, meta = scan(items, base, vectors)
        return pairs, {"encoders": stats, "fusion": meta}
    return merge(items, base, vectors, thresholds), {
        "thresholds": thresholds,
        "encoders": stats,
    }
