"""Read-only cross-split image auditing. Scores are evidence, not probabilities."""

from __future__ import annotations

import base64
import hashlib
import io
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.spatial.distance import cdist

from .modes import CACHE_MODES, CROP_MODES, DENSE_MODES, ENCODERS

SPLITS = ("train", "val", "test")
EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
MAX_IMAGES = 10000
MAX_EXACT = 100000
MAX_PAIRS = 5000


@dataclass
class Sample:
    path: str
    split: str
    digest: str
    bits: np.ndarray
    pixels: np.ndarray
    thumb: str
    size: tuple[int, int]


VIEWS = ("similar", "mirror", "rotate_ccw", "rotate_cw", "zoom")


def features(image):
    gray = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float
    )
    tile = Image.fromarray(gray.astype(np.uint8))
    views = np.stack(
        [
            gray,
            gray[:, ::-1],
            np.asarray(tile.rotate(10, resample=Image.Resampling.BICUBIC)),
            np.asarray(tile.rotate(-10, resample=Image.Resampling.BICUBIC)),
            np.asarray(
                tile.crop((2, 2, 30, 30)).resize((32, 32), Image.Resampling.BICUBIC)
            ),
        ]
    )
    low = dctn(views, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(len(VIEWS), 64)[
        :, 1:
    ]
    bits = low > np.median(low, axis=1, keepdims=True)
    flat = (
        views.reshape(len(VIEWS), 16, 2, 16, 2)
        .mean(axis=(2, 4))
        .reshape(len(VIEWS), -1)
    )
    flat -= flat.mean(axis=1, keepdims=True)
    pixels = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)
    return bits, pixels


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path, root, split):
    checksum = file_digest(path)
    with warnings.catch_warnings(), Image.open(path) as original:
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        if original.width * original.height > 40_000_000:
            raise ValueError("Over 40 megapixels")
        image = ImageOps.exif_transpose(original).convert("RGB")
        size = image.size
        bits, pixels = features(image)
        image.thumbnail((220, 220))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=84)
    return Sample(
        path.relative_to(root).as_posix(),
        split,
        checksum,
        bits,
        pixels,
        base64.b64encode(buffer.getvalue()).decode(),
        size,
    )


@dataclass(slots=True)
class ExactSample:
    path: str
    split: str
    digest: str
    size: tuple[int, int]
    thumb: str = ""


def read_exact(path, root, split):
    # Validate image content once. Delay thumbnail generation until a digest matches.
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Over 40 megapixels")
            image.load()
            size = (
                image.size[::-1]
                if image.getexif().get(274) in (5, 6, 7, 8)
                else image.size
            )
    return ExactSample(
        path.relative_to(root).as_posix(), split, file_digest(path), size
    )


def exact_pairs(root, samples, progress=None):
    # Separate split buckets avoid quadratic work on same-split repetitions.
    seen = {}
    pairs = []
    linked = set()
    for j, sample in enumerate(samples):
        group = seen.setdefault(sample.digest, {})
        for split, indices in group.items():
            if split == sample.split:
                continue
            if len(pairs) + len(indices) > MAX_PAIRS:
                raise ValueError(f"Over {MAX_PAIRS:,} matches. Reduce the input size.")
            for i in indices:
                pairs.append(
                    {
                        "a": i,
                        "b": j,
                        "kind": "exact",
                        "side": "left",
                        "distance": 0,
                        "corr": 1.0,
                    }
                )
                linked.update((i, j))
        group.setdefault(sample.split, []).append(j)
        if progress and (j + 1 == len(samples) or j % 1000 == 0):
            progress("compare", j + 1, len(samples))
    del seen
    for i in sorted(linked):
        item = samples[i]
        path = Path(root) / item.path
        if path.is_symlink() or file_digest(path) != item.digest:
            raise ValueError(
                f"Image changed during scan: {item.path}. Run the scan again."
            )
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((220, 220))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=84)
            item.thumb = base64.b64encode(buffer.getvalue()).decode()
    return pairs


def collect(root, limit=None, *, progress=None, exact=False):
    limit = MAX_IMAGES if limit is None else limit
    samples, skipped = [], []
    reader = read_exact if exact else read
    for split in SPLITS:
        folder = root / split
        if not folder.is_dir() or folder.is_symlink():
            continue
        for path in sorted(folder.rglob("*")):
            if (
                path.suffix.lower() not in EXT
                or not path.is_file()
                or path.is_symlink()
            ):
                continue
            if len(samples) >= limit:
                raise ValueError(
                    f"Audit limited to {limit:,} images. Use a smaller subset."
                )
            try:
                samples.append(reader(path, root, split))
            except (
                OSError,
                ValueError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                SyntaxError,
            ) as exc:
                skipped.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "reason": type(exc).__name__,
                    }
                )
            if progress and (len(samples) + len(skipped)) % 100 == 0:
                progress("read", len(samples) + len(skipped), None)
    if len({x.split for x in samples}) < 2:
        raise ValueError(
            "Need readable images in at least two subfolders named train, val or test."
        )
    return samples, skipped


def compare(
    samples, radius=12, min_corr=0.975, mirror=True, geometry=True, *, progress=None
):
    if not (0 <= radius <= 63 and 0 <= min_corr <= 1):
        raise ValueError("Expected radius 0–63 and correlation 0–1")
    matches = {}
    groups = [
        [i for i, s in enumerate(samples) if s.split == split] for split in SPLITS
    ]
    splits = list(combinations([g for g in groups if g], 2))
    total = sum(len(left) * len(right) for left, right in splits)
    done = 0
    for left, right in splits:
        ref = np.stack([samples[j].bits[0] for j in right])
        for start in range(0, len(left), 128):
            block = left[start : start + 128]
            # Also transform the right side for asymmetric zoom and padded rotations.
            views = (
                [0]
                + ([1] if mirror else [])
                + ([2, 3, 4, -2, -3, -4] if geometry else [])
            )
            for view in views:
                query = np.stack([samples[i].bits[max(view, 0)] for i in block])
                gallery = (
                    ref
                    if view >= 0
                    else np.stack([samples[j].bits[-view] for j in right])
                )
                distances = np.rint(cdist(query, gallery, "hamming") * 63).astype(
                    np.uint8
                )
                for r, c in zip(*np.where(distances <= radius)):
                    i, j = block[r], right[c]
                    a, b = samples[i], samples[j]
                    exact = a.digest == b.digest
                    if exact and view:
                        continue
                    corr = float(
                        np.clip(a.pixels[max(view, 0)] @ b.pixels[max(-view, 0)], -1, 1)
                    )
                    if not exact and (corr < min_corr or corr <= 0):
                        continue
                    if (i, j) in matches and matches[i, j]["corr"] >= corr:
                        continue
                    matches[i, j] = {
                        "a": i,
                        "b": j,
                        "kind": "exact" if exact else VIEWS[abs(view)],
                        "side": "right" if view < 0 else "left",
                        "distance": int(distances[r, c]),
                        "corr": corr,
                    }
                    if len(matches) > MAX_PAIRS:
                        raise ValueError(
                            f"Over {MAX_PAIRS:,} matches. Reduce the input size or tighten thresholds."
                        )
            done += len(block) * len(right)
            if progress:
                progress("compare", done, total)
    return sorted(
        matches.values(),
        key=lambda m: (m["kind"] != "exact", -m["corr"], m["distance"]),
    )


def audit(
    root,
    *,
    encoder="classic",
    dino_min=0.98,
    clip_min=0.98,
    device="auto",
    model_dir=".models",
    download=False,
    batch_size=16,
    cache_dir=None,
    progress=None,
    **settings,
):
    if cache_dir is not None and encoder not in CACHE_MODES:
        raise ValueError(
            "--cache-dir supports efficient, tiny, priority, micro, robust, joint, precise, consensus, footprint, shear, native and extended only."
        )
    if progress:
        progress("read", 0, None)
    items, skips = collect(
        Path(root),
        MAX_EXACT if encoder == "exact" else 12000 if encoder in DENSE_MODES else None,
        exact=encoder == "exact",
        progress=progress,
    )
    params = {
        "radius": 12,
        "min_corr": 0.975,
        "mirror": True,
        "geometry": True,
        **settings,
    }
    if progress:
        progress("read", len(items) + len(skips), len(items) + len(skips))
    if encoder == "exact":
        params = {}
        pairs = exact_pairs(root, items, progress)
    else:
        pairs = compare(items, progress=progress, **params)
    if encoder not in ("classic", "exact"):
        from .embeddings import augment

        if encoder not in ENCODERS:
            raise ValueError("Unknown encoder")
        if progress:
            progress("vision", len(items), None)
        pairs, vision = augment(
            root,
            items,
            pairs,
            encoder,
            dino_min,
            clip_min,
            device=device,
            model_dir=model_dir,
            download=download,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        params.update(vision)
    params["encoder"] = encoder
    linked = {p[k] for p in pairs for k in ("a", "b")}
    data = {
        "name": Path(root).resolve().name,
        "settings": params,
        "skipped": skips,
        "pairs": pairs,
        "images": [
            {
                "path": x.path,
                "split": x.split,
                "size": x.size,
                "thumb": x.thumb if i in linked else "",
            }
            for i, x in enumerate(items)
        ],
    }
    if encoder in CROP_MODES:
        from .tiny import previews

        data["previews"] = previews(root, data["images"], pairs)
    return data
