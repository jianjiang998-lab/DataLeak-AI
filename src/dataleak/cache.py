"""Opt-in, local retrieval cache. Keys depend on content and the processing profile."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from importlib import metadata, resources
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from . import budget, embeddings
from .audit import MAX_PAIRS, SPLITS


def digest(parts):
    h = hashlib.sha256()
    for b in parts:
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.digest()


def profile(device, batch):
    import cv2
    import PIL
    import torch

    env = [
        device,
        str(batch),
        str(torch.__version__),
        PIL.__version__,
        np.__version__,
        cv2.__version__,
    ]
    for pkg in ("torchvision", "timm", "scipy"):
        env.append(metadata.version(pkg))
    src = resources.files("dataleak")
    return digest(
        [json.dumps(env).encode()]
        + [
            f.read_bytes()
            for f in sorted(src.iterdir(), key=lambda f: f.name)
            if f.name.endswith((".py", ".json", ".npz"))
        ]
    )


@contextmanager
def store(directory, root):
    directory = Path(directory).expanduser().resolve()
    if directory.is_relative_to(Path(root).resolve()):
        raise ValueError("Keep --cache-dir outside the input dataset.")
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = directory / "dataleak-v1.sqlite3"
    if path.is_symlink():
        raise ValueError("Unexpected cache symlink")
    db = None
    try:
        db = sqlite3.connect(path, timeout=30)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute(
            "CREATE TABLE IF NOT EXISTS entries(k BLOB PRIMARY KEY, value BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID"
        )
        db.commit()
        yield db
        db.commit()
    except sqlite3.Error as e:
        raise ValueError(f"Local cache failed: {e}") from e
    finally:
        if db is not None:
            db.close()


def get(db, key):
    record = db.execute(
        "SELECT value,checksum FROM entries WHERE k=?", (key,)
    ).fetchone()
    if record is not None and digest([key, record[0]]) == record[1]:
        return record[0]
    return None


def put(db, key, value):
    db.execute(
        "INSERT OR REPLACE INTO entries VALUES(?,?,?)",
        (key, value, digest([key, value])),
    )


def rebase(p, j):
    row = {**p, "b": j}
    for field in ("registration", "alignment"):
        if field in row:
            row[field] = {**row[field], "q": j}
    return row


def load_vectors(db, namespace, paths, items, ids, vectors, dense, options):
    """Read feature records individually so memory stays bounded on large galleries."""
    missing = {}
    for i in ids:
        key = digest([namespace, b"image", items[i].digest.encode()])
        data = get(db, key)
        if data is not None and len(data) == 384 * 4 + dense[i].nbytes:
            vectors[i] = np.frombuffer(data, dtype="<f4", count=384)
            dense[i] = np.frombuffer(data, dtype="<f2", offset=384 * 4).reshape(
                16, 16, 384
            )
        else:
            missing.setdefault(key, []).append(i)

    class Sink:
        def __setitem__(self, index, batch):
            for key, local in zip(keys[index], batch, strict=True):
                for i in missing[key]:
                    dense[i] = local

    keys = list(missing)
    if not keys:
        return 0
    inputs = [paths[missing[k][0]] for k in keys]
    rows, _ = embeddings.encode(inputs, "dinov2", dense_sink=Sink(), **options)
    for pos, (k, vec) in enumerate(zip(keys, rows, strict=True)):
        vectors[missing[k]] = vec
        blob = (
            vec.astype("<f4", copy=False).tobytes()
            + dense[missing[k][0]].astype("<f2", copy=False).tobytes()
        )
        put(db, k, blob)
        if (pos + 1) % 128 == 0:
            db.commit()
    db.commit()
    return len(keys)


def scan(root, items, base, dense, variant, cache_dir, **options):
    try:
        import cv2  # noqa: F401
        import torch
    except ImportError as e:
        raise RuntimeError(
            'Install dependencies with python -m pip install ".[local]"'
        ) from e
    if not 1 <= options["batch_size"] <= 256:
        raise ValueError("Expected batch size 1–256")
    device = embeddings.select_device(torch, options["device"])
    stamp = profile(device, options["batch_size"])
    paths = [Path(root) / x.path for x in items]
    groups = [[i for i, x in enumerate(items) if x.split == s] for s in SPLITS]
    info = {"variant": variant, "groups": []}
    vectors = np.empty((len(items), 384), np.float32)
    progress = {
        "reused_queries": 0,
        "new_queries": 0,
        "encoded_images": 0,
        "loaded_features": 0,
    }
    results = []
    loaded = set()
    elapsed = 0.0
    with store(cache_dir, root) as db:
        for left, right in combinations([g for g in groups if g], 2):
            n = len(left)
            gallery = digest(
                [stamp, variant.encode(), *[items[i].digest.encode() for i in left]]
            )
            keys = {j: digest([gallery, items[j].digest.encode()]) for j in right}
            cached = {}
            missing = []
            for j in right:
                value = get(db, keys[j])
                if value is None:
                    missing.append(j)
                else:
                    cached[j] = json.loads(value)
            progress["reused_queries"] += len(cached)
            progress["new_queries"] += len(missing)
            if missing:
                ids = left + missing
                need = sorted(set(ids) - loaded)
                start = perf_counter()
                count = load_vectors(
                    db, stamp, paths, items, need, vectors, dense, options
                )
                elapsed += perf_counter() - start
                progress["encoded_images"] += count
                progress["loaded_features"] += len(need) - count
                loaded.update(need)
                idx = {v: k for k, v in enumerate(ids)}
                exact = [
                    {**p, "a": idx[p["a"]], "b": idx[p["b"]]}
                    for p in base
                    if p["kind"] == "exact" and p["a"] in idx and p["b"] in idx
                ]
                arrays = {
                    "global": vectors[ids],
                    "dense": dense if ids == list(range(len(items))) else dense[ids],
                }
                subset = [paths[i] for i in ids]
                ratios = (
                    [items[i].size[0] / items[i].size[1] for i in missing]
                    if variant
                    in (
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
                    )
                    else None
                )
                counts = {}
                hits, _ = budget.group(
                    subset,
                    arrays,
                    n,
                    device,
                    exact,
                    ratios,
                    counts,
                    **budget.verification_options(variant),
                )
                if variant == "priority":
                    from .priority import prioritize

                    hits = prioritize(subset, hits)
                if len(hits) > MAX_PAIRS:
                    raise ValueError("Over 5,000 pairs. Use a smaller subset.")
                for j in missing:
                    cached[j] = {
                        "hits": [],
                        "proposed": counts[idx[j]][0],
                        "pending": counts[idx[j]][1],
                    }
                for hit in hits:
                    cached[ids[hit["b"]]]["hits"].append(rebase(hit, 0))
                for j in missing:
                    put(
                        db,
                        keys[j],
                        json.dumps(
                            cached[j], allow_nan=False, separators=(",", ":")
                        ).encode(),
                    )
                db.commit()
            meta = {
                "gallery": n,
                "queries": len(right),
                "candidates": 0,
                "registered": 0,
                "aligned": 0,
                "embedded": 0,
                "uncertain": 0,
            }
            for j in right:
                entry = cached[j]
                meta["candidates"] += entry["proposed"]
                meta["registered"] += entry["pending"]
                for p in entry["hits"]:
                    meta["aligned"] += int(p["kind"] == "tiny")
                    meta["embedded"] += int(p["kind"] == "embedded")
                    meta["uncertain"] += int(bool(p.get("review", {}).get("reason")))
                    results.append({**rebase(p, j), "a": left[p["a"]]})
                    if len(results) > MAX_PAIRS:
                        raise ValueError("Over 5,000 pairs. Use a smaller subset.")
            info["groups"].append(meta)
    if variant in (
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
        results.sort(key=lambda p: bool(p.get("review", {}).get("reason")))
    repo, rev, _, _, dim = embeddings.MODELS["dinov2"]
    stats = {
        "repo": "timm/" + repo,
        "revision": rev,
        "dim": dim,
        "device": device,
        "batch_size": options["batch_size"],
        "images": len(items),
        "extract_s": round(elapsed, 3),
        "images_s": round(len(loaded) / elapsed, 2) if elapsed else 0.0,
    }
    return results, {"encoders": {"dinov2": stats}, "adaptive": info, "cache": progress}
