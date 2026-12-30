"""Run the unchanged v0.3.5 scanner and cache its outputs for paired analysis."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dataleak.audit import collect, compare
from dataleak.embeddings import encode
from dataleak.local import scan_local


def run(root, out, device):
    out.mkdir(parents=True, exist_ok=False)
    t = perf_counter()
    items, skips = collect(root)
    if skips:
        raise RuntimeError(skips[:3])
    base = compare(items)
    stats = {"classic_s": round(perf_counter() - t, 3)}
    paths = [root / x.path for x in items]
    np.save(out / "paths.npy", [x.path for x in items])
    print("classic", len(items), len(base), stats, flush=True)
    patches = np.empty((len(items), 8, 8, 384), np.float16)
    vectors = {}
    for key in ("dinov2", "clip"):
        vectors[key], stats[key] = encode(
            paths, key, device=device, patch_sink=patches if key == "dinov2" else None
        )
        np.save(out / f"{key}.npy", vectors[key])
        print(key, stats[key], flush=True)
    hits, _, stats["local"] = scan_local(items, base, vectors, paths, patches)
    stats["total_s"] = round(perf_counter() - t, 3)
    (out / "hits.json").write_text(json.dumps(hits))
    (out / "timing.json").write_text(json.dumps(stats, indent=2))
    print("v0.3.5", len(hits), stats["total_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    run(a.root, a.out, a.device)
