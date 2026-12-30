"""Compare cold, warm, appended, renamed, changed-gallery and fresh scans."""

import argparse
import json
import shutil
import time
from pathlib import Path

from dataleak.audit import audit
from research.phase45.fit import write_csv


def canonical(data):
    return {(row["a"], row["b"]): row for row in data["pairs"]}


def benchmark(source, work, output, mode="priority"):
    data = work / "input"
    cache = work / "cache"
    data.mkdir(parents=True)
    shutil.copytree(source / "train", data / "train")
    (data / "test").mkdir()
    ordered = sorted((source / "test").glob("*.jpg"))
    for p in ordered[8:]:
        shutil.copy2(p, data / "test" / p.name)
    runs = []

    def scan(label, reuse=True):
        start = time.perf_counter()
        result = audit(data, encoder=mode, cache_dir=cache if reuse else None)
        elapsed = time.perf_counter() - start
        assert not result["skipped"]
        stats = result["settings"].get("cache", {})
        runs.append(
            {
                "task": label,
                "images": len(result["images"]),
                "pairs": len(result["pairs"]),
                "seconds": round(elapsed, 3),
                "new": stats.get("encoded_images", ""),
                "loaded": stats.get("loaded_features", ""),
                "reused": stats.get("reused_queries", ""),
                "computed": stats.get("new_queries", ""),
                "bytes": sum(p.stat().st_size for p in cache.glob("*")),
            }
        )
        print(runs[-1], flush=True)
        (work / (label + ".json")).write_text(
            json.dumps({"pairs": result["pairs"], "settings": result["settings"]})
        )
        return result

    def same(a, b):
        x = canonical(a)
        y = canonical(b)
        assert x.keys() == y.keys(), x.keys() ^ y.keys()
        assert x == y
        assert a["images"] == b["images"]
        assert a.get("previews") == b.get("previews")

    first = scan("cold")
    same(first, scan("warm"))
    for p in ordered[:8]:
        shutil.copy2(p, data / "test" / p.name)
    expanded = scan("append")
    same(expanded, scan("fresh", False))
    (data / "test" / ordered[0].name).rename(data / "test" / "zzz.jpg")
    moved = scan("renamed")

    def identities(result):
        return {
            (
                result["images"][p["a"]]["path"],
                result["images"][p["b"]]["path"].replace("zzz.jpg", ordered[0].name),
                p["kind"],
            )
            for p in result["pairs"]
        }

    assert identities(moved) == identities(expanded)
    src = next((data / "train").glob("*.jpg"))
    shutil.copy2(data / "test" / "zzz.jpg", src)
    changed = scan("gallery_change")
    same(changed, scan("gallery_fresh", False))
    assert any(p["kind"] == "exact" for p in changed["pairs"])
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "benchmark.csv", runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "work", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--mode", default="priority")
    a = p.parse_args()
    benchmark(a.source, a.work, a.output, a.mode)
