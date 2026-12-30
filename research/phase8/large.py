"""Validate warm reuse and newly appended queries against the earlier full scan."""

import argparse
import json
import shutil
import time
from pathlib import Path

from dataleak.audit import audit
from research.phase45.fit import write_csv


def run(source, work, output):
    reference = json.loads((source / "full-scan/findings.json").read_text())
    base = source / "full"
    dataset = work / "images"
    dataset.mkdir(parents=True)
    shutil.copytree(base / "train", dataset / "train")
    (dataset / "test").mkdir()
    ordered = sorted((base / "test").glob("*.jpg"))
    rows = []

    def copy(group):
        for file in group:
            shutil.copy2(file, dataset / "test" / file.name)

    def key(data, p):
        return tuple(data["images"][p[i]]["path"] for i in ("a", "b")) + (
            p["kind"],
            p.get("review", {}).get("reason"),
        )

    def scan(task):
        start = time.perf_counter()
        data = audit(dataset, encoder="priority", cache_dir=work / "cache")
        elapsed = time.perf_counter() - start
        assert not data["skipped"]
        queries = {x["path"] for x in data["images"] if x["split"] == "test"}
        expected = {
            key(reference, p)
            for p in reference["pairs"]
            if reference["images"][p["b"]]["path"] in queries
        }
        actual = {key(data, p) for p in data["pairs"]}
        assert expected == actual, (actual - expected, expected - actual)
        stats = data["settings"]["cache"]
        row = {
            "task": task,
            "images": len(data["images"]),
            "pairs": len(actual),
            "seconds": round(elapsed, 3),
            "new": stats["encoded_images"],
            "loaded": stats["loaded_features"],
            "reused": stats["reused_queries"],
            "computed": stats["new_queries"],
            "bytes": sum(p.stat().st_size for p in (work / "cache").glob("*")),
        }
        print(row, flush=True)
        rows.append(row)
        return data["pairs"]

    copy(ordered[8:72])
    cold = scan("cold")
    assert cold == scan("warm")
    copy(ordered[:8])
    scan("append")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "large.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "work", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.source, args.work, args.output)
