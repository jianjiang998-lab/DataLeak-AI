"""Reconcile staged 10k CLI reports and cached-feature experiments by pair ID."""

import argparse
import csv
import json
from pathlib import Path

from research.phase6.evaluate import summary
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth

from .evaluate import OUT, N


def compare(work, old, out, profiles=None):
    rows = read(old)[:N] + read(work / "test")
    labels = truth(rows, N)
    with (out / "pairs.csv").open() as f:
        records = [r for r in csv.DictReader(f) if r["dataset"] == "test"]
    results = []
    for method, folder, log in profiles or [
        ("priority", "full80", "full80.log"),
        ("micro", "full-scan", "full.log"),
    ]:
        dest = work / folder
        pairs = scan(dest, rows, method)
        expected = {(int(r["g"]), int(r["q"])) for r in records if r[method] == "1"}
        settings = json.loads((dest / "findings.json").read_text())["settings"]
        group = settings["adaptive"]["groups"][0]
        times = (work / log).read_text().splitlines()
        seconds = next(float(line.split()[0]) for line in times if " real " in line)
        results.append(
            {
                **summary("test", method, set(pairs), labels),
                "only_cli": len(pairs.keys() - expected),
                "only_replay": len(expected - pairs.keys()),
                "seconds": seconds,
                **group,
            }
        )
        if set(pairs) != expected:
            print(
                method,
                "only cli",
                sorted(pairs.keys() - expected)[:10],
                "only replay",
                sorted(expected - pairs.keys())[:10],
            )
    write_csv(out / "cli.csv", results)
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    compare(args.work, args.old, args.out)
