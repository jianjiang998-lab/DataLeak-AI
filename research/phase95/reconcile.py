"""Compare individual findings, alignments and queue labels against a v0.9.0 scan."""

import argparse
import json
from pathlib import Path

from research.phase45.fit import write_csv


def inspect(folder):
    data = json.loads((folder / "findings.json").read_text())
    assert data["settings"]["encoder"] == "robust" and not data["skipped"]
    pairs = {(r["a"], r["b"]): r for r in data["pairs"]}
    assert len(pairs) == len(data["pairs"])
    return data, pairs


def check(work, previous, out):
    rows = []
    for label, path in (("v0.9.0", previous / "full90"), ("v0.9.5", work / "full95")):
        data, found = inspect(path)
        if label == "v0.9.0":
            control = found
            images = data["images"]
        assert data["images"] == images
        group = data["settings"]["adaptive"]["groups"][0]
        different = set(found) ^ set(control)
        changed = sum(
            found[key] != control[key] for key in found.keys() & control.keys()
        )
        rows.append(
            {
                "version": label,
                "pairs": len(found),
                "pair_delta": len(different),
                "changed_evidence": changed,
                **group,
            }
        )
        print(rows[-1], flush=True)
    write_csv(out / "equivalence.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(a.work, a.previous, a.out)
