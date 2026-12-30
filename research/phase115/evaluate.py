"""Paired end-to-end measurements with independent screenshot confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np

from dataleak import verifier
from research.phase6.prepare import read
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table

from .verify import score


def run(work, out):
    out.mkdir(parents=True, exist_ok=True)
    metrics = []
    details = []
    tests = [
        ("crop", work / "test", 2000, "joint", "precise"),
        ("new", work / "screens", 1000, "screens11", "screens115"),
        (
            "development",
            work.parent / "p11/screens",
            1000,
            "../p11/screens11",
            "development",
        ),
    ]
    for name, folder, n, old, new in tests:
        rows = read(folder)
        labels = truth(rows, n)
        a = scan(work / old, rows, "joint")
        b = scan(work / new, rows, "precise")
        if name == "crop":
            assert len(rows) == 2480 and len(labels) == 240
            assert not {r["source"] for r in rows[n:]} & {
                r["source"] for r in read(work.parent / "p11/test")
            }
            checks = json.loads((work / "checked.json").read_text())
            z = score(checks, json.loads((work / "model.json").read_text()))
            np.testing.assert_allclose(
                verifier.logits([(c["row"], c["stats"]) for c in checks]),
                z,
                rtol=1e-6,
                atol=1e-6,
            )
        if name == "new":
            assert len(rows) == 1063 and len(labels) == 42
            assert not {r["source"] for r in rows[n:]} & {
                r["source"] for r in read(work.parent / "p11/screens")[1000:]
            }
            warm = work / "screens-warm"
            assert b == scan(warm, rows, "precise")
            cache = json.loads((warm / "findings.json").read_text())["settings"][
                "cache"
            ]
            assert cache["reused_queries"] == 63 and cache["encoded_images"] == 0
        m, d = table(
            name, rows, n, {"joint": set(a), "precise": set(b)}, ["all", "band"]
        )
        for r in d:
            pair = b.get((r["g"], r["q"]), {})
            r["learned"] = int("verifier_logit" in pair.get("alignment", {}))
            r["framed"] = int("worst_tiles" in pair.get("local", {}))
            r["uncertain"] = int(bool(pair.get("review", {}).get("reason")))
        metrics.extend(m)
        details.extend(d)
        print(name, [(x["tp"], x["fp"]) for x in m[:2]])
    write_csv(out / "verified.csv", metrics)
    write_csv(out / "pairs.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/phase115",
    )
    a = p.parse_args()
    run(a.work, a.out)
