"""Independent replay of a bounded alignment search and a paired end-to-end audit."""

import json
import sys
from pathlib import Path

import cv2
from PIL import Image
from scipy.stats import binomtest

from dataleak import micro, realign, tiles, tiny
from research.phase6.dino import paths
from research.phase6.prepare import read
from research.phase12.evaluate import interval, load
from research.phase45.fit import write_csv
from research.phase65.evaluate import scan, truth
from research.phase85.evaluate import table


def replay(work, n, old, device):
    cv2.setNumThreads(1)
    raw = load(work / "base.json")
    groups = {
        name: {(i, j): v for i, j, *v in batch}
        for name, batch in zip(
            ("micro", "chroma", "fine"), raw["windows"][1:], strict=True
        )
    }
    files = paths(work / "test")
    covered = {j for i, j in old}
    rows = realign.retry(files, groups, covered, budget=12)
    checks = micro.check(files, rows, covered)
    print("replay", len(rows), len(checks), flush=True)
    initial = set(map(tuple, raw["initial"]))
    ratios = []
    for path in files[n:]:
        with Image.open(path) as im:
            ratios.append(im.width / im.height)
    first = tiny.search(tiles.load_images(files), n, ratios, device)
    assert {(i, j) for i, j, *_ in raw["windows"][0]} <= first.keys()
    entry = initial.union(first, *groups.values())
    data = {
        "entry": sorted(entry),
        "checks": checks,
        "windows": sorted(set().union(*groups.values())),
    }
    (work / "replay.json").write_text(
        json.dumps(data, allow_nan=False, default=lambda a: a.tolist())
    )


def evaluate(work, flowers=False, device="mps"):
    tag, n, q = ("flowers", 1200, 480) if flowers else ("pets", 1000, 600)
    out = Path(__file__).resolve().parents[1] / "results/phase16" / tag
    rows = read(work / "test")
    assert len(rows) == n + q and len({r["source"] for r in rows[n:]}) == q
    labels = truth(rows, n)
    assert len(labels) == q // 2
    old = scan(work / "base", rows, "footprint")
    if "--replay" in sys.argv:
        replay(work, n, old, device)
        return
    new = scan(work / "new", rows, "footprint")
    assert new == scan(work / "warm", rows, "footprint")
    cache = load(work / "warm/findings.json")["settings"]["cache"]
    assert cache["encoded_images"] == 0 and cache["reused_queries"] == q
    data = load(work / "replay.json")
    windows = set(map(tuple, data["windows"]))
    entry = set(map(tuple, data["entry"]))
    counts = [
        load(work / d / "findings.json")["settings"]["adaptive"]["groups"][0][
            "candidates"
        ]
        for d in ("base", "new")
    ]
    assert counts[0] == counts[1] == len(entry) and set(new) <= entry
    assert all(new[k] == v for k, v in old.items())
    added = set(new) - set(old)
    assert added <= windows and all(
        new[k]["review"]["reason"] == "realign" for k in added
    )
    assert not {j for i, j in added} & {j for i, j in old}
    methods = {"base": set(old)}
    for limit in (1, 2, 4):
        # At most limit windows per bank. The full scan also caps the total at 12.
        subset = [(r, s) for r, s in data["checks"] if r["bank_rank"] <= limit]
        predicted = {(p["a"], p["b"]) for p in realign.decide(subset)}
        methods[f"rank{limit}"] = set(old) | predicted
    full = {(p["a"], p["b"]) for p in realign.decide(data["checks"])}
    assert full == added
    methods["new"] = set(new)
    metrics, pairs = table(tag, rows, n, methods, ["all", "band", "kind"])
    stats = interval(labels, set(old), set(new), n, q)
    wins = len(added & labels)
    stats.update(
        candidates=len(entry),
        entered=len(entry & labels),
        eligible=len(windows & labels),
        exact_p=binomtest(wins, wins, 0.5).pvalue if wins else 1,
    )
    for r in pairs:
        key = (r["g"], r["q"])
        r.update(entered=int(key in entry), local=int(key in windows))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "verified.csv", metrics)
    write_csv(out / "pairs.csv", pairs)
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        tag,
        stats,
        [
            (r["scope"], r["method"], r["tp"], r["fp"])
            for r in metrics
            if r["method"] in {"base", "new"} or r["scope"] == "all"
        ],
    )


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]),
        "--flowers" in sys.argv,
        "cpu" if "--cpu" in sys.argv else "mps",
    )
