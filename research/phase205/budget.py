"""Compare positions per query without pooling different source populations."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def analyze():
    for tag in ("mixed", "extreme"):
        folder = ROOT / "phase18" / tag
        with (folder / "pairs.csv").open() as stream:
            data = list(csv.DictReader(stream))
        with (folder / "stages.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["scope"] == "all"]
        previous = set()
        for row in rows:
            k = int(row["k"])
            key = f"top{k}" if k else "v16"
            found = {
                (r["g"], r["q"]) for r in data if r[key] == "1" and r["truth"] == "1"
            }
            assert len(found) == int(row["tp"])
            entered = int(row["entered"])
            yield {
                "panel": tag,
                "positions": k,
                "extra_candidates": int(row["candidates"]) - int(rows[0]["candidates"]),
                "entered": entered,
                "correct": len(found),
                "wrong": sum(r[key] == "1" and r["truth"] == "0" for r in data),
                "missed_before": int(row["positives"]) - entered,
                "missed_after": entered - len(found),
                "gain_vs_previous": len(found - previous) if k else 0,
                "lost_vs_previous": len(previous - found),
            }
            previous = found


if __name__ == "__main__":
    rows = list(analyze())
    with (ROOT / "phase205/budget.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
