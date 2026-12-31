"""Compare the frozen native control with the opt-in second verification pass."""

import sys
from pathlib import Path

from research.phase12.evaluate import load
from research.phase21.evaluate import positions
from research.phase21.prepare import BANDS
from research.phase45.fit import write_csv
from research.phase65.evaluate import read, scan, truth

OUT = Path(__file__).resolve().parents[1] / "results/phase28"


def compare(work):
    rows = read(work / "test")
    gallery = 800
    labels = truth(rows, gallery)
    assert len(rows) == 1040 and len(labels) == 120
    assert len({r["source"] for r in rows[gallery:]}) == 240
    for row in rows[gallery:]:
        lo, hi = BANDS[row["band"]]
        assert lo <= float(row["area"]) < hi
    geometry = load(work / "geometry.json")
    results = []
    details = []
    for folder, mode in [("base", "native"), ("new", "extended")]:
        hits = scan(work / folder, rows, mode)
        trace = load(work / f"{folder}.json")
        entry = set(map(tuple, trace["entry"]))
        extra = set(map(tuple, trace["extra"]))
        candidates = entry | extra
        assert not entry & extra and hits.keys() <= candidates
        metadata = load(work / folder / "findings.json")["settings"]["adaptive"]
        assert metadata["groups"][0]["candidates"] == len(candidates)
        if mode == "native":
            reference, first, original = hits, entry, extra
        else:
            assert entry == first and original <= extra
            assert all(hits[k] == v for k, v in reference.items())
            for key in hits.keys() - reference.keys():
                assert key in extra - original and hits[key]["alignment"]["extended"]
            assert hits == scan(work / "warm", rows, mode)
            cache = load(work / "warm/findings.json")["settings"]["cache"]
            assert cache["reused_queries"] == 240 and cache["encoded_images"] == 0
        distances = positions(rows, labels, geometry, hits)
        correct = {k for k, v in distances.items() if v <= 0.10}
        for band in ("all", *BANDS):

            def within(pair, band=band):
                return band == "all" or rows[pair[1]]["band"] == band

            scope = {k for k in labels if within(k)}
            false = {k for k in hits.keys() - labels if within(k)}
            results.append(
                {
                    "mode": mode,
                    "band": band,
                    "positive": len(scope),
                    "candidates": sum(map(within, candidates)),
                    "recalled": len(scope & candidates),
                    "source": len(scope & hits.keys()),
                    "located": len(scope & correct),
                    "wrong_source": len(false),
                    "misplaced": len(scope & (distances.keys() - correct)),
                    "absent_fp": len({j for i, j in false} - {j for i, j in labels}),
                }
            )
        for key in sorted(labels | hits.keys()):
            details.append(
                {
                    "mode": mode,
                    "gallery": key[0],
                    "query": key[1],
                    "band": rows[key[1]]["band"],
                    "truth": int(key in labels),
                    "entered": int(key in candidates),
                    "hit": int(key in hits),
                    "error": distances.get(key, ""),
                }
            )
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT / "holdout.csv", results)
    write_csv(OUT / "pairs.csv", details)
    for row in results:
        print(row)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
