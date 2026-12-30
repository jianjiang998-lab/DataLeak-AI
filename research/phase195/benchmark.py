"""Count actual file opens and compare row-for-row with the released alignment code."""

import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from dataleak import tiny as current
from research.phase6.dino import paths
from research.phase6.prepare import read


def run(base, old, new):
    spec = importlib.util.spec_from_file_location("dataleak.control", old)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    tiny = current
    if len(sys.argv) > 4:
        opt = importlib.util.spec_from_file_location("dataleak.grouped", sys.argv[4])
        tiny = importlib.util.module_from_spec(opt)
        opt.loader.exec_module(tiny)
    folder = base / "p17/test"
    rows = read(folder)
    files = paths(folder)
    sources = [i for i, r in enumerate(rows[:2000]) if r["source"].startswith("uhdm_")][
        :12
    ]
    qs = [i for i in range(2000, len(rows)) if rows[i]["band"] == "screens"][:8]
    pairs = {(i, j): ((i + j) % 1000, 0, 0.7) for i in sources for j in qs}
    measurements = []
    original = Image.open
    setting = "large"
    n = 2000

    def bench(fn, label, pool):
        calls = Counter()

        def count(path, *args, **kw):
            calls[path] += 1
            return original(path, *args, **kw)

        start = time.perf_counter()
        with patch.object(Image, "open", count):
            output = fn(files, pool, n)
        item = {
            "group": setting,
            "pairs": len(pool),
            "mode": label,
            "opens": sum(calls.values()),
            "seconds": round(time.perf_counter() - start, 4),
            "alignments": len(output),
        }
        print(item, flush=True)
        measurements.append(item)
        return output

    for a, b in [(control, tiny), (tiny, control)]:
        x, y = [
            bench(m.align, "before" if m is control else "after", pairs) for m in (a, b)
        ]
        assert x == y
    setting = "trace"
    folder = base / "p165"
    files = paths(folder / "test")
    n = 1200
    small = json.loads((folder / "base.json").read_text())["windows"][0]
    pairs = {(i, j): v for i, j, *v in small}
    x, y = [
        bench(m.align, "before" if m is control else "after", pairs)
        for m in (control, tiny)
    ]
    assert x == y and len(x) > 0
    new.write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))
