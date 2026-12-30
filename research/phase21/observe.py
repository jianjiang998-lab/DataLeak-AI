"""Collect scanner decisions and window locations without loading any annotations."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from dataleak import budget, cli, joint, micro, realign, shear, tiny


def observe():
    path = Path(os.environ["TRACE"])
    if path.exists():
        raise FileExistsError(path)
    entry = set()
    data = {"banks": {}, "checks": [], "align": []}
    original = tiny.align

    def record(fn, kind):
        def track(*args, **kw):
            result = fn(*args, **kw)
            if kind == "joint":
                entry.update(result[1])
            elif kind == "align":
                data["align"].extend(result)
            elif kind == "checks":
                data["checks"].extend([r for r, s in result])
            else:
                entry.update(result)
                if kind not in ("initial",):
                    data["banks"].setdefault(kind, []).extend(
                        (i, j, *v) for (i, j), v in result.items()
                    )
            return result

        return track

    windows = joint.windows

    def both(*args, **kw):
        result = windows(*args, **kw)
        for name, pairs in zip(("micro", "chroma"), result[:2], strict=True):
            data["banks"].setdefault(name, []).extend(
                (i, j, *v) for (i, j), v in pairs.items()
            )
        return result

    with (
        patch.object(budget, "shortlist", record(budget.shortlist, "initial")),
        patch.object(joint, "run", record(joint.run, "joint")),
        patch.object(joint, "windows", both),
        patch.object(tiny, "search", record(tiny.search, "tiny")),
        patch.object(joint, "fine_search", record(joint.fine_search, "fine")),
        patch.object(tiny, "align", record(original, "align")),
        patch.object(micro, "check", record(micro.check, "checks")),
        patch.object(realign, "retry", record(realign.retry, "align")),
        patch.object(shear, "propose", record(shear.propose, "shear")),
    ):
        cli.main()
    data["entry"] = sorted(entry)
    path.write_text(
        json.dumps(
            data, separators=(",", ":"), allow_nan=False, default=lambda x: x.tolist()
        )
    )


if __name__ == "__main__":
    observe()
