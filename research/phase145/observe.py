"""Trace localization, eligibility and output independently of source identities."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from dataleak import budget, cli, joint, tiny


def run():
    file = Path(os.environ["TRACE"])
    if file.exists():
        raise FileExistsError(file)
    data = {"initial": [], "windows": [], "align": [], "checks": []}
    align, check, short = tiny.align, joint.check, budget.shortlist

    def proposals(*a, **kw):
        pairs = short(*a, **kw)
        data["initial"].extend(sorted(pairs))
        return pairs

    def locate(paths, hypotheses, n, *a, **kw):
        data["windows"].append([(i, j, *v) for (i, j), v in hypotheses.items()])
        rows = align(paths, hypotheses, n, *a, **kw)
        data["align"].append(rows)
        return rows

    def refine(*a, **kw):
        rows = check(*a, **kw)
        data["checks"].extend({"row": r, "stats": s} for r, s in rows)
        return rows

    with (
        patch.object(budget, "shortlist", proposals),
        patch.object(tiny, "align", locate),
        patch.object(joint, "check", refine),
    ):
        cli.main()
    file.write_text(
        json.dumps(
            data, allow_nan=False, default=lambda a: a.tolist(), separators=(",", ":")
        )
    )


if __name__ == "__main__":
    run()
