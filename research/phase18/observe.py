"""Collect the actual candidate union for one gallery and a single query split."""

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from dataleak import budget, cli, joint, tiny


def main():
    out = Path(os.environ["TRACE"])
    if out.exists():
        raise FileExistsError(out)
    proposals = set()

    def track(fn, joint_mode=False):
        def observe(*args, **kwargs):
            result = fn(*args, **kwargs)
            proposals.update(result[1] if joint_mode else result)
            return result

        return observe

    windows = []
    with ExitStack() as stack:
        if "--encoder" in sys.argv and "shear" in sys.argv:
            from dataleak import shear

            propose = shear.propose

            def extra(*a, **kw):
                items = propose(*a, **kw)
                windows.extend((i, j, *v) for (i, j), v in items.items())
                return items

            stack.enter_context(patch.object(shear, "propose", extra))
        with (
            patch.object(budget, "shortlist", track(budget.shortlist)),
            patch.object(tiny, "search", track(tiny.search)),
            patch.object(joint, "run", track(joint.run, True)),
        ):
            cli.main()
    if windows:
        out.with_suffix(".windows.json").write_text(json.dumps(windows))
    out.write_text(json.dumps(sorted(proposals)))


if __name__ == "__main__":
    main()
