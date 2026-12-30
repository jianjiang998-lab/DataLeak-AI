"""Observe candidate sets during a real two-split CLI scan. No ground truth is loaded."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from dataleak import budget, cli, joint, tiny


def main():
    out = Path(os.environ["TRACE"])
    if out.exists():
        raise FileExistsError(out)
    data = {}
    rank = joint.order

    def order(*args, **kwargs):
        for item in rank(*args, **kwargs):
            _, q, g, lists, perm, _score, a, b = item
            data.setdefault("rank", []).append(
                {
                    "q": q,
                    "micro": lists[0].tolist(),
                    "chroma": lists[1].tolist(),
                    "sources": g.tolist(),
                    "order": perm.tolist(),
                    "linear": a.tolist(),
                    "mlp": b.tolist(),
                }
            )
            yield item

    def record(fn, key):
        def wrapped(*args, **kw):
            result = fn(*args, **kw)
            data.setdefault(key, []).extend(sorted(result))
            return result

        return wrapped

    with ExitStack() as context:
        context.enter_context(patch.object(joint, "order", order))
        for obj, attr in (
            (tiny, "search"),
            (budget, "shortlist"),
            (joint, "fine_search"),
        ):
            context.enter_context(
                patch.object(obj, attr, record(getattr(obj, attr), attr))
            )
        cli.main()
    out.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
