"""Non-mutating observer for v0.9.5 candidate recall during an uncached CLI pass."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from dataleak import budget, cascade, cli, tiny


def main():
    out = Path(os.environ["TRACE"])
    if out.exists():
        raise FileExistsError(out)
    data = {}

    def record(fn, key):
        def wrapper(*args, **kwargs):
            result = fn(*args, **kwargs)
            name = key
            if key == "cascade":
                name = "chroma" if len(args) > 5 and args[5] else "micro"
            data.setdefault(name, []).extend(sorted(result))
            return result

        return wrapper

    with ExitStack() as stack:
        for obj, method, name in [
            (tiny, "search", "tiny"),
            (budget, "shortlist", "shortlist"),
            (cascade, "search", "cascade"),
        ]:
            stack.enter_context(
                patch.object(obj, method, record(getattr(obj, method), name))
            )
        cli.main()
    out.write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
