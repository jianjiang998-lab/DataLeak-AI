"""Observe recovery, including rejected alternatives, without reading the truth file."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataleak import cli, native


def run():
    path = Path(os.environ["TRACE"])
    if path.exists():
        raise FileExistsError(path)
    first, locate, measure = native.recover, native.locate, native.measure
    data = {"entry": [], "records": []}
    found = []

    def start(files, proposed, existing, device, **options):
        data["entry"].extend(sorted(proposed))
        hits = first(files, proposed, existing, device, **options)
        if "supplement" in options:
            data["extra"] = sorted(set(proposed) - set(data["entry"]))
        return hits

    def search(*args, **kwargs):
        windows = locate(*args, **kwargs)
        found.extend(windows)
        return windows

    def score(*args, **kw):
        items = measure(*args, **kw)
        data["records"].extend(items)
        return items

    with (
        patch.object(native, "recover", start),
        patch.object(native, "locate", search),
        patch.object(native, "measure", score),
    ):
        cli.main()
    path.write_text(
        json.dumps(
            data, default=lambda a: a.tolist(), allow_nan=False, separators=(",", ":")
        )
    )
    np.savez(
        path.with_suffix(".npz"),
        pairs=np.asarray([(i, j) for i, j, v in found]),
        values=np.asarray([v for i, j, v in found]),
    )


if __name__ == "__main__":
    run()
