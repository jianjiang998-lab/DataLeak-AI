"""Retain the full candidate list before final ambiguity rejection."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from dataleak import guard
from research.phase21.record import run


def trace():
    before = []
    filter_pairs = guard.filter_pairs

    def observe(files, pairs):
        before.extend(pairs)
        return filter_pairs(files, pairs)

    dest = Path(os.environ["TRACE"]).with_suffix(".before.json")
    if dest.exists():
        raise FileExistsError(dest)
    with patch.object(guard, "filter_pairs", observe):
        run()
    dest.write_text(json.dumps(before, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    trace()
