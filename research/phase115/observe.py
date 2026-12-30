"""Save only the eligible refined alignments before the final verifier."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from dataleak import cli, joint


def run():
    out = Path(os.environ["ALIGNMENTS"])
    if out.exists():
        raise FileExistsError(out)
    checked = []
    method = joint.check

    def collect(*args, **kwargs):
        records = method(*args, **kwargs)
        checked.extend({"row": r, "stats": s} for r, s in records)
        return records

    with patch.object(joint, "check", collect):
        cli.main()
    out.write_text(json.dumps(checked, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    run()
