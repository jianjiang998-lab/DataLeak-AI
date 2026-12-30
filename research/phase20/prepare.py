"""Tighter tail of the area distribution, with independent source IDs."""

import sys
from pathlib import Path
from unittest.mock import patch

from research.phase145 import prepare

BANDS = {
    "0.10-0.20": (0.001, 0.002),
    "0.20-0.35": (0.002, 0.0035),
    "0.35-0.50": (0.0035, 0.005),
}


def build(work, base):
    with patch.object(prepare, "BANDS", BANDS):
        prepare.make(
            work,
            base,
            seed=20007,
            texture=0,
            flowers=180,
            n=800,
            extra=("p145/test", "p15/test", "p155/test", "p165/test", "p18/panel/test"),
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
