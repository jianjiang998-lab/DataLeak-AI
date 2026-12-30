"""Independent negative-heavy stress panel."""

import sys
from pathlib import Path

from research.phase11.prepare import prepare

if __name__ == "__main__":
    prepare(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=11506,
        positive=120,
        absent=120,
        extra=("p11/test",),
        gallery=2000,
    )
