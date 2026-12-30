"""Independent negative-heavy stress panel."""

import sys
from pathlib import Path

from research.phase11.prepare import prepare

if __name__ == "__main__":
    prepare(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=12006,
        positive=156,
        absent=144,
        extra=(
            "p11/test",
            "p115/test",
        ),
        gallery=3000,
    )
