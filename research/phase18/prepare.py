"""New source-disjoint evaluation with hard absent-source controls."""

import sys
from pathlib import Path

from research.phase145.prepare import make

if __name__ == "__main__":
    make(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=18009,
        texture=24,
        flowers=264,
        n=1000,
        extra=("p145/test", "p15/test", "p155/test", "p165/test"),
    )
