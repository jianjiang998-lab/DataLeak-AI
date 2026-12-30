"""Hold the threshold fixed for a second source-disjoint test."""

import sys
from pathlib import Path

from research.phase145.prepare import make

if __name__ == "__main__":
    make(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=16509,
        texture=0,
        flowers=240,
        n=1200,
        extra=("p145/test", "p15/test", "p155/test"),
    )
