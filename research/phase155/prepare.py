"""Another independent panel with no repeated query sources."""

import sys
from pathlib import Path

from research.phase145.prepare import make

if __name__ == "__main__":
    make(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=15509,
        texture=72,
        flowers=288,
        n=1200,
        extra=(
            "p145/test",
            "p15/test",
        ),
    )
