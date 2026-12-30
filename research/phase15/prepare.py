"""Another independent panel with no repeated query sources."""

import sys
from pathlib import Path

from research.phase145.prepare import make

if __name__ == "__main__":
    make(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        seed=15017,
        texture=120,
        flowers=180,
        n=2000,
        extra=("p145/test",),
    )
