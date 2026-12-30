#!/bin/bash
set -eu
group=$1
export PYTHONPATH="$2/src"
bash research/phase5/extract.sh "$group" mps
python -m research.phase5.angles "$group"
python -m research.phase55.match "$group"
