#!/bin/bash
set -euo pipefail
root=$1
device=${2:-mps}
python research/phase4/control.py "$root/images" "$root/base" --device "$device" &
pid=$!
python research/phase4/keypoints.py "$root/images" "$root/kp"
wait "$pid"
python research/phase4/retrieve.py "$root/kp" --base "$root/base" --device "$device"
python research/phase4/match.py "$root/kp" sift
python research/phase4/match.py "$root/kp" lightglue --device "$device" &
pid=$!
python research/phase45/search.py "$root/images" "$root/tiles" --device "$device"
python research/phase45/align.py "$root/tiles"
wait "$pid"
python research/phase45/matrix.py "$root" "$root/tiles"
