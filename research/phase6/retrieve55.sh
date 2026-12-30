#!/bin/bash
# Pass the experiment root and the unpacked v0.5.5 directory.
set -eu
run=$1
cd "$2"
export PYTHONPATH="$PWD/src"
mkdir -p "$run/base"
cp "$run/global.npy" "$run/base/dinov2.npy"
cp "$run/kp/paths.npy" "$run/base/paths.npy"
python research/phase45/search.py "$run/images" "$run/tiles" --device mps
python research/phase4/retrieve.py "$run/kp" --base "$run/base" --device mps
