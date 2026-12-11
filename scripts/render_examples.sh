#!/usr/bin/env bash
# Renders the example frames into out/ with the CPU backend (static camera,
# debug colors). Takes about 15 s on a 10-core laptop.
#   Usage: bash scripts/render_examples.sh
set -euo pipefail
cd "$(dirname "$0")/.."

common="--r 40 --incl 85 --fov 50 --size 800x450"
uv run bhray render --spin 0    $common --no-disk  --out out/schw_nodisk.png
uv run bhray render --spin 0    $common --r-out 15 --out out/schw_disk.png
uv run bhray render --spin 0.9  $common --r-out 15 --out out/kerr09_disk.png
uv run bhray render --spin 0.99 $common --no-disk  --out out/kerr099_nodisk.png
