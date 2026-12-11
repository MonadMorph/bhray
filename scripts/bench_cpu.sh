#!/usr/bin/env bash
# The CPU benchmark on a whole 48-core CPU node, for the GPU-CPU comparison.
#   bash scripts/bench_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=48
lscpu | grep -E "Model name|^CPU\(s\)"
uv run --frozen bhray bench --backend cpu --spin 0.9 --r 30 --incl 80 --fov 45 --size 1920x1080 --r-out 25 --repeat 2 \
    | tee results/speedup_and_accuracy/bench_cpu_48threads.txt
