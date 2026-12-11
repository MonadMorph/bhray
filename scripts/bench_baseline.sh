#!/usr/bin/env bash
# Reruns the baseline benchmark of the A40 (2026-11-29) on another GPU, logging the
# commit and the GPU state next to the timings.
#
# FP32 and FP64 baseline for the kernel optimization: the scene and command of the
# A40 baseline, all four kernels, each precision run twice
# in separate processes; the difference between the two runs is the run-to-run noise.
#
# On any Linux machine with an NVIDIA GPU, after `uv sync --extra gpu`:
#   bash scripts/bench_baseline.sh
# Log: out/baseline_<host>_<commit>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
# the commit; a copy of the code outside git names it in a COMMIT file instead
commit=$(git rev-parse --short HEAD 2>/dev/null || cut -d" " -f1 COMMIT 2>/dev/null || echo unknown)
log="out/baseline_$(hostname -s)_${commit}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$log") 2>&1

uvr="uv run --frozen --extra gpu"
scene="--spin 0.9 --r 30 --incl 80 --fov 45 --size 1920x1080 --r-out 25"

echo "== code"
echo "commit $(git rev-parse HEAD 2>/dev/null || cat COMMIT 2>/dev/null) in $PWD"
if [ -n "$(git status --porcelain --untracked-files=no -- src 2>/dev/null)" ]; then
    echo "WARNING: uncommitted changes in src/, so these timings are not for $commit alone:"
    git status --short --untracked-files=no -- src
fi

echo "== machine"
date
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.sm,temperature.gpu,power.limit --format=csv
$uvr python -c "
import cupy
rt = cupy.cuda.runtime
print('CuPy', cupy.__version__, '| CUDA runtime', rt.runtimeGetVersion(), '| driver supports', rt.driverGetVersion())"

for prec in fp32 fp64; do
    for run in 1 2; do
        echo "== $prec, run $run"
        $uvr bhray bench --backend gpu --precision "$prec" $scene --repeat 3
    done
done

echo "== done; log in $log"
