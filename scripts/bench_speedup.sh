#!/usr/bin/env bash
# The speed-up benchmarks (results/speedup_and_accuracy/): the original code (an unmodified copy of
# commit 1dd6ce9 in out/pristine_1dd6ce9, with its own .venv) and the current code, timed in one run on one
# GPU (a V100 for results/).
#   bash scripts/bench_speedup.sh        (after uv sync --extra gpu in both copies)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8
W=$PWD
ORIG=$W/out/pristine_1dd6ce9
R=$W/results/speedup_and_accuracy
B="$W/scripts/bench_ladder.py"
uvr="uv run --frozen --extra gpu"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
echo "optimized: $(git rev-parse --short HEAD) + working tree; original: $(cat $ORIG/COMMIT 2>/dev/null || echo 1dd6ce9)"
echo "##### ladder"
(cd "$ORIG" && $uvr python "$B" ladder --label original --out "$R/ladder_original.csv")
$uvr python "$B" ladder --label optimized --stops --out "$R/ladder_optimized.csv"
echo "##### film"
(cd "$ORIG" && $uvr python "$B" film --label original --out "$R/film_original.csv")
$uvr python "$B" film --label optimized --stops --out "$R/film_optimized.csv"
echo "##### kernels and CPU (benchmark scene)"
scene="--spin 0.9 --r 30 --incl 80 --fov 45 --size 1920x1080 --r-out 25"
for prec in fp32 fp64; do $uvr bhray bench --backend gpu --precision $prec $scene --repeat 3 | tee "$R/bench_gpu_$prec.txt"; done
$uvr bhray bench --backend cpu $scene --repeat 1 | tee "$R/bench_cpu_8threads.txt"
echo "##### done"
