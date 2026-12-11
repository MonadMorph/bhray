#!/usr/bin/env bash
# The first run on a GPU machine (tests, benchmark, example frames); also run by
# scripts/rental_gpu_setup.sh.
#
# Run on a Linux machine with an NVIDIA GPU, after `uv sync --extra gpu`:
#   bash scripts/gpu_check.sh
# Everything is also written to out/gpu_check_<host>_<time>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
log="out/gpu_check_$(hostname -s)_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$log") 2>&1

uvr="uv run --frozen --extra gpu"
scene="--spin 0.9 --r 40 --incl 85 --fov 50 --r-out 15"

echo "== machine"
nvidia-smi
$uvr python -c "
import cupy
rt = cupy.cuda.runtime
print('CuPy', cupy.__version__, '| CUDA runtime', rt.runtimeGetVersion(), '| driver supports', rt.driverGetVersion())
print('device:', rt.getDeviceProperties(0)['name'].decode())"

echo "== tests (CPU and GPU)"
$uvr pytest -v -rs

echo "== GPU benchmark, 1920x1080, FP32 and FP64"
for prec in fp32 fp64; do
    $uvr bhray bench --backend gpu --precision "$prec" $scene --size 1920x1080 --repeat 3
done

echo "== CPU benchmark, 960x540 (for comparison)"
$uvr bhray bench --backend cpu $scene --size 960x540 --repeat 1

echo "== example frames"
for k in naive tiled persistent wavefront; do
    $uvr bhray render --backend gpu --kernel "$k" $scene --size 1280x720 --out "out/gpu_$k.png"
done

echo "== done; log in $log"
