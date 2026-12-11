#!/usr/bin/env bash
# The register experiment of the kernel optimization:
# does a higher occupancy (more resident warps per SM) speed up the tracing kernel?
#
# Caps the registers per thread at compile time (--maxrregcount through
# BHRAY_NVRTC_OPTIONS; what does not fit spills to local memory, cached in L1) at the
# thresholds where one more 128-thread block fits on an SM (65536 registers per SM,
# allocated per warp in units of 256), and for each cap prints the registers, the
# spills, the resident blocks and warps per SM, the benchmark time of the tiled kernel
# (static camera at r = 30 M) and, in FP32, the kernel time of three film frames
# between the horizons (r = 0.77 M: the long-ray load).
#
#   bash scripts/sweep_regs.sh
# Log: out/profile/regs_<host>_<commit>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out/profile
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
log="out/profile/regs_$(hostname -s)_${commit}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$log") 2>&1

command -v ffmpeg >/dev/null || { echo "no ffmpeg (the film pipes its frames into it)"; exit 1; }
uvr="uv run --frozen --extra gpu"
scene="--spin 0.9 --r 30 --incl 80 --fov 45 --size 1920x1080 --r-out 25"

echo "== code"
echo "commit $(git rev-parse HEAD 2>/dev/null) in $PWD"
git status --short --untracked-files=no -- src 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader

resources() {   # registers, spills and occupancy of trace_tiled at 128 threads per block
    $uvr python - "$1" <<'EOF'
import sys
from cupy_backends.cuda.api import driver
from bhray import gpu
f = gpu.tracer(sys.argv[1]).module.get_function("trace_tiled")
try:            # CuPy's RawKernel keeps the CUfunction in .kernel
    blocks = driver.occupancyMaxActiveBlocksPerMultiprocessor(f.kernel.ptr, 128, 0)
except Exception:  # fall back to the register limit: 65536 per SM, per-warp allocation in units of 256
    per_warp = -(-f.num_regs * 32 // 256) * 256
    blocks = 65536 // (4 * per_warp)
print(f"  resources: regs {f.num_regs}, local (spills) {f.local_size_bytes} B, "
      f"{blocks} blocks = {4 * blocks} warps per SM ({4 * blocks / 64:.1%} occupancy)")
EOF
}

for prec in fp64 fp32; do
    if [ "$prec" = fp64 ]; then caps="none 168 128 96 80 64"; else caps="none 96 80 64 48"; fi
    for cap in $caps; do
        # "none": 255, the hardware maximum, replaces the default cap of gpu.py
        if [ "$cap" = none ]; then export BHRAY_NVRTC_OPTIONS="--maxrregcount=255"; else export BHRAY_NVRTC_OPTIONS="--maxrregcount=$cap"; fi
        echo "== $prec, register cap $cap"
        resources "$prec" || echo "  (resources: failed)"
        $uvr bhray bench --backend gpu --precision "$prec" $scene --kernels tiled --repeat 3 \
            | grep -E "tiled|escaped|horizon|disk  |steps per ray|max relative"
        if [ "$prec" = fp32 ]; then
            $uvr python scripts/render_freefall.py --frames 2600:2603 --stills none \
                --out "out/profile/regs_film_$cap" > /dev/null
            # trace_ms (column 8 of frames.csv): main-view kernel time per frame, CUDA events
            awk -F, 'NR > 1 {s += $8; n++} END {printf "  film frames 2600-2602 (r = 0.77 M): main-view kernel %.0f ms/frame\n", s / n}' \
                "out/profile/regs_film_$cap/frames.csv"
        fi
    done
done
unset BHRAY_NVRTC_OPTIONS
echo "== done; log in $log"
