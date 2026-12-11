#!/usr/bin/env bash
# Profiles the tracing kernel with Nsight Compute (where a
# compute-bound kernel stalls: occupancy, registers, issue slots, warp stall reasons) and
# the film loop with Nsight Systems (what the GPU and the host do between kernels).
#
#   bash scripts/profile_kernel.sh
# Reports: out/profile/ncu_*.ncu-rep (open in the Nsight Compute GUI), nsys_*.nsys-rep;
# text summaries in the log out/profile/kernel_<host>_<commit>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out/profile
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
log="out/profile/kernel_$(hostname -s)_${commit}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$log") 2>&1

# Nsight tools of a CUDA toolkit that the driver supports (CUDA 12.2 with driver 535 for results/)
CUDA="${CUDA_HOME:-/usr/local/cuda}"
NCU=$CUDA/bin/ncu
NSYS=$CUDA/bin/nsys
uvr="uv run --frozen --extra gpu"
scene="--spin 0.9 --r 30 --incl 80 --fov 45 --size 1920x1080 --r-out 25"
P=out/profile

command -v ffmpeg >/dev/null || { echo "no ffmpeg (the film pipes its frames into it)"; exit 1; }

echo "== code"
echo "commit $(git rev-parse HEAD 2>/dev/null) in $PWD"
git status --short --untracked-files=no -- src 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
$NCU --version | tail -1

# The sections printed from each report: speed of light, occupancy and launch limits,
# scheduler (issue-slot use), warp states (stall reasons), pipes and instruction mix.
show="--section SpeedOfLight --section LaunchStats --section Occupancy --section SchedulerStats
      --section WarpStateStats --section ComputeWorkloadAnalysis --section InstructionStats"

# 1. The benchmark scene, tiled kernel, both precisions (first launch of trace_tiled).
for prec in fp64 fp32; do
    echo "== ncu: benchmark scene, tiled, $prec"
    $NCU --set full --kernel-name trace_tiled --launch-count 1 --target-processes all -f \
        -o "$P/ncu_bench_$prec" \
        $uvr bhray bench --backend gpu --precision "$prec" $scene --kernels tiled --repeat 1 || echo "(ncu failed: $?)"
    $NCU -i "$P/ncu_bench_$prec.ncu-rep" --page details $show || true
    # per-instruction stall samples of the SASS (to look at offline)
    $NCU -i "$P/ncu_bench_$prec.ncu-rep" --page source --csv --print-source sass \
        > "$P/ncu_bench_${prec}_sass.csv" 2>/dev/null || echo "(no source page: $?)"
done

# 2. One film frame between the horizons (r = 0.77 M, FP32): the long-ray load.
#    Two launches: the main view (3840x2160 samples), then the rear view.
echo "== ncu: film frame 2600 (between the horizons), main + rear view"
$NCU --set full --kernel-name trace_tiled --launch-count 2 --target-processes all -f \
    -o "$P/ncu_film_2600" \
    $uvr python scripts/render_freefall.py --frames 2600:2601 --stills none --out "$P/ncu_film_2600" \
    | grep -v "^  frame" || true
$NCU -i "$P/ncu_film_2600.ncu-rep" --page details $show || true

# 3. Timeline of ten film frames outside the hole (r = 7.8 M): GPU time of every kernel
#    (tracing and the CuPy composition kernels), copies, and the host waiting on syncs.
echo "== nsys: film frames 300:310"
$NSYS profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none -f true -o "$P/nsys_film_300" \
    $uvr python scripts/render_freefall.py --frames 300:310 --stills none --out "$P/nsys_film_300" \
    | grep -v "^  frame" || true
$NSYS stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --report cuda_api_sum \
    --format table "$P/nsys_film_300.nsys-rep" | cut -c1-200 || true

echo "== done; log in $log"
