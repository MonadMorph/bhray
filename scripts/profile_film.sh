#!/usr/bin/env bash
# Measures where the wall time of the free-fall film goes
# (tracing against frame composition, HUD and encoding) before optimizing the kernels.
#
# Runs scripts/render_freefall.py under cProfile on three windows of 30 frames (far
# outside the hole, near the horizon, between the horizons; all FP32 frames) and prints
# the time per stage, then the registers and local-memory spills of each kernel.
#
#   bash scripts/profile_film.sh
# Log: out/profile/profile_<host>_<commit>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out/profile
# the commit; a copy of the code outside git names it in a COMMIT file instead
commit=$(git rev-parse --short HEAD 2>/dev/null || cut -d" " -f1 COMMIT 2>/dev/null || echo unknown)
log="out/profile/profile_$(hostname -s)_${commit}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$log") 2>&1

command -v ffmpeg >/dev/null || { echo "no ffmpeg (the film pipes its frames into it)"; exit 1; }

uvr="uv run --frozen --extra gpu"
echo "== code"
echo "commit $(git rev-parse HEAD 2>/dev/null || cat COMMIT 2>/dev/null) in $PWD"
git status --short --untracked-files=no -- src 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader

for win in 300:330 2400:2430 2600:2630; do
    tag=${win/:/_}
    echo "== frames $win"
    $uvr python -m cProfile -o "out/profile/film_$tag.pstats" scripts/render_freefall.py \
        --frames "$win" --stills none --out "out/profile/film_$tag" | grep -v "^  frame" || true
    $uvr python - "out/profile/film_$tag.pstats" "out/profile/film_$tag/frames.csv" <<'EOF'
import csv, pstats, sys
st = pstats.Stats(sys.argv[1])
total = st.total_tt
# cumulative seconds of the stages (functions are matched by file and name)
stages = [("tracing, main + rear view (Film.trace)", "film.py", "trace"),
          ("frame composition, main + rear (Film.frame)", "film.py", "frame"),
          ("auto exposure, main + rear", "film.py", "auto_exposure_slab"),
          ("  of which the rear view (trace + frame)", "render_freefall.py", "render_rear"),
          ("HUD", "hud.py", "apply"),
          ("text overlay", "video.py", "apply"),
          ("worldline (camera path)", "trajectory.py", "__init__"),
          ("kernel compile / module load", "gpu.py", "__init__")]
cum = {}
for (file, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
    for label, f, n in stages:
        if file.endswith(f) and name == n:
            cum[label] = max(cum.get(label, 0.0), ct)
# writing the frames into ffmpeg's pipe
pipe = sum(ct for (file, line, name), (cc, nc, tt, ct, callers) in st.stats.items()
           if name == "<method 'write' of '_io.BufferedWriter' objects>")
rows = list(csv.reader(open(sys.argv[2])))
hdr, data = rows[0], rows[1:]
r_col, ms_col = hdr.index("r_M"), hdr.index("trace_ms")
kernel_ms = [float(r[ms_col]) for r in data]
print(f"  {len(data)} frames, r = {float(data[0][r_col]):.3f} .. {float(data[-1][r_col]):.3f} M; "
      f"main-view kernel {sum(kernel_ms) / len(kernel_ms):.0f} ms/frame (CUDA events)")
print(f"  whole process {total:7.1f} s")
n = len(data)
print(f"  {'stage':44s} {'total':>8s} {'per frame':>10s} {'of process':>10s}")
for label, _, _ in stages:
    if label in cum:
        print(f"  {label:44s} {cum[label]:7.1f}s {cum[label] / n * 1e3:8.0f}ms {cum[label] / total:10.1%}")
print(f"  {'ffmpeg pipe writes (encoder back-pressure)':44s} {pipe:7.1f}s {pipe / n * 1e3:8.0f}ms {pipe / total:10.1%}")
EOF
done

echo "== kernel resources (registers per thread, local memory = spills)"
$uvr python - <<'EOF'
from bhray import gpu
for prec in ("fp32", "fp64"):
    tr = gpu.tracer(prec)
    for k in ("trace_naive", "trace_tiled", "trace_persistent", "wavefront_advance"):
        f = tr.module.get_function(k)
        print(f"  {prec} {k:18s} regs {f.num_regs:4d}  local {f.local_size_bytes:5d} B  "
              f"max threads/block {f.max_threads_per_block}")
EOF
echo "== done; log in $log"
