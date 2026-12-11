# GPU Ray Tracer for Physically Accurate Black Hole Infall

Yankai Chen

![A camera falls into a spinning black hole: the lensed disk, the shadow filling the view, and past the event horizon a growing window into the mirror universe](assets/freefall_mirror.gif)

*Falling from rest at r = 12 M into a Kerr black hole (a = 0.9) with a retrograde disk, looking forward with a
gyroscope-stabilized camera. Excerpts of the 90 s film: the approach (4x speed), the shadow filling the view
(2.5x), and the event horizon, past which the light that comes across the other horizon is traced into a mirror
universe (inside the cyan ring). The rays run in FP32 outside r = 0.15 M, so a consumer NVIDIA GPU is enough: the
whole 1080p film takes about 40 minutes on an A40, which has the same chip as a GeForce RTX 3090.*

We build an accurate simulation for the physics around a black hole, with all calculations stemming from Einstein’s field equations. Lots of variables can be freely chosen before rendering the videos. This helps us deepen our understanding of black hole physics through visual representations. Besides, it serves a great educational purpose: to gain some intuition and to admire our universe.

## Running the code

`bhray` renders what a camera at rest or in free fall sees near a Schwarzschild or Kerr black hole,
through both horizons. The disk is debug-colored or a Novikov-Thorne disk seen as blackbody light:
an opaque sheet, or a semi-transparent gas layer (`--disk slab`). The same C++ physics runs on the CPU
(OpenMP) and on NVIDIA GPUs (CUDA compiled at run time through CuPy), driven from Python.

**Needs** a C++ compiler with OpenMP: `g++` on Linux; on macOS, Homebrew GCC (`brew install gcc`;
Apple clang has no OpenMP). The build uses `$CXX` if set, else the newest `g++-NN`, `g++`, `c++`, and
compiles the library into `build/` on first use.

### Laptop (CPU)

```bash
# setup
uv sync

# run the tests; the slow ones (camera worldline, film events, interior camera:
# about 50 s more) only with --slow
uv run pytest
uv run pytest --slow

# render one frame: spin 0.9, camera at rest at r = 40 M, 5 degrees above the
# disk plane; writes the PNG and the per-pixel record (.npz)
uv run bhray render --spin 0.9 --r 40 --incl 85 --fov 50 --size 800x450 --out out/frame.png

# the prepared example: four frames in out/ (about 20 s on a 10-core laptop)
bash scripts/render_examples.sh

# the physical disk look (blackbody at g T(r), sRGB, tone mapped)
uv run bhray render --spin 0.9 --r 40 --incl 84 --fov 50 --size 960x540 --r-out 15 --look physical --t-peak 3000 --out out/disk.png
```

`uv run bhray render --help` lists all options. `uv run bhray bench` times a frame and predicts the
GPU's SIMT efficiency from the per-pixel step counts.

| Option                                                  | Meaning                                                                                                                                                                                                                 |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--spin`, `--r`, `--incl`, `--fov`, `--size`, `--r-out` | Spin, camera radius, inclination, field of view, image size, disk outer radius                                                                                                                                          |
| `--look physical`                                       | Novikov-Thorne / Page-Thorne T(r), seen as a blackbody at g T(r)                                                                                                                                                        |
| `--t-peak` or `--mass`, `--mdot`                        | Temperature scale: hottest temperature in K (a choice of look), or mass and accretion rate (placeholders)                                                                                                               |
| `--disk slab`                                           | Gaussian gas layer, H = 0.05 r, vertical optical depth 100 at the inner edge, falling as r^-1.5 with a taper (`csrc/slab.h`); toy parameters `--slab-h`, `--slab-tau`, `--slab-slope`, `--slab-taper`, `--slab-flare`   |
| `--disk-rotation prograde\|retrograde`                  | With the spin (default) or against it; also in `bhray bench`, `render_demo.py`, `render_freefall.py`                                                                                                                    |
| `--backend cpu\|gpu`                                    | CPU (OpenMP) or GPU (CuPy)                                                                                                                                                                                              |
| `--kernel`                                              | `naive` (thread per pixel, warps along rows), `tiled` (warps on 8x4 tiles), `persistent` (threads refill finished lanes), `wavefront` (all rays advance a few steps per launch; finished rays removed between launches) |
| `--precision fp32\|fp64`, `BHRAY_PRECISION`             | Same source compiled with `real` = float (`-DBH_FP32`, default) or double                                                                                                                                               |

**Precision.** FP32 is about 40 times faster on GPUs with weak FP64 (A40, GeForce/RTX; measured on an
A40). Use FP64 as the accuracy reference and for benchmarks on A100/H100. The per-pixel record is always
double. The CPU backend is FP64 only. `pytest -m gpu` tests both.

**CPU quota.** In a container with a CPU quota (rented GPU boxes often show 96 cores but allow 8), set
`OMP_NUM_THREADS` to the quota: 96 threads on a 7.65-core quota were slower than 7.

### On a GPU (Linux, NVIDIA driver supporting CUDA 12)

The `gpu` extra installs CuPy, NVRTC and the CUDA runtime from pip: only the NVIDIA driver is needed
(no CUDA toolkit or `module load cuda`).

```bash
uv sync --extra gpu
uv run --extra gpu pytest -m gpu -v      # every GPU kernel against the CPU
uv run --extra gpu bhray render --backend gpu --kernel tiled --spin 0.9 --r 40 --incl 85 --fov 50 --size 1920x1080 --r-out 15 --out out/gpu.png
uv run --extra gpu bhray bench --backend gpu --precision fp64 --spin 0.9 --r 40 --incl 85 --fov 50 --size 1920x1080 --r-out 15

# or all of the above plus example frames, logged to out/:
bash scripts/gpu_check.sh

# the slab disk with streaks, nearly edge-on, the disk turning (out/streaks/; about 5 min at 1080p;
# the pattern is decorative, its rotation with the gas and the light-travel delays are exact):
uv run --extra gpu python scripts/render_streaks.py
uv run --extra gpu python scripts/render_streaks.py --incl 2 --fov 60 --frames 0:1 --png-every 1 --out out/streaks/faceon

# demo movies, static cameras (out/movies/*.mp4 and .gif; needs ffmpeg; about 2 min
# per movie at 960x540 on an A40; --which and --frames pick a subset):
uv run --extra gpu python scripts/render_movies.py

# the semi-transparent disk
uv run --extra gpu bhray render --backend gpu --spin 0.9 --r 60 --incl 80 --fov 40 --size 960x540 --r-out 40 --look physical --t-peak 4500 --disk slab --out out/slab.png

# prograde and retrograde disk side by side
uv run --extra gpu bhray render --backend gpu --kernel tiled --spin 0.9 --r 30 --incl 80 --fov 45 --size 960x540 --r-out 25 --look physical --t-peak 4500 --out out/disk_prograde.png
uv run --extra gpu bhray render --backend gpu --kernel tiled --spin 0.9 --r 30 --incl 80 --fov 45 --size 960x540 --r-out 25 --look physical --t-peak 4500 --disk-rotation retrograde --out out/disk_retrograde.png
```

**Retrograde disk** = prograde disk around -a, mirrored (Bardeen, Press & Teukolsky 1972, doi
10.1086/151796; Page & Thorne 1974). At a = 0.9: inner edge 2.32 M -> 8.72 M, efficiency 15.6 % -> 3.9 %,
hottest gas 4,500 K -> 1,498 K at the same temperature scale. The Doppler-bright side switches; the
flattened side of the shadow stays. `tests/test_retrograde.py` checks the mirror symmetry pixel by pixel.

### Photon rings (CPU, a few minutes)

```bash
uv run python scripts/render_rings.py                                   # a = 0.9, seen from 17 and 80 degrees
uv run python scripts/render_rings.py --a 0 --incl 0                    # Schwarzschild, on the axis
```

Labels each pixel by its image order n (equatorial-plane crossings before the disk; n = 0 direct), with
a shadow-edge zoom and a radial cut of ring widths. Order counted on the host (`bhray/rings.py`,
`tests/test_rings.py`), not in the GPU kernels. Each order is e^gamma thinner, gamma the Lyapunov
exponent (pi for Schwarzschild; Johnson et al. 2020, doi 10.1126/sciadv.aaz1310; Gralla, Holz & Wald
2019, doi 10.1103/PhysRevD.100.024018). Schwarzschild on the axis, r = 100 M, 400 000 rays: shadow edge
2.948545 deg (closed form 2.94854 deg); widths n = 1, 2, 3: 0.248, 0.00798, 0.000341 deg; ratios 31.1 and
23.4 (e^pi = 23.1; n = 1 not yet asymptotic). The opaque disk blocks looping light unless the photon
orbit lies inside the ISCO: a = 0 has rings (3 M vs 6 M); a = 0.9 near the axis has none (polar orbit
2.56 M, ISCO 2.32 M; `out/rings/rings_a0.9_incl17.png`); from 80 degrees a sliver remains on the
approaching edge (prograde orbit 1.56 M), plus the image of the disk's underside.

### Free-fall film

A camera falls from r = 8 M through both horizons: 90 s at 1080p, about 40 minutes on an A40 with
stills. The script's docstring says what is physical and what is a choice.

```bash
uv run --extra gpu python scripts/render_freefall.py --vphi 0.1 --vtheta -0.15 --out out/freefall_spiral   # the spiral (poleward + prograde)
uv run --extra gpu python scripts/render_freefall.py --out out/freefall_zamo                              # the plain ZAMO drop
uv run --extra gpu python scripts/render_freefall.py --r0 12 --disk-rotation retrograde --out out/freefall_retro   # retrograde disk (starts outside its ISCO, 8.72 M)
uv run --extra gpu python scripts/render_freefall.py --seconds 8 --frames 0:240 --size 960x540 --out out/freefall_test   # quick test
```

- **Camera:** ZAMO released at rest (`--r0`, `--incl`), gyroscope orientation (`trajectory.py`;
  `--orientation look_at` keeps the hole centered). `--vphi` (+ prograde) and `--vtheta` (+ toward the
  equator) add a launch velocity in fractions of c.
- **Launch outcomes** (a = 0.9, r0 = 8 M, 80 degrees; `tests/test_trajectory.py`): `--vtheta` > 0 crosses
  the disk plane at 7 M inside the gas (featureless glow); `--vphi` above about 0.14 (2 r_- E = a L_z)
  reaches the uncovered inner-horizon branch and the film stops there (on |p|); `--vphi 0.3` never falls
  in (periapsis 3.04 M, film ends there); poleward and retrograde launches fall in. The script prints the
  case. Validated against the ZAMO frame and Carter's equations (Carter 1968, doi 10.1103/PhysRev.174.1559).
- **Proper time:** the Newtonian cycloid is exact only for a = 0. For a = 0.9 the time to r_+ is 0.78 %
  shorter (80 degrees) and 3.4 % longer (5 degrees from the axis).
- **Pacing:** the clock is the camera's proper time; the pace (M per film second) follows the radius.
  `--pace uniform` puts all crossings in the last 4.3 s of 70 s (0.3 s between horizons). Default
  `--pace ramps`: first crossing at 42-45 s of 90 s, then 3-15 s apart, 10-15 s between horizons; slowest
  0.025-0.034 M/s vs a cruise of 0.5-0.7 M/s.
- **On screen** (`--no-hud` drops it): pace panel, meridian map of the regions and the camera's path
  (Kerr-Schild (rho, z)), rear view (`--no-rear`), captions at crossings. Code: `regions.py` (photon region:
  Teo 2003, doi 10.1023/A:1026286607562), `pacing.py`, `hud.py`.
- **Light:** `--exposure-mode auto` follows the light; stars are Doppler shifted. Inside the horizon the
  outside universe is a small patch behind the camera: `--yaw 180` shows it.

### Demo film

One continuous 62 s flight, GPU-finished frames (2x2 supersampling, physical disk, procedural stars,
glare); about 20 minutes at 1080p on an A40 plus four 4K stills; needs ffmpeg. The camera hovers (at
rest). `--t-peak` and the stars are choices of look.

```bash
uv run --extra gpu python scripts/render_demo.py                                  # out/demo/kerr_demo.mp4
uv run --extra gpu python scripts/render_demo.py --seconds 8 --frames 0:48 --size 960x540 --out out/demo_test   # quick test
uv run --extra gpu python scripts/render_demo.py --size 3840x2160 --ssaa 2 --out out/demo_4k                    # 4K (slow)
```

### Benchmarks and profiles (GPU)

```bash
bash scripts/bench_baseline.sh    # FP32/FP64 kernel baseline
bash scripts/accuracy.sh          # accuracy against the FP64 reference
bash scripts/profile_kernel.sh    # Nsight Compute/Systems profile of the tracing kernel (logs in out/profile/)
```

**Rented GPU machine** (Ubuntu with the NVIDIA driver): clone, then `bash scripts/rental_gpu_setup.sh`
(installs uv and g++ if missing, the environment, and runs `scripts/gpu_check.sh`).

## Known issues and limitations

Open; documented by tests (`tests/test_interior.py`, `tests/test_slab.py`).

- **Rays that leave the chart (open).** From a camera inside the horizon, some backward rays head for a
  horizon branch the ingoing chart does not cover and their momentum diverges: about two thirds of the
  rays between the horizons (a third escape). Stopped at max(|p_x|, |p_y|, |p_z|) > `p_max` (default 1e4;
  `RAY_BEYOND`, black). The escaped fraction is the same for `p_max` 1e3 to 1e6, but the rule is a
  heuristic; FP64 may do better. `p_max` must stay above ~1e3 for a camera outside.
- **Rays that never end inside the inner horizon (explained; how to draw them is open).** About 8 % of the
  rays at r = 0.3 (a = 0.9) hit the step limit (`RAY_MAXSTEPS`, black) for every eps (0.01 ... 6e-4) and
  limit (20000 ... 200000). They are bound near stable spherical photon orbits at 0 < r < 0.42 M within
  ~19 degrees of the equator (double roots of Carter's radial potential with R'' < 0): all 762, followed 200 000
  more steps, stay at r = 0.031 ... 0.523 (r_- = 0.564), L_z/E = 1.18 ... 1.32, never through the ring
  (Dokuchaev 2011, doi 10.1088/0264-9381/28/23/235015). Before the
  step-size fix: 1-4 %, eps-dependent.
- **FP32 close to the ring.** Below r ~ 0.1 M FP32 fails (slab light off by up to 58 % at the 99th
  percentile, r = 0.03); above, it matches FP64 to 1e-5 rad and 0.1 %. The film uses FP64 for r < 0.15
  (`--fp64-below`).
- **The camera cannot reach the ring.** A non-equatorial drop (Q > 0) turns at r = Q / (2 E^2), here
  4e-3 M, toward the singular branch of the chart. The film ends at the turning point.
- **Gyroscope drift.** From r0 = 7 M (a = 0.9, 80 degrees) the hole is 6.5 degrees off axis at r = 5, 22 at
  the horizon, 40 at the inner horizon, 71 at r = 0.1 (13 at the horizon from 60 M). `--orientation
  look_at` removes it. The precession has no independent check (Marck's closed form,
  10.1098/rspa.1983.0021); only orthonormality, transport of u and the Schwarzschild symmetry are tested.
- **The slab disk is a toy.** Gray absorption, no scattering, isothermal, no gas inside the ISCO,
  prescribed rotation off the plane. Its photosphere is ~3.5 H above the midplane: face-on light differs
  from the sheet's by 0.9 % (H/r = 0.004), 4 % (0.02), 11 % (0.05).
- **Looks.** `--t-peak`, exposure, glare and stars are choices, not physics. A thin disk around a
  supermassive hole would be blue and flat in visible light.

## Numerical notes (problems that were found and fixed)

- **The step must limit the momentum too (fixed 2026-11-29).** The old step `h = eps |x| / |dx/dl|`
  exploded where a low-energy ray turns near the ergosurface (`|dx/dl|` = 3e-3, step 6.7, p changed by
  3.4 |p|): rays thrown to r = 100 (null error 500), reported ESCAPED with blueshifts up to 3e4. These few
  samples (58 of 18 306 at r = 1.27, 24 of 100 611 at r = 1.8) were the flickers in the free-fall film.
  Now `h = eps / max(|dx/dl| / |x|, |dp/dl| / |p|)` (`csrc/integrator.cpp`): artifacts gone at eps = 0.01
  (the old rule needed 16x smaller steps), sky blueshift max 10, outside outcomes unchanged, steps per ray
  +1 % (static, 40 M) to +25 % (free fall, 1.8 M),
  inner-horizon fractions now converged. Tests: `tests/test_interior.py`.

## AI use

- ChatGPT explained the physics and the method in conversation (Kerr-Schild
  coordinates, Hamiltonian ray tracing, camera frames, redshift, the disk model).
- Claude Code wrote the code from my design: the C++ physics core
  (`src/bhray/csrc/`), the Python bindings, camera, rendering and build scripts,
  the tests and `scripts/render_examples.sh`.
- Claude Code profiled the GPU kernel and implemented the
  optimizations I chose (the `ks_rhs` rewrite, the register caps, adaptive
  steps with the momentum limit, the exact early stops), the slab disk, the
  streaks and the mirror-universe mode.
- Claude Code wrote the benchmark and picture jobs (`scripts/bench_*`, the jobs
  behind `results/`) and `results/README.md`.
- Claude Code formatted the write-up's LaTeX, fixed its grammar, checked its
  facts, references and DOIs, and placed the tables and figures from `results/`
  with descriptive captions (`write_up/make_figures.py`). The text is mine.

## Files

| Path                                                                                                       | Contents                                                                                                                                                                                                                                                                                                                                               |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/bhray/csrc/`                                                                                          | C++ core shared by CPU and GPU (`.h` + `.cpp` per module): `common.h` (precision, `vec3`, ray state, status codes), `kerr_schild.*` (metric, Hamilton's equations), `integrator.*` (RK4, step rule), `disk.*` (plane crossing, gas redshift), `slab.*` (gas layer, transfer, tables), `camera.*`, `geodesic.*` (tracing loop, stops, per-pixel record) |
| `csrc/bhray_cpu.cpp`, `csrc/bhray_cuda.cu`                                                                 | CPU entry (OpenMP, C API) and GPU entry (kernels naive, tiled, persistent, wavefront)                                                                                                                                                                                                                                                                  |
| `src/bhray/build.py`, `structs.py`, `cpu.py`, `gpu.py`                                                     | CPU build; C struct mirrors; ctypes bindings; GPU backend (CuPy/NVRTC)                                                                                                                                                                                                                                                                                 |
| `src/bhray/render.py`, `bench.py`                                                                          | `bhray render`; `bhray bench` (predicted SIMT efficiency)                                                                                                                                                                                                                                                                                              |
| `src/bhray/kerr.py`, `camera.py`, `trajectory.py`                                                          | NumPy reference (horizon, ISCO, Synge angle); camera tetrads; falling camera (geodesic, transported tetrad)                                                                                                                                                                                                                                            |
| `src/bhray/shade.py`, `disk_model.py`, `color.py`, `stars.py`, `xp.py`                                     | Shading: debug or physical look; Page-Thorne flux, prograde/retrograde; blackbody to sRGB; procedural stars; NumPy or CuPy                                                                                                                                                                                                                             |
| `src/bhray/film.py`, `video.py`                                                                            | Finished GPU frames (supersampling, glare); captions, fades, H.264                                                                                                                                                                                                                                                                                     |
| `src/bhray/regions.py`, `pacing.py`, `hud.py`, `rings.py`                                                  | Kerr regions and crossings; film pacing; on-screen display; photon-ring orders                                                                                                                                                                                                                                                                         |
| `src/bhray/streaks.py`                                                                                     | Decorative pattern carried by the gas at its exact Omega(r)                                                                                                                                                                                                                                                                                            |
| `tests/`                                                                                                   | SymPy oracle, physics checks, slab disk, falling camera, interior rays, colors, pacing, display, precision, GPU kernels against the CPU (`-m gpu`)                                                                                                                                                                                                     |
| `scripts/render_examples.sh`                                                                               | Prepared example frames (CPU)                                                                                                                                                                                                                                                                                                                          |
| `scripts/gpu_check.sh`, `rental_gpu_setup.sh`                                                              | First GPU run (tests, benchmarks, frames); rented-machine setup                                                                                                                                                                                                                                                                                        |
| `scripts/render_freefall.py`, `render_demo.py`, `render_movies.py`, `render_streaks.py`, `render_rings.py` | Free-fall film; demo film; four static-camera movies; slab streaks; photon rings                                                                                                                                                                                                                                                                       |
| `scripts/bench_baseline.sh`, `bench_ab.sh`                                                                 | FP32/FP64 baseline of the four kernels (a = 0.9, r = 30 M, 1080p); A/B of two repository copies on one GPU                                                                                                                                                                                                                                             |
| `scripts/bench_speedup.sh`, `bench_ladder.py`, `bench_cpu.sh`, `plot_speedup.py`                           | Original vs current code, the film profile, CPU vs GPU (`results/speedup_and_accuracy/`); their figures                                                                                                                                                                                                                                                |
| `scripts/accuracy.sh`, `accuracy.py`                                                                       | Accuracy against an FP64 reference (eps 0.000625, r_escape 1e4), five scenes, candidate settings (eps, FP32, r_escape, the exact early stops); CSV                                                                                                                                                                                                     |
| `scripts/profile_kernel.sh`, `sweep_regs.sh`, `profile_film.sh`                                            | Nsight Compute/Systems profiles; register cap sweep; film wall time per stage                                                                                                                                                                                                                                                                          |
| `build/`, `out/`                                                                                           | Compiled library and rendered frames (generated, not in git)                                                                                                                                                                                                                                                                                           |
| `assets/freefall_mirror.gif`                                                                               | The animation at the top of this README: excerpts of the free-fall film with the mirror universe (made with ffmpeg from `out/`)                                                                                                                                                                                                                        |
| `write_up/ray_tracer.tex`, `ray_tracer.pdf`                                                                | The write-up (build: `latexmk -xelatex -outdir=out ray_tracer.tex` in `write_up/`)                                                                                                                                                                                                                                                                     |
| `write_up/make_figures.py`, `write_up/figures/`                                                            | Figures of the write-up made from `results/`, and the rows of its tables (`uv run --frozen python write_up/make_figures.py`)                                                                                                                                                                                                                           |
| `results/`                                                                                                 | The final benchmarks and pictures used in the write-up, with their data and job logs (see `results/README.md`)                                                                                                                                                                                                                                         |
