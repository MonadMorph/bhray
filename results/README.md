# Results: benchmarks and pictures

The final results used in the write-up (`write_up/ray_tracer.tex`; `write_up/make_figures.py` makes its figures
and prints its table rows from these files). Made on 2026-12-05 from commit `b7fd24f` plus the job
scripts `scripts/bench_scenes.py`, `results_stills.py`, `results_plots.py`, `results_bench.sh` and
`results_pictures.sh`, which were not committed at run time. Every log (`log_*.txt`) starts with the GPU, the
driver, the commit and the uncommitted files. The jobs made more pictures and plots than are kept here; only the
ones in the write-up, and the data behind them, are in the repository.

```
results/
  benchmarks/              kernel time vs the scene; the four kernels on film frames; V100 and A100
  speedup_and_accuracy/    original vs current code; the film's kernel time; CPU vs GPU; the accuracy study (V100)
  pictures/
    disks/                 the disk models (sheet vs slab, prograde vs retrograde)
    gallery/               spin a = 0 ... 0.998 at 85 deg, static camera, thin disk
    shadow/                Synge (Schwarzschild) and Bardeen (Kerr) shadow checks
    freefall/              two 4K stills of the free fall
```

## Benchmarks (`benchmarks/`)

Script `scripts/bench_scenes.py`, job `scripts/results_bench.sh`. Every scene is traced with the four kernels
(naive, tiled, persistent, wavefront) in FP32 and FP64: one warm-up, then the median of 3 (CUDA events, the
tracing kernel only, not shading). GPUs: Tesla V100-PCIE-16GB (`midway3-0277`, 6 min) and NVIDIA A100-PCIE-40GB
(`midway3-0294`, 5 min).

| File | Contents |
|---|---|
| `sweep_<gpu>.csv` | Static camera, thin disk to 25 M, 1920x1080 rays, fov 45 deg, the defaults of `bhray render` (eps 0.01, r_escape 300 M, exact early stops). One knob at a time around a = 0.9, r = 30 M, i = 80 deg: r = 8 ... 100 M, i = 5 ... 89 deg, a = 0 ... 0.998 |
| `film_kernels_<gpu>.csv` | Frames 300, 2400, 2500, 2600 of the default free-fall film (r = 7.80, 1.33, 1.14, 0.77 M), 3840x2160 rays, the film's settings (slab disk, eps 0.02 outside / 0.01 inside, r_escape 300, exact stops); between the horizons also with the light from the other horizon traced into the mirror universe (`variant = mirror`) |
| `scene_cost.png` | Kernel time (tiled) against r, i and a, per GPU and precision; below, the SIMT efficiency predicted from the step counts (write-up Figure 6) |

CSV columns: `kernel_ms` (median), `kernel_ms_min`, `mrays_per_s`; steps per ray `mean_steps`, `p99_steps`,
`max_steps`; `simt_rows` and `simt_tiles`, the SIMT efficiency predicted from the step counts (useful lane-steps
over 32 x the longest lane of each warp, warps along rows or as 8x4 tiles; a property of the scene, not of the
GPU); the outcome fractions `escaped`, `horizon`, `disk`, `beyond`, `maxsteps`.

Notes on the data:
- No ray in any scene, on either GPU, ended on the step limit (`maxsteps` = 0).
- The kernel time follows `mean_steps`. In the sweep, the slow scenes are those with many rays escaping to
  r_escape (r = 100 M: 84 % of the rays; i = 89 deg: 27 %) and a = 0.99 / 0.998 (99th percentile of the steps 1951
  and 4202, against 797 at a = 0.9).
- The film frames here use the film's own step size (eps 0.02 outside the horizon), so frame 300 is faster than
  the same frame in `speedup_and_accuracy/` (eps 0.01, r_escape 1000).

## Speed-up and accuracy (`speedup_and_accuracy/`)

The original code against the current code, run on 2026-12-05 by
`scripts/bench_speedup.sh` on a Tesla V100-PCIE-16GB (log `log_bench_speedup.txt`, 16 min).

| File | Contents |
|---|---|
| `ladder_original.csv`, `ladder_optimized.csv` | Kernel time of the original code (commit 1dd6ce9, an unmodified copy) against the current code, without and with the exact early stops: the benchmark scene (static camera, r = 30 M) and film frames 300, 2400, 2600; FP32 and FP64; median of 3 (write-up Table 1) |
| `film_original.csv`, `film_optimized.csv`, `film_profile.png` | Kernel time of every 50th frame of the default free-fall film (FP32, 3840x2160 rays), original against current (Figure 7) |
| `bench_gpu_fp32.txt`, `bench_gpu_fp64.txt` | `bhray bench` on the benchmark scene: the four kernels, Mrays/s, predicted SIMT efficiency, the largest relative H at the end of the rays (Tables 2 and 4) |
| `bench_cpu_8threads.txt`, `bench_cpu_48threads.txt` | The CPU benchmark, NOT rerun: measured 2026-11-29 (Table 4) |
| `accuracy_all.csv`, `work_precision.png` | The accuracy study (`scripts/accuracy.py`): seven scenes, each candidate setting (eps, FP32/FP64, r_escape, the exact stops, the slab's midpoint rule) against an FP64 reference with eps 0.000625 and r_escape 1e4: outcome changes, disk radius and g, sky direction, slab light, H error, image error in 8-bit levels, kernel time (Figure 5) |
| `accuracy_stops.csv` | The subset of `accuracy_all.csv` drawn as the arrows of `work_precision.png` |

The film frames here use eps 0.01 and r_escape 1000 (the settings before 2026-12-03), so they are slower than the
same frames in `benchmarks/` (the film's current eps 0.02 outside the horizon, r_escape 300).

## Pictures (`pictures/`)

Script `scripts/results_stills.py` (gallery, disks, shadow) and the existing `render_freefall.py`, job
`scripts/results_pictures.sh`, on a Tesla V100-PCIE-16GB (`midway3-0280`, log `log_midway3-0280.txt`). Look:
blackbody colors at g T(r) of the Novikov-Thorne disk, the temperature scale set so that the hottest gas of the
a = 0.9 prograde disk is 4500 K (a choice of look), 2x2 supersampling, glare, procedural stars. Each picture has
its own automatic exposure (`_auto`), so brightness does not compare between pictures.

- `disks/`: a = 0.9, camera at rest at r = 50 M, i = 75 deg, fov 40 deg, 1600x900. `disks_grid_auto_half.png`:
  rows prograde, retrograde; columns the sheet (zero thickness), the slab with H/r = 0.02, the slab with
  H/r = 0.05 (gas to 40 M); the same temperature scale for all (the retrograde disk has the same accretion rate;
  its inner edge is its ISCO, 8.7 M). `disk_prograde_slab05_auto.png`, `disk_retrograde_slab05_auto.png`: the
  H/r = 0.05 panels at full size (write-up Figure 1 and Figure 3).
- `gallery/`: a = 0, 0.5, 0.9, 0.998 at i = 85 deg; camera at rest at r = 50 M, fov 45 deg, thin (sheet) disk
  from the ISCO to 16 M, 1080x1080 (Figure 2).
- `shadow/` (Figure 4, Table 2):
  - `synge.png`, `synge.csv`: the angular radius of the Schwarzschild shadow seen by a static camera at r = 3.5 ...
    100 M, measured on a row of 200 001 rays through the center (FP64, eps 0.005), against Synge (1966),
    sin(alpha) = sqrt(27) sqrt(1 - 2/r) / r. Largest difference 2.9e-6 rad, below one ray spacing at every r. The
    shadow set was rerun alone (`log_rerun_*.txt`); the numbers are the same as in the first run.
  - `bardeen.png`, `bardeen.csv`: the Kerr shadow of a static camera at D = 1000 M (1024x1024 rays, FP64), against
    Bardeen's (1973) outline for a distant observer, a = 0.5, 0.9, 0.998, i = 90 and 60 deg. Width and height
    agree to within 1.5e-3 (relative), below one pixel (1.6-1.8e-3 of the width). The outline is shifted sideways
    to fit (the Kerr-Schild and Boyer-Lindquist lines of sight differ by O(a/D)); the fitted shifts are at most
    0.01 M, also below one pixel (0.017 M).
- `freefall/`: the default film of `render_freefall.py` (a = 0.9, a ZAMO dropped from rest at r = 8 M, 80 deg from
  the spin axis, gyroscope frame, prograde slab disk H/r = 0.05, fov 110 deg), 3840x2160 stills with 2x2
  supersampling (Figure 1): `forward/still_r2.320.png` at the ISCO; `other_universe_mirror/still_r1.000.png`
  between the horizons, with the light that crosses the other horizon traced into the mirror universe.
  Fractions of the rays in the forward stills between the horizons (from the log), escaped / beyond / disk, with
  that light drawn black (the default) or traced into the mirror universe (Table 5):

  | r (M) | black | mirror |
  |---|---|---|
  | 1.3 | 0.01 / 0.81 / 0.18 | 0.02 / 0.79 / 0.19 |
  | 1.0 | 0.00 / 0.89 / 0.11 | 0.10 / 0.68 / 0.22 |
  | 0.7 | 0.00 / 0.95 / 0.05 | 0.17 / 0.47 / 0.36 |

## How to reproduce

The five scripts behind `benchmarks/` and `pictures/` are not in the repository. On a GPU machine, from the
repository root:

```bash
uv sync --locked --extra gpu
bash scripts/bench_speedup.sh      # speedup_and_accuracy/: needs the original code in out/pristine_1dd6ce9 (see the script)
```

The benchmarks took 5-6 min per GPU, the pictures about 18 min. For the write-up's figures and tables, on any
machine (no GPU): `uv run --frozen python write_up/make_figures.py`.

## References

- Bardeen, J. M. 1973, "Timelike and null geodesics in the Kerr metric," in *Black Holes (Les Houches)*, eds.
  C. DeWitt & B. S. DeWitt (Gordon and Breach), 215-239.
- Synge, J. L. 1966, "The escape of photons from gravitationally intense stars," *MNRAS*, 131, 463.
  https://doi.org/10.1093/mnras/131.3.463
