# Only copies and summarizes files in results/; computes nothing new.
"""Figures and table rows for write_up/ray_tracer.tex, made from results/.

    uv run --frozen python write_up/make_figures.py        (from the repository root, no GPU needed)

1. Downscaled JPEG copies of the chosen pictures, and copies of the plots, in write_up/figures/ (the 4K PNGs
   are 3-6 MB each and would make the PDF about 20 MB). To use other pictures, edit PICTURES and the
   \\includegraphics names in the .tex.
2. The rows of the tables, printed as LaTeX, so that every number in the .tex can be checked against results/.
"""

import csv
import re
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "write_up" / "figures"

# (source under results/, output name, width in pixels)
PICTURES = [
    # Figure 1 (main text): the current disk model (slab, H/r = 0.05) only
    ("pictures/disks/disk_prograde_slab05_auto.png", "fig1_static_slab05.jpg", 1280),
    ("pictures/disks/disk_retrograde_slab05_auto.png", "fig1_static_retro_slab05.jpg", 1280),
    ("pictures/freefall/forward/still_r2.320.png", "fig1_fall_r2.320.jpg", 1280),
    ("pictures/freefall/other_universe_mirror/still_r1.000.png", "fig1_mirror_r1.000.jpg", 1280),
    # Figure 2 (main text): spin gallery, i = 85 deg (opaque sheet disk)
    ("pictures/gallery/gallery_a0_incl85_auto.png", "gallery_a0_incl85.jpg", 720),
    ("pictures/gallery/gallery_a0.5_incl85_auto.png", "gallery_a0.5_incl85.jpg", 720),
    ("pictures/gallery/gallery_a0.9_incl85_auto.png", "gallery_a0.9_incl85.jpg", 720),
    ("pictures/gallery/gallery_a0.998_incl85_auto.png", "gallery_a0.998_incl85.jpg", 720),
    # Appendix B: the disk models
    ("pictures/disks/disks_grid_auto_half.png", "disks_grid_auto.jpg", 2000),
]

# plots, copied unchanged (line art: PNG, a few hundred KB each)
PLOTS = [
    "pictures/shadow/synge.png",
    "pictures/shadow/bardeen.png",
    "benchmarks/scene_cost.png",
    "speedup_and_accuracy/film_profile.png",
    "speedup_and_accuracy/work_precision.png",
]


def make_figures():
    OUT.mkdir(exist_ok=True)
    for src, name, width in PICTURES:
        im = Image.open(RES / src).convert("RGB")
        height = round(im.height * width / im.width)
        im.resize((width, height), Image.LANCZOS).save(OUT / name, quality=90)
        print(f"{name:28s} {width}x{height}  {(OUT / name).stat().st_size // 1024} KB  <- {src}")
    for src in PLOTS:
        shutil.copy(RES / src, OUT / Path(src).name)
        print(f"{Path(src).name:28s} copied  <- {src}")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def table_speedup():
    """Table 1: kernel time per frame (ms), original code vs current code vs current + exact early stops."""
    d = RES / "speedup_and_accuracy"
    ms = {}
    for r in read(d / "ladder_original.csv") + read(d / "ladder_optimized.csv"):
        col = "original" if r["code"] == "original" else ("current" if r["variant"] == "base" else "stops")
        ms[(r["scene"], r["precision"], col)] = float(r["kernel_ms"])
    scenes = list(dict.fromkeys(r["scene"] for r in read(d / "ladder_original.csv")))
    print("\n% Table 1 rows: scene & FP32 original & current & +stops & speed-up & FP64 (same four)")
    for s in scenes:
        cells = [s]
        for prec in ("fp32", "fp64"):
            o, c, st = (ms[(s, prec, k)] for k in ("original", "current", "stops"))
            cells += [f"{o:.0f}", f"{c:.0f}", f"{st:.0f}", f"{o / st:.1f}$\\times$"]
        print(" & ".join(cells) + r" \\")


def table_checks():
    """Appendix table: the checks against exact results."""
    syn = read(RES / "pictures/shadow/synge.csv")
    bar = read(RES / "pictures/shadow/bardeen.csv")
    err = max(abs(float(r["error_rad"])) for r in syn)
    below = all(abs(float(r["error_rad"])) < float(r["pixel_rad"]) for r in syn)
    rel = max(max(abs(float(r["width_rel_err"])), abs(float(r["height_rel_err"]))) for r in bar)
    pix = min(float(r["pixel_M"]) / float(r["width_measured_M"]) for r in bar)
    shift = max(abs(float(r["fitted_shift_M"])) for r in bar)
    print("\n% Checks table")
    print(f"% Synge: r = {syn[0]['r']} ... {syn[-1]['r']} M, max |error| {err:.1e} rad, below one ray spacing at "
          f"every r: {below}")
    print(f"% Bardeen: max relative error of width/height {rel:.2e}; one pixel = {pix:.2e} of the width; "
          f"largest fitted shift {shift:.3f} M (pixel {bar[0]['pixel_M']} M)")
    for prec in ("fp32", "fp64"):
        txt = (RES / f"speedup_and_accuracy/bench_gpu_{prec}.txt").read_text()
        print(f"% null condition, {prec}: " + re.search(r"max relative \|H\|.*", txt).group(0))


def table_kernels():
    """Appendix table: mean kernel time per frame (ms) of the four kernels over the film frames, light from the
    other horizon drawn black (variant "black"), per GPU and precision."""
    print("\n% Kernels table rows: kernel & V100 FP32 & V100 FP64 & A100 FP32 & A100 FP64 (mean over frames)")
    data = {g: read(RES / "benchmarks" / f"film_kernels_{g}.csv") for g in ("V100", "A100")}
    frames = sorted({int(r["frame"]) for r in data["V100"]})
    print(f"% frames: {frames}")
    for k in ("naive", "tiled", "persistent", "wavefront"):
        cells = [k]
        for g in ("V100", "A100"):
            for prec in ("fp32", "fp64"):
                v = [float(r["kernel_ms"]) for r in data[g]
                     if r["kernel"] == k and r["precision"] == prec and r["variant"] == "black"]
                assert len(v) == len(frames)
                cells.append(f"{sum(v) / len(v):.0f}")
        print(" & ".join(cells) + r" \\")


def table_cpu_gpu():
    """Appendix table: the benchmark scene on the CPU (FP64, measured 2026-11-29) and on the V100 (tiled)."""
    print("\n% CPU/GPU table rows: device & precision & ms per frame & Mrays/s")
    d = RES / "speedup_and_accuracy"
    for n in (8, 48):
        m = re.search(r"CPU, (\d+) threads:\s+([\d.]+) ms\s+([\d.]+) Mrays/s", (d / f"bench_cpu_{n}threads.txt").read_text())
        print(f"CPU, {m.group(1)} threads & FP64 & {float(m.group(2)):.0f} & {float(m.group(3)):.3f} \\\\")
    for prec in ("fp64", "fp32"):
        m = re.search(r"tiled\s+([\d.]+) ms\s+([\d.]+) Mrays/s", (d / f"bench_gpu_{prec}.txt").read_text())
        print(f"V100, tiled & {prec.upper()} & {float(m.group(1)):.0f} & {float(m.group(2)):.2f} \\\\")


def table_mirror():
    """Appendix table: fractions of the rays, light from the other horizon drawn black or traced into the mirror
    universe (copied from results/README.md, which took them from the picture job's log)."""
    print("\n% Mirror table: from results/README.md, section freefall/")
    for line in (RES / "README.md").read_text().splitlines():
        if re.match(r"\s*\| [\d.]+ \| [\d.]+ /", line):
            print("% " + line.strip())


if __name__ == "__main__":
    make_figures()
    table_speedup()
    table_checks()
    table_kernels()
    table_cpu_gpu()
    table_mirror()
