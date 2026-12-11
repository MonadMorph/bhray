#!/usr/bin/env python
"""Figures of the speed-up and accuracy benchmarks, from results/speedup_and_accuracy/*.csv, into out/speedup_figures/*.png.

    uv run --frozen python scripts/plot_speedup.py

Each figure is drawn only if its CSVs exist: convergence and work_precision (the accuracy study of
scripts/accuracy.py, copied here), speedup_ladder and film_profile (bench_ladder.py, bench_speedup.sh), cpu_gpu (bhray bench).
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results" / "speedup_and_accuracy", ROOT / "out" / "speedup_figures"
# categorical slots 1-3 of the dataviz reference palette (light surface), in fixed order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "savefig.dpi": 200, "savefig.facecolor": "white",
})
MARK = dict(markersize=7, markeredgecolor="white", markeredgewidth=1.5)


def read(name):
    path = RES / name
    if not path.exists():
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def clean_log(ax, x_ticks=None):
    """Main ticks only on log axes (the minor tick labels collide)."""
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    if x_ticks:
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.set_xticklabels([f"{t:g}" for t in x_ticks])


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / name}")


# ------------------------------------------------------------------ accuracy study
FP64_EPS = ["fp64 eps.02", "fp64 eps.01", "fp64 eps.005", "fp64 eps.0025", "fp64 eps.00125"]
FP32_EPS = ["fp32 eps.02", "fp32 default", "fp32 eps.005"]
SCENE_NAMES = {"bench": "static camera, r = 30 M", "sky": "static camera, r = 40 M (mostly sky)",
               "film300": "film frame 300, r = 7.8 M", "film2400": "film frame 2400, r = 1.33 M",
               "film2600": "film frame 2600, r = 0.77 M"}


def series(rows, scene, labels, x, y):
    pts = []
    for lab in labels:
        for r in rows:
            if r["scene"] == scene and r["candidate"] == lab:
                pts.append((num(r[x]), num(r[y])))
    return [p for p in pts if p[1] > 0]


def slope_line(ax, xs, y0, order, label):
    """A dashed reference line ~ eps^order through (xs[0], y0)."""
    x0, x1 = xs[0], xs[-1]
    ax.plot([x0, x1], [y0, y0 * (x1 / x0) ** order], ls=(0, (4, 3)), lw=1.2, color=TEXT2)
    ax.annotate(label, (x1, y0 * (x1 / x0) ** order), textcoords="offset points", xytext=(4, -2), color=TEXT2,
                fontsize=11)


def fig_convergence(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [("bench", "disk_r_p99", "disk radius, relative error (p99)", 4),
              ("sky", "sky_px_p99", "sky direction error (p99), output pixels", 4)]
    for ax, (scene, col, ylab, order) in zip(axes[:2], panels):
        pts = series(rows, scene, FP64_EPS, "eps", col)
        xs, ys = zip(*pts)
        ax.loglog(xs, ys, "o-", color=BLUE, **MARK)
        slope_line(ax, [xs[0], xs[-1]], ys[0] * 2.5, order, f"slope {order}")
        ax.set(xlabel="step size eps (fraction of r per step)", ylabel=ylab, title=SCENE_NAMES[scene])
        clean_log(ax, [0.00125, 0.0025, 0.005, 0.01, 0.02])
    ax = axes[2]
    for scene, color in (("film300", BLUE), ("film2400", ORANGE), ("film2600", AQUA)):
        pts = series(rows, scene, FP64_EPS, "eps", "slab_Y_p99")
        xs, ys = zip(*pts)
        ax.loglog(xs, ys, "o-", color=color, label=SCENE_NAMES[scene], **MARK)
    slope_line(ax, [0.00125, 0.0125], 2.0e-5, 2, "slope 2")
    ax.set(xlabel="step size eps (fraction of r per step)", ylabel="disk light Y, relative error (p99)",
           title="semi-transparent disk (film frames)")
    clean_log(ax, [0.00125, 0.0025, 0.005, 0.01])
    ax.legend(loc="upper left", fontsize=10)
    fig.suptitle("Convergence against the FP64 reference (eps = 0.000625): geodesic quantities are 4th order (RK4), "
                 "the disk's light along the ray about 2nd order", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "convergence.png")


def fig_work_precision(rows, stops):
    scenes = ["bench", "film300", "film2400", "film2600"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), sharey=True)
    for ax, scene in zip(axes, scenes):
        for labels, color, name in ((FP64_EPS, BLUE, "FP64, eps 0.02 -> 0.00125"), (FP32_EPS, ORANGE, "FP32, eps 0.02 -> 0.005")):  # noqa: E501
            pts = series(rows, scene, labels, "kernel_ms", "img_p999")
            if pts:
                xs, ys = zip(*pts)
                ax.loglog(xs, ys, "o-", color=color, label=name, **MARK)
        for k, prec in enumerate(("fp64", "fp32")):     # today's setting -> the same with the exact stops
            a = series(stops or [], scene, [f"{prec} default"], "kernel_ms", "img_p999")
            b = series(stops or [], scene, [f"{prec} stops"], "kernel_ms", "img_p999")
            if a and b:
                ax.loglog(*b[0], "D", color=AQUA, label="+ exact early stops (same image)" if k == 0 else None, **MARK)
                ax.annotate("", b[0], a[0], arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1.2,
                                                            shrinkA=6, shrinkB=6))
        ax.axhline(1.0, color=TEXT2, lw=1.0, ls=(0, (4, 3)))
        ax.annotate("1 level of 8-bit color", (1.0, 1.0), xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(-4, -14), ha="right", color=TEXT2, fontsize=10)
        clean_log(ax)
        ax.set(title=SCENE_NAMES[scene], xlabel="kernel time per frame (ms)")
    axes[0].set_ylabel("image error, 99.9th percentile\n(8-bit levels, vs the reference)")
    axes[0].legend(loc="lower left", fontsize=10)
    fig.suptitle("Work against precision: cheaper is left, more accurate is down (V100; arrows: today's eps = 0.01 "
                 "with the exact early stops; points with zero error are not drawn)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "work_precision.png")


# ------------------------------------------------------------------ benchmarks
def fig_ladder(orig, opt):
    scenes = list(dict.fromkeys(r["scene"] for r in orig))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, prec in zip(axes, ("fp32", "fp64")):
        def ms(rows, variant, scene):
            return next(num(r["kernel_ms"]) for r in rows
                        if r["scene"] == scene and r["precision"] == prec and r["variant"] == variant)
        groups = [("original (commit 1dd6ce9)", orig, "base", BLUE), ("ks_rhs rewrite", opt, "base", ORANGE),
                  ("+ exact early stops", opt, "stops", AQUA)]
        w = 0.26
        for k, (name, rows, variant, color) in enumerate(groups):
            vals = [ms(rows, variant, s) for s in scenes]
            ax.bar([i + (k - 1) * w for i in range(len(scenes))], vals, width=w * 0.92, color=color, label=name)
        for i, s in enumerate(scenes):
            base, best = ms(orig, "base", s), ms(opt, "stops", s)
            ax.annotate(f"{base / best:.1f}x", (i + w, best), textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=11, color=TEXT, fontweight="bold")
        ax.set_yscale("log")
        clean_log(ax)
        ax.set_xticks(range(len(scenes)), [s.replace(" r=", "\nr = ") + (" M" if "film" in s else "")
                                          .replace("bench\nr = 30", "static camera\nr = 30 M") for s in scenes])
        ax.set(title=f"{prec.upper()}", ylabel="kernel time per frame (ms)" if prec == "fp32" else None)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=10)
    fig.suptitle("Speed-up of the tracing kernel, same V100, same scenes (label: original / optimized with the "
                 "exact stops); the images are the same", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "speedup_ladder.png")


def fig_film(orig, opt):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for name, rows, variant, color in (("original", orig, "base", BLUE), ("ks_rhs rewrite", opt, "base", ORANGE),
                                       ("+ exact early stops", opt, "stops", AQUA)):
        pts = [(num(r["film_s"]), num(r["kernel_ms"])) for r in rows if r["variant"] == variant]
        xs, ys = zip(*pts)
        total = sum(ys) * 50 / 1000 / 60      # every 50th frame -> the whole film, minutes
        ax.plot(xs, ys, "o-", color=color, label=f"{name}: about {total:.0f} min of tracing for 2700 frames", **MARK)
    r_plus = 1.0 + (1.0 - 0.81) ** 0.5
    cross = next((num(r["film_s"]) for r in orig if num(r["r"]) < r_plus), None)
    if cross:
        ax.axvline(cross, color=TEXT2, lw=1.0, ls=(0, (4, 3)))
        ax.annotate("event horizon", (cross, ax.get_ylim()[1]), textcoords="offset points", xytext=(-6, -16),
                    ha="right", color=TEXT2, fontsize=11)
    ax.set_yscale("log")
    clean_log(ax)
    ax.set(xlabel="film time (s)", ylabel="kernel time per frame (ms, FP32)")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("Where the tracing time goes along the free-fall film (3840x2160 rays per frame, every 50th "
                 "frame, V100)", loc="left")
    fig.tight_layout()
    save(fig, "film_profile.png")


def bench_lines():
    """[(label, Mrays/s)] from the bhray bench outputs."""
    out = []
    for name, label in (("bench_cpu_8threads.txt", "CPU, 8 cores (FP64)"), ("bench_cpu_48threads.txt", "CPU, 48 cores (FP64)")):
        p = RES / name
        if p.exists():
            m = re.search(r"([\d.]+) Mrays/s", p.read_text())
            if m:
                out.append((label, float(m.group(1))))
    for prec in ("fp64", "fp32"):
        p = RES / f"bench_gpu_{prec}.txt"
        if p.exists():
            m = re.search(r"tiled\s+[\d.]+ ms\s+([\d.]+) Mrays/s", p.read_text())
            if m:
                out.append((f"GPU V100, {prec.upper()} (tiled kernel)", float(m.group(1))))
    return out


def fig_cpu_gpu():
    data = bench_lines()
    if len(data) < 2:
        return
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(data) + 1.4))
    labels, vals = zip(*data)
    ys = range(len(data))
    ax.barh(ys, vals, height=0.5, color=BLUE)
    for y, v in zip(ys, vals):
        ax.annotate(f"{v:.2f} Mrays/s", (v, y), textcoords="offset points", xytext=(5, -4), fontsize=11, color=TEXT)
    ax.set_xscale("log")
    ax.set_yticks(list(ys), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("rays per second (millions), benchmark scene 1920x1080, a = 0.9, r = 30 M")
    ax.set_title("Same C++ ray code on the CPU (OpenMP) and the GPU (CUDA), optimized version", loc="left")
    fig.tight_layout()
    save(fig, "cpu_gpu.png")


def main():
    rows, stops = read("accuracy_all.csv"), read("accuracy_stops.csv")
    if rows:
        fig_convergence(rows)
        fig_work_precision(rows, stops)
    orig, opt = read("ladder_original.csv"), read("ladder_optimized.csv")
    if orig and opt:
        fig_ladder(orig, opt)
    forig, fopt = read("film_original.csv"), read("film_optimized.csv")
    if forig and fopt:
        fig_film(forig, fopt)
    fig_cpu_gpu()


if __name__ == "__main__":
    main()
