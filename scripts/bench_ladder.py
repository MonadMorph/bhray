#!/usr/bin/env python
# Self-contained: it runs unchanged in an unmodified copy of commit 1dd6ce9 (the original code) and in the
# current code, so that both are timed in one job on one GPU.
"""Kernel time of the tracer on fixed scenes: the original code against the current code.

    # in each copy of the repository (its own bhray), from that copy's root:
    uv run --frozen --extra gpu python <this file> ladder --label original --out <csv>
    uv run --frozen --extra gpu python <this file> ladder --label optimized --stops --out <csv>
    uv run --frozen --extra gpu python <this file> film --label optimized --stops --out <csv>

ladder: four scenes (the benchmark camera at r = 30 M, and frames 300, 2400, 2600 of the default free-fall film:
r = 7.8, 1.33 and 0.77 M), FP32 and FP64; one warm-up trace, then the median of three (CUDA events, the
tracing kernel only). With --stops a second variant with the exact early stops (needs the optimized code).
film: every 50th frame of the default film, FP32, one trace each (the main view; no HUD, no shading).
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from bhray import camera, cpu, disk_model, kerr, trajectory
from bhray.film import Film
from bhray.pacing import Pacing

A = 0.9
N_FRAMES = 2700                    # the default film: 90 s at 30 fps
_WL = {}


def worldline():
    if "wl" not in _WL:
        wl = trajectory.Worldline(A, 8.0, 80.0, orientation="gyro", p_max=1.0e3)
        pacing = Pacing(wl, A, "ramps", (N_FRAMES - 1) / 30, isco=kerr.r_isco(A))
        _WL["wl"], _WL["taus"] = wl, pacing.tau_at(np.arange(N_FRAMES) / 30)
    return _WL["wl"], _WL["taus"]


def film_params(r, stops):
    """The default film's settings for a camera at radius r (render_freefall.py), optionally the exact stops."""
    r_plus, r_minus = kerr.r_horizon(A), 1.0 - np.sqrt(1.0 - A * A)
    inside = r < 1.05 * r_plus
    extra = {}
    if stops:
        r_ph = 2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(-A)))
        extra = dict(r_fall=r_ph, launch_check=bool(r_minus < r < r_plus))
    return cpu.trace_params(A, disk_mode="slab", r_out=40.0, horizon_margin=-1.0 if inside else 0.01,
                            p_max=1.0e4 if inside else 1.0e30, max_steps=30000 if inside else 100_000, **extra)


def scenes():
    """name -> (film, camera, params(stops)); the film traces 3840x2160 rays (1920x1080 with 2x2 supersampling)."""
    film = Film(size=(1920, 1080), ssaa=2)
    bench_film = Film(size=(1920, 1080), ssaa=1, star_texture=film.tex)
    out = {"bench r=30": (bench_film, camera.static_camera(30.0, 80.0, A, 1920, 1080, 45.0),
                          lambda stops: cpu.trace_params(A, r_out=25.0, **(
                              {"r_fall": 2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(-A)))} if stops else {})))}
    wl, taus = worldline()
    for frame in (300, 2400, 2600):
        tau = taus[frame]
        r = wl.radius(tau)
        out[f"film {frame} r={r:.2f}"] = (film, wl.frame(tau, 3840, 2160, 110.0), lambda stops, r=r: film_params(r, stops))
    return out


def trace(film, cam, params, unit, precision, repeat):
    fields, ms = film.trace(cam, params, unit=unit, precision=precision)            # warm-up
    times = [ms] if repeat == 0 else []
    for _ in range(repeat):
        fields, ms = film.trace(cam, params, unit=unit, precision=precision)
        times.append(ms)
    st = fields["status"].get()
    steps = float(fields["steps"].astype(film.cp.float64).mean())
    return float(np.median(times)), steps, {s: float(np.mean(st == s)) for s in (1, 2, 3, 6)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("ladder", "film"))
    p.add_argument("--label", required=True)
    p.add_argument("--stops", action="store_true", help="also time the exact early stops (optimized code only)")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--every", type=int, default=50, help="film mode: every N-th frame")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    unit = disk_model.temperature_unit_for_peak(4500.0, A)
    variants = [("base", False)] + ([("stops", True)] if args.stops else [])
    rows = []
    t0 = time.perf_counter()
    if args.mode == "ladder":
        for name, (film, cam, params_of) in scenes().items():
            for prec in ("fp32", "fp64"):
                for vname, stops in variants:
                    ms, steps, frac = trace(film, cam, params_of(stops), unit, prec, args.repeat)
                    rows.append(dict(code=args.label, variant=vname, scene=name, precision=prec, kernel_ms=f"{ms:.1f}",
                                     mean_steps=f"{steps:.1f}", rays=cam.width * cam.height,
                                     escaped=f"{frac[1]:.4f}", horizon=f"{frac[2]:.4f}", disk=f"{frac[3]:.4f}",
                                     beyond=f"{frac[6]:.4f}"))
                    print(f"{args.label:9s} {vname:5s} {name:18s} {prec}  {ms:9.1f} ms  steps {steps:7.0f}  "
                          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    else:
        film = Film(size=(1920, 1080), ssaa=2)
        wl, taus = worldline()
        for frame in range(0, N_FRAMES, args.every):
            tau = taus[frame]
            r = wl.radius(tau)
            cam = wl.frame(tau, 3840, 2160, 110.0)
            for vname, stops in variants:
                ms, steps, frac = trace(film, cam, film_params(r, stops), unit, "fp32", 0)
                rows.append(dict(code=args.label, variant=vname, frame=frame, film_s=f"{frame / 30:.3f}", r=f"{r:.5f}",
                                 kernel_ms=f"{ms:.1f}", mean_steps=f"{steps:.1f}", beyond=f"{frac[6]:.4f}"))
            print(f"{args.label:9s} frame {frame:4d} r = {r:7.3f}  " +
                  "  ".join(f"{r_['variant']} {r_['kernel_ms']} ms" for r_ in rows[-len(variants):]), flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
