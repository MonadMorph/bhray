"""Command line: render one frame from a static camera (the falling camera later).

    uv run bhray render --spin 0 --r 30 --incl 80 --size 640x360 --out out/frame.png
    uv run bhray render --backend gpu --kernel tiled ...

Writes the PNG and the per-pixel record (same name, .npz) for analysis and
re-coloring, and prints a summary (time, ray outcomes, steps, H error).
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import camera, color, cpu, disk_model, kerr, shade


def add_scene_arguments(p):
    """Options that define the frame (shared with `bhray bench`)."""
    p.add_argument("--spin", type=float, default=0.0, help="spin a/M in [0, 1)")
    p.add_argument("--r", type=float, default=30.0, help="camera radius (units of M)")
    p.add_argument("--incl", type=float, default=80.0,
                   help="camera angle from the spin axis in degrees (90 = disk plane)")
    p.add_argument("--fov", type=float, default=40.0, help="horizontal field of view, degrees")
    p.add_argument("--size", default="640x360", help="WIDTHxHEIGHT in pixels")
    p.add_argument("--no-disk", action="store_true", help="leave out the accretion disk")
    p.add_argument("--r-out", type=float, default=20.0, help="disk outer radius")
    p.add_argument("--eps", type=float, default=0.01, help="step size: fraction of r per step")
    # the escape radius: 300 M for render (measured: no visible change against 1e4),
    # 1000 M for bench (comparable with the 2026-11-29 baseline)
    p.add_argument("--r-escape", type=float, default=None,
                   help="rays end as sky beyond this radius, moving outward (default: 300 for render, 1000 for bench)")
    p.add_argument("--disk", choices=("sheet", "slab"), default="sheet",
                   help="sheet: opaque, zero thickness; slab: semi-transparent layer of gas (needs --look physical)")
    p.add_argument("--slab-h", type=float, default=0.05, help="slab: thickness H/r")
    p.add_argument("--slab-tau", type=float, default=100.0, help="slab: vertical optical depth at the inner edge")
    p.add_argument("--slab-slope", type=float, default=1.5, help="slab: optical depth falls as r^-slope")
    p.add_argument("--slab-taper", type=float, default=15.0, help="slab: outer taper radius (optical depth x exp(-(r/taper)^4))")
    p.add_argument("--slab-flare", type=float, default=0.0, help="slab: H/r grows as (r/r_in)^flare")
    p.add_argument("--disk-rotation", choices=("prograde", "retrograde"), default="prograde",
                   help="the gas orbits with the spin (prograde) or against it (retrograde; inner edge at the retrograde ISCO)")
    # the streaks of the slab disk (decorative pattern, exact rotation; streaks.py)
    p.add_argument("--streaks", type=float, default=0.0,
                   help="slab: streak contrast, the sigma of the log flux of a pattern carried by the gas (0 = smooth disk; try 0.8)")
    p.add_argument("--streak-density", type=float, default=0.5, help="slab streaks: the density scales as flux^this")
    p.add_argument("--streak-period", type=float, default=100.0, help="slab streaks: life of a pattern layer (M)")
    p.add_argument("--streak-time", type=float, default=0.0, help="slab streaks: the time of the frame (M)")
    # the exact early stop is on by default for `render` (it gives the same image);
    # `bench` keeps it off so its timings stay comparable with the 2026-11-29 baseline
    p.add_argument("--exact-stops", action=argparse.BooleanOptionalAction, default=None,
                   help="end the rays that fall below the prograde photon orbit (they cannot come back): the same "
                        "image, fewer steps (default: on for render, off for bench)")


def add_precision_argument(p):
    """--precision for commands that can run on the GPU (shared with `bhray bench`)."""
    p.add_argument("--precision", choices=("fp32", "fp64"), default=None,
                   help="GPU floating-point precision (default: $BHRAY_PRECISION, else fp32). "
                        "The CPU backend is always fp64.")


def check_precision(args):
    if args.backend == "cpu" and args.precision == "fp32":
        raise SystemExit("the CPU backend is fp64 only; use --backend gpu for --precision fp32")


def scene(args):
    """(camera, trace params) from the scene options."""
    width, height = map(int, args.size.lower().split("x"))
    cam = camera.static_camera(args.r, args.incl, args.spin, width, height, args.fov)
    params = cpu.trace_params(args.spin, disk=not args.no_disk, r_out=args.r_out, eps=args.eps, r_escape=max(args.r_escape, 2.0 * args.r), disk_mode=args.disk,
                              slab_h=args.slab_h, slab_tau=args.slab_tau, slab_slope=args.slab_slope,
                              slab_taper=args.slab_taper, slab_flare=args.slab_flare, disk_rotation=args.disk_rotation,
                              streaks=args.streaks, streak_density=args.streak_density,
                              streak_period=args.streak_period, streak_t0=args.streak_time,
                              r_fall=kerr.r_photon_prograde(args.spin) if args.exact_stops else 0.0)
    return cam, params


def add_arguments(p):
    add_scene_arguments(p)
    p.set_defaults(exact_stops=True, r_escape=300.0)
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--kernel", default="naive",
                   help="GPU kernel: naive, tiled, persistent or wavefront")
    add_precision_argument(p)
    p.add_argument("--out", default="out/frame.png", help="output PNG path")
    p.add_argument("--look", choices=("debug", "physical"), default="debug",
                   help="debug: checkerboard disk, brightness g^4; physical: Novikov-Thorne disk, "
                        "blackbody colors at g T(r), tone mapped")
    p.add_argument("--mass", type=float, default=4.0e6,
                   help="physical look: black-hole mass in solar masses (sets the temperature scale; "
                        "a placeholder of the order of Sgr A*)")
    p.add_argument("--mdot", type=float, default=0.1,
                   help="physical look: accretion rate in Eddington units (placeholder)")
    p.add_argument("--t-peak", type=float, default=None,
                   help="physical look: set the hottest gas temperature in K of the PROGRADE disk of this spin, instead of "
                        "using mass and rate (a retrograde disk keeps that scale and is cooler)")
    p.add_argument("--exposure", type=float, default=shade.DEFAULT_EXPOSURE,
                   help="physical look: brightness in stops relative to the automatic level (default %(default)s)")
    p.add_argument("--sky-level", type=float, default=shade.DEFAULT_SKY_LEVEL,
                   help="physical look: brightness of the checkerboard sky, 0 = black (default %(default)s)")


def summarize(rec):
    """Print ray outcomes, steps and the H error of a per-pixel record."""
    n = rec.size
    for code, name in cpu.STATUS_NAMES.items():
        k = np.count_nonzero(rec["status"] == code)
        if k:
            print(f"  {name:9s} {k / n:6.1%}")
    print(f"steps per ray: mean {rec['steps'].mean():.0f}, max {rec['steps'].max()}")
    # Horizon rays are left out: they lose accuracy as |p| blows up near r_+,
    # but they are black whatever happens (see tests/test_geodesic.py).
    lit = (rec["status"] == cpu.ESCAPED) | (rec["status"] == cpu.DISK)
    if lit.any():
        print(f"max relative |H| at the end of sky/disk rays: {rec['h_err'][lit].max():.2e}")


def render(args):
    check_precision(args)
    cam, params = scene(args)
    a_disk = disk_model.disk_spin(args.spin, args.disk_rotation)   # the spin as the gas sees it (-a: retrograde)
    unit = None
    if args.look == "physical":
        unit = (disk_model.temperature_unit_for_peak(args.t_peak, args.spin) if args.t_peak
                else disk_model.temperature_unit(args.mass, args.mdot))
    if params.disk_mode == 1:
        if unit is None:
            raise SystemExit("--disk slab needs --look physical (the gas temperature needs a scale: --t-peak or --mass/--mdot)")
        temp_table = disk_model.kernel_temperature_table(a_disk, unit, params.disk_r_in, params.disk_r_out)

    if args.backend == "cpu":
        if params.disk_mode == 1:
            cpu.set_slab_tables(temp_table, color.kernel_xyz_table())
        t0 = time.perf_counter()
        rec = cpu.trace_image(cam, params)
        elapsed = time.perf_counter() - t0
        where = f"CPU, {cpu.num_threads()} threads"
    else:
        from . import gpu

        tr = gpu.tracer(args.precision)  # compiles the kernels on first use
        if params.disk_mode == 1:
            tr.set_slab_tables(temp_table)
        rec, ms = tr.trace_image(cam, params, args.kernel)
        elapsed = ms / 1000
        where = f"GPU {tr.device_name}, kernel {args.kernel}, {tr.precision.name}"

    if args.look == "physical":
        img = shade.physical_image(rec, a_disk, unit, args.exposure, args.sky_level, slab=params.disk_mode == 1)
        print(f"physical look: hottest gas {disk_model.peak_temperature(a_disk, unit):,.0f} K "
              f"({args.disk_rotation} disk from the ISCO r = {params.disk_r_in:.2f} to {args.r_out:g} M)")
    else:
        img = shade.debug_image(rec, params.disk_r_in)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out)
    np.savez_compressed(out.with_suffix(".npz"), record=rec, e_low=cam.e_low, pos=cam.pos)

    print(f"{cam.width}x{cam.height}, spin {args.spin}, camera r = {args.r}, incl = {args.incl} deg")
    print(f"traced in {elapsed:.3f} s on {where} ({rec.size / elapsed:,.0f} rays/s)")
    summarize(rec)
    print(f"wrote {out} and {out.with_suffix('.npz')}")
