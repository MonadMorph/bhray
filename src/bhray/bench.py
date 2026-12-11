"""Command line: time the backends and GPU kernel variants on one frame.

    uv run bhray bench --size 1280x720 --spin 0.9                  # CPU
    uv run bhray bench --backend gpu --size 1920x1080 --repeat 5   # all GPU kernels

Also prints the SIMT efficiency predicted from the per-pixel step counts:
a warp runs until its slowest ray ends, so with one ray per thread

    efficiency = (sum of steps) / (sum over warps of 32 * max steps in the warp)

for a given assignment of pixels to warps (rows of 32 for the naive kernel,
8x4 tiles for the tiled one). Persistent and wavefront kernels aim at 1.
"""

import time

import numpy as np

from . import cpu, render


def simt_efficiency(steps, layout):
    """Predicted fraction of useful lane-steps. steps: (H, W) step counts.
    layout: "rows" (32 consecutive pixels in row-major order) or "tiles" (8x4)."""
    steps = np.asarray(steps, dtype=np.float64)
    if layout == "rows":
        flat = steps.ravel()
        flat = np.concatenate([flat, np.zeros(-len(flat) % 32)])
        warps = flat.reshape(-1, 32)
    elif layout == "tiles":
        h, w = steps.shape
        padded = np.zeros((h + (-h % 4), w + (-w % 8)))
        padded[:h, :w] = steps
        hh, ww = padded.shape
        warps = padded.reshape(hh // 4, 4, ww // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 32)
    else:
        raise ValueError(layout)
    return warps.sum() / (32 * warps.max(axis=1)).sum()


def add_arguments(p):
    render.add_scene_arguments(p)
    p.set_defaults(exact_stops=False, r_escape=1000.0)   # comparable with the 2026-11-29 baseline; --exact-stops to time them
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    render.add_precision_argument(p)
    p.add_argument("--kernels", default="naive,tiled,persistent,wavefront",
                   help="GPU kernels to time, comma-separated")
    p.add_argument("--repeat", type=int, default=3, help="timed runs per kernel (best is kept)")


def bench(args):
    render.check_precision(args)
    cam, params = render.scene(args)
    n = cam.width * cam.height
    print(f"{cam.width}x{cam.height}, spin {args.spin}, camera r = {args.r}, "
          f"incl = {args.incl} deg, disk {'off' if args.no_disk else 'on'}, eps {args.eps}")

    if args.backend == "cpu":
        best, rec = np.inf, None
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            rec = cpu.trace_image(cam, params)
            best = min(best, time.perf_counter() - t0)
        print(f"CPU, {cpu.num_threads()} threads: {best * 1000:9.1f} ms  {n / best / 1e6:7.3f} Mrays/s")
    else:
        from . import gpu

        tr = gpu.tracer(args.precision)
        print(f"GPU {tr.device_name} ({tr.n_sm} SMs), {tr.precision.name}")
        rec = None
        for kernel in args.kernels.split(","):
            r, _ = tr.trace_image(cam, params, kernel)  # warm-up
            best = min(tr.trace_image(cam, params, kernel)[1] for _ in range(args.repeat))
            if rec is None:
                rec = r
            agree = np.mean(r["status"] == rec["status"])
            print(f"  {kernel:10s} {best:9.1f} ms  {n / best / 1e3:7.3f} Mrays/s  "
                  f"(status agrees with first kernel on {agree:.4%} of pixels)")

    render.summarize(rec)
    for layout in ("rows", "tiles"):
        print(f"predicted SIMT efficiency, warps as {layout:5s}: "
              f"{simt_efficiency(rec['steps'], layout):.3f}")
