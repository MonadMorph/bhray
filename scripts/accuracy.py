#!/usr/bin/env python
"""Accuracy of the tracer against an FP64 reference, and what it costs.

For each reference scene: trace the reference (FP64, a fine step, a far escape radius), then each candidate
setting (precision, eps, r_escape), and compare the candidate with the reference in three ways:
  1. outcome: the fraction of rays whose outcome (sky, disk, horizon, beyond, ...) differs;
  2. quantities, on the rays with the same outcome: disk radius and g (opaque disk), the sky direction in
     output pixels, the slab's collected light Y (relative) and transmittance (absolute);
  3. image: the finished linear image (supersampled, glare), sRGB-encoded, in 8-bit levels without dither,
     both with the reference's exposure.
and the cost: mean steps per ray and kernel time (CUDA events). One CSV row per (scene, candidate).

For a camera between the horizons it also checks the classification of the rays at launch by the sign of
P(r_+) = E (r_+^2 + a^2) - a L_z against the outcome of the reference.

    uv run --extra gpu python scripts/accuracy.py --out out/accuracy                      # all scenes
    uv run --extra gpu python scripts/accuracy.py --scenes bench,film2600 --out out/accuracy
"""

import argparse
import csv
import socket
import time
from pathlib import Path

import numpy as np

from bhray import camera, color, cpu, disk_model, kerr, trajectory
from bhray.film import Film
from bhray.pacing import Pacing

A = 0.9
T_PEAK = 4500.0                 # hottest gas (K), as in the film
ESCAPED, HORIZON, DISK, MAXSTEPS, BAD, BEYOND = 1, 2, 3, 4, 5, 6
EPS_REF, R_ESCAPE_REF = 0.000625, 1.0e4
R_PLUS = kerr.r_horizon(A)


# ------------------------------------------------------------------ scenes
def static_scene(r, incl, fov, size, r_out):
    W, H = size
    film = Film(size=(W, H), ssaa=1)
    cam = camera.static_camera(r, incl, A, W, H, fov)
    base = dict(disk_mode="sheet", r_out=r_out, horizon_margin=0.01, p_max=1.0e30, max_steps=100_000)
    return dict(film=film, cam=cam, base=base, slab=False, inside=False, fov=fov, W=W, r=r)


_WL = {}


def film_scene(frame, slab_h=0.05):
    """Frame `frame` of the default free-fall film (render_freefall.py: a = 0.9, ZAMO drop from 8 M at 80 deg,
    gyroscope frame, 90 s at 30 fps, pace ramps, 1080p with 2x2 supersampling, fov 110 deg, slab disk to 40 M)."""
    if "wl" not in _WL:
        wl = trajectory.Worldline(A, 8.0, 80.0, orientation="gyro", p_max=1.0e3)
        pacing = Pacing(wl, A, "ramps", (2700 - 1) / 30, isco=kerr.r_isco(A))
        _WL["wl"], _WL["taus"] = wl, pacing.tau_at(np.arange(2700) / 30)
    wl, tau = _WL["wl"], _WL["taus"][frame]
    r = wl.radius(tau)
    inside = r < 1.05 * kerr.r_horizon(A)          # INSIDE_FACTOR of render_freefall.py
    film = Film(size=(1920, 1080), ssaa=2)
    cam = wl.frame(tau, 3840, 2160, 110.0)
    base = dict(disk_mode="slab", r_out=40.0, slab_h=slab_h, horizon_margin=-1.0 if inside else 0.01,
                p_max=1.0e4 if inside else 1.0e30, max_steps=30000 if inside else 100_000)
    return dict(film=film, cam=cam, base=base, slab=True, inside=inside, fov=110.0, W=1920, r=r)


SCENES = {
    "bench": lambda: static_scene(30.0, 80.0, 45.0, (1920, 1080), 25.0),     # the benchmark of bhray bench
    "sky": lambda: static_scene(40.0, 85.0, 50.0, (1280, 720), 15.0),        # scripts/gpu_check.sh: mostly sky
    "film300": lambda: film_scene(300),       # r = 7.8 M, outside
    "film2400": lambda: film_scene(2400),     # r = 1.33 M, between the horizons
    "film2600": lambda: film_scene(2600),     # r = 0.77 M, between the horizons
    # the thin disk of the streak film (slab_h 0.02), where the old midpoint rule capped eps
    "film300t": lambda: film_scene(300, slab_h=0.02),
    "film2400t": lambda: film_scene(2400, slab_h=0.02),
}

# (label, precision, eps, r_escape); eps above slab_h / 4 = 0.0125 is capped for the slab (trace_params)
CANDIDATES = [
    ("fp64 eps.02", "fp64", 0.02, R_ESCAPE_REF),
    ("fp64 eps.01", "fp64", 0.01, R_ESCAPE_REF),
    ("fp64 eps.005", "fp64", 0.005, R_ESCAPE_REF),
    ("fp64 eps.0025", "fp64", 0.0025, R_ESCAPE_REF),
    ("fp64 eps.00125", "fp64", 0.00125, R_ESCAPE_REF),
    ("fp64 default", "fp64", 0.01, 1000.0),                 # today's settings in FP64
    ("fp32 default", "fp32", 0.01, 1000.0),                 # today's settings in FP32 (the film's)
    ("fp32 eps.02", "fp32", 0.02, 1000.0),
    ("fp32 eps.005", "fp32", 0.005, 1000.0),
    ("fp64 resc300", "fp64", 0.01, 300.0),                  # stop earlier, no correction yet
    ("fp64 resc100", "fp64", 0.01, 100.0),
    # the exact early stops: rays falling below the prograde photon orbit (no photon turns back out
    # below it, from Carter's radial potential) and, for a camera between the horizons, rays with
    # P(r_+) < 0 at launch (off the chart)
    ("fp64 stops", "fp64", 0.01, 1000.0, "stops"),
    ("fp32 stops", "fp32", 0.01, 1000.0, "stops"),
    # the slab's old midpoint rule (eps capped at slab_h / 4) against the default, the exact
    # optical depth per step
    ("fp64 midpoint", "fp64", 0.01, 1000.0, {"slab_exact": False}),
    ("fp32 midpoint", "fp32", 0.01, 1000.0, {"slab_exact": False}),
    # coarser steps in FP32 with the new defaults (r_escape 300, exact stops, exact slab)
    ("fp32 new eps.01", "fp32", 0.01, 300.0, "stops"),
    ("fp32 new eps.02", "fp32", 0.02, 300.0, "stops"),
    ("fp32 new eps.03", "fp32", 0.03, 300.0, "stops"),
]


def params_for(sc, eps, r_escape, over=None):
    base = dict(sc["base"])
    if over == "stops":
        r_minus = 1.0 - np.sqrt(1.0 - A * A)
        over = {"r_fall": kerr.r_photon_prograde(A), "launch_check": bool(r_minus < sc["r"] < R_PLUS)}
    base.update(over or {})
    base["max_steps"] = int(base["max_steps"] * max(1.0, 0.01 / eps) * 2)   # the same path length, with a margin
    return cpu.trace_params(A, eps=eps, r_escape=r_escape, **base)


# ------------------------------------------------------------------ tracing and shading
def trace(sc, precision, eps, r_escape, unit, over=None):
    film, cam = sc["film"], sc["cam"]
    params = params_for(sc, eps, r_escape, over)
    fields, ms = film.trace(cam, params, unit=unit, precision=precision)
    cp = film.cp
    keep = {k: fields[k].astype(cp.float64) for k in
            ("status", "steps", "disk_r", "disk_g", "sky_theta", "sky_phi", "acc_y", "trans", "h_err")}
    keep["status"] = fields["status"].astype(cp.int32)
    return fields, keep, ms, params.eps


def image(sc, fields, unit, y_ref):
    """Finished linear image -> sRGB-encoded 8-bit levels (float, no dither)."""
    film = sc["film"]
    lin = film.shade_linear(fields, A, unit, y_ref, cam=sc["cam"], slab=sc["slab"], failed_black=sc["inside"])
    lin = film.add_glare(film.downsample(lin))
    return 255.0 * color.srgb_encode(lin)


# ------------------------------------------------------------------ comparison
def pct(cp, x, q):
    return float(cp.percentile(x, q)) if x.size else float("nan")


def compare(cp, sc, ref, cand, img_ref, img_cand):
    st_r, st_c = ref["status"], cand["status"]
    out = {"outcome_changed": float(cp.mean(st_r != st_c))}
    same = st_r == st_c
    disk = same & (st_r == DISK)
    if not sc["slab"] and int(disk.sum()):
        dr = cp.abs(cand["disk_r"][disk] - ref["disk_r"][disk]) / ref["disk_r"][disk]
        dg = cp.abs(cand["disk_g"][disk] - ref["disk_g"][disk]) / ref["disk_g"][disk]
        out.update(disk_r_p99=pct(cp, dr, 99), disk_r_max=float(dr.max()), disk_g_p99=pct(cp, dg, 99), disk_g_max=float(dg.max()))
    sky = same & (st_r == ESCAPED)
    if int(sky.sum()):
        def unit_vec(f):
            th, ph = f["sky_theta"][sky], f["sky_phi"][sky]
            return cp.stack([cp.sin(th) * cp.cos(ph), cp.sin(th) * cp.sin(ph), cp.cos(th)])
        chord = cp.linalg.norm(unit_vec(cand) - unit_vec(ref), axis=0)
        ang = 2.0 * cp.arcsin(cp.minimum(chord / 2.0, 1.0))
        px = ang / np.radians(sc["fov"] / sc["W"])                    # in output pixels
        out.update(sky_px_p99=pct(cp, px, 99), sky_px_max=float(px.max()))
    if sc["slab"]:
        lit = same & (ref["acc_y"] > 0)
        if int(lit.sum()):
            y_scale = pct(cp, ref["acc_y"][lit], 99)
            dy = cp.abs(cand["acc_y"][lit] - ref["acc_y"][lit]) / cp.maximum(ref["acc_y"][lit], 1e-3 * y_scale)
            out.update(slab_Y_p99=pct(cp, dy, 99), slab_Y_max=float(dy.max()))
        dt = cp.abs(cand["trans"][same] - ref["trans"][same])
        out.update(slab_trans_p99=pct(cp, dt, 99), slab_trans_max=float(dt.max()))
    # the null-condition drift |H| / (p_t^2 + |p|^2) of the candidate's rays that are seen
    # (sky and disk), to compare with the image error (proposed target 1e-4)
    seen = (st_c == ESCAPED) | (st_c == DISK)
    if int(seen.sum()):
        h = cand["h_err"][seen]
        out.update(h_err_p99=pct(cp, h, 99), h_err_max=float(h.max()), h_err_frac_gt1e4=float(cp.mean(h > 1e-4)))
    d = cp.abs(img_cand - img_ref).max(axis=-1)
    out.update(img_p99=pct(cp, d, 99), img_p999=pct(cp, d, 99.9), img_max=float(d.max()),
               img_frac_gt1=float(cp.mean(d > 1.0)))
    return out


def launch_classification(sc, status, steps):
    """Sign of P(r_+) at launch against the reference outcome (cameras between the horizons).

    P = E (r_+^2 + a^2) - a L_z of the physical (future-directed) photon, whose momentum is minus the backward
    ray's: E = p_t and L_z = -p_phi of the backward ray, so P = p_t (r_+^2 + a^2) + a p_phi. Between the horizons
    the backward ray moves outward to r_+; with P > 0 it crosses the black-hole horizon of our exterior (the
    ingoing chart is regular there), with P < 0 it came from the other exterior: off the chart (BEYOND). So the
    rule is one-way: P < 0 => BEYOND; rays with P > 0 enter our exterior and can still end in anything."""
    cam = sc["cam"]
    states, pts = cpu.camera_rays(cam)                    # backward rays: state (t, x, y, z, p_x, p_y, p_z), p_t
    h = np.array([cpu.hamiltonian(states.reshape(-1, 7)[i], pts.reshape(-1)[i], A) for i in (0, states.size // 14)])
    lz = states[..., 1] * states[..., 5] - states[..., 2] * states[..., 4]     # p_phi = x p_y - y p_x
    rp = kerr.r_horizon(A)
    P = pts * (rp * rp + A * A) + A * lz                 # P of the physical photon
    beyond = status == BEYOND
    print(f"  launch classification (H at launch, 2 rays: {h[0]:.1e}, {h[1]:.1e}); P = E (r+^2 + a^2) - a L_z "
          f"of the photon:")
    for name, m in (("P > 0", P > 0), ("P < 0", P < 0), ("P = 0", P == 0)):
        n = int(m.sum())
        counts = {s: int(((status == s) & m).sum()) for s in np.unique(status)}
        print(f"    {name}: {n:9d} rays; outcomes " + ", ".join(f"{s}: {c}" for s, c in counts.items()))
    neg = P < 0
    if neg.any():
        print(f"    rule 'P < 0 => BEYOND': holds on {float(beyond[neg].mean()):.6%} of the P < 0 rays "
              f"({int((neg & ~beyond).sum())} exceptions); stopping them at launch skips "
              f"{float(steps[neg].sum() / steps.sum()):.1%} of the steps of the frame")
    rest = beyond & ~neg
    if rest.any():
        print(f"    BEYOND rays with P > 0 (enter our exterior, then fall to its past horizon): {int(rest.sum())}, "
              f"{float(steps[rest].sum() / steps.sum()):.1%} of the steps")


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", default=",".join(SCENES))
    p.add_argument("--candidates", default=None, help="comma-separated labels (default: all)")
    p.add_argument("--out", default="out/accuracy")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = out / f"accuracy_{socket.gethostname().split('.')[0]}_{stamp}.csv"
    unit = disk_model.temperature_unit_for_peak(T_PEAK, A)
    cands = CANDIDATES if args.candidates is None else [c for c in CANDIDATES if c[0] in args.candidates.split(",")]
    cols = ["scene", "r_cam", "candidate", "precision", "eps", "r_escape", "kernel_ms", "mean_steps", "outcome_changed",
            "disk_r_p99", "disk_r_max", "disk_g_p99", "disk_g_max", "sky_px_p99", "sky_px_max", "slab_Y_p99", "slab_Y_max",
            "slab_trans_p99", "slab_trans_max", "h_err_p99", "h_err_max", "h_err_frac_gt1e4", "img_p99", "img_p999", "img_max",
            "img_frac_gt1"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for name in args.scenes.split(","):
            sc = SCENES[name]()
            cp = sc["film"].cp
            t0 = time.perf_counter()
            f_ref, ref, ms_ref, _ = trace(sc, "fp64", EPS_REF, R_ESCAPE_REF, unit)
            y_ref = sc["film"].auto_exposure_slab(f_ref) if sc["slab"] else sc["film"].auto_y_ref(f_ref, A, unit)
            img_ref = image(sc, f_ref, unit, y_ref)
            st = cp.asnumpy(ref["status"])
            steps_ref = cp.asnumpy(ref["steps"])
            fr = {s: float(np.mean(st == s)) for s in np.unique(st)}
            print(f"== {name}: camera r = {sc['r']:.3f} M, {sc['cam'].width}x{sc['cam'].height} rays; reference fp64 eps "
                  f"{EPS_REF} r_escape {R_ESCAPE_REF:g}: {ms_ref / 1e3:.1f} s, mean steps {float(ref['steps'].mean()):.0f}, "
                  f"outcomes {', '.join(f'{s}: {v:.4f}' for s, v in fr.items())} ({time.perf_counter() - t0:.0f} s)", flush=True)
            w.writerow(dict(scene=name, r_cam=f"{sc['r']:.4f}", candidate="reference", precision="fp64", eps=EPS_REF,
                            r_escape=R_ESCAPE_REF, kernel_ms=f"{ms_ref:.1f}", mean_steps=f"{float(ref['steps'].mean()):.1f}"))
            r_plus, r_minus = kerr.r_horizon(A), 1.0 - np.sqrt(1.0 - A * A)
            if r_minus < sc["r"] < r_plus:
                launch_classification(sc, st, steps_ref)
            del f_ref
            for label, prec, eps, r_esc, *over in cands:
                over = over[0] if over else None
                f_c, cand, ms, eps_eff = trace(sc, prec, eps, r_esc, unit, over)
                img_c = image(sc, f_c, unit, y_ref)
                m = compare(cp, sc, ref, cand, img_ref, img_c)
                row = dict(scene=name, r_cam=f"{sc['r']:.4f}", candidate=label, precision=prec, eps=eps_eff, r_escape=r_esc,
                           kernel_ms=f"{ms:.1f}", mean_steps=f"{float(cand['steps'].mean()):.1f}")
                row.update({k: f"{v:.3e}" for k, v in m.items()})
                w.writerow(row)
                fh.flush()
                print(f"  {label:15s} eps {eps_eff:<8g} {ms:8.1f} ms  steps {float(cand['steps'].mean()):7.0f}  outcome "
                      f"{m['outcome_changed']:.2e}  " + "  ".join(f"{k} {v:.2e}" for k, v in m.items() if k != "outcome_changed"),
                      flush=True)
                del f_c, cand, img_c
            del ref, img_ref
            cp.get_default_memory_pool().free_all_blocks()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
