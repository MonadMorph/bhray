"""Render the free-fall film: a camera that FALLS into a Kerr black hole.

    uv run --extra gpu python scripts/render_freefall.py                    # 70 s, 1080p, ssaa 2
    uv run --extra gpu python scripts/render_freefall.py --seconds 8 --frames 0:240 --size 960x540 --out out/freefall_test

The camera is released at r0 and falls freely (a timelike geodesic, integrated with the same Hamilton's
equations as the light rays, in ingoing Kerr-Schild coordinates, which are regular through the event horizon and
through one branch of the inner horizon). By default it is a zero-angular-momentum observer (ZAMO) released at
rest; --vphi and --vtheta give it a velocity relative to the ZAMO (fractions of c) in the azimuthal (+ = prograde,
with the hole's rotation) and polar (+ = toward the equator) directions, so that it spirals in. Two things can
then happen that did not for the ZAMO: a prograde camera with a Lz large enough (2 r_- E < a Lz) reaches the
inner horizon on the branch that the ingoing chart does not cover, and the film ends there; and a fast enough
camera never falls in (its turning point is a periapsis outside the horizon), and the film ends at the periapsis. Its orientation is a gyroscope frame, i.e. the
parallel-transported tetrad (--orientation look_at keeps the hole centered instead). The film runs to the
radial turning point, a few 10^-3 M from the ring singularity: the camera cannot reach r = 0 (the Carter
constant is not zero).

Pacing: the film is uniform in FILM time and its clock is the camera's own PROPER time (shown on screen), but
the pace (M of proper time per second of film) changes with the camera's radius: --pace ramps (default) slows the
film down around the ISCO, the ergosurface, the photon region and the two horizons, whose crossings would otherwise
fly by in the last seconds (bhray/pacing.py); --pace uniform keeps one pace for the whole film. The current pace,
the plan of the whole film and a map of the camera's path through the regions (bhray/regions.py, bhray/hud.py) are
drawn on the screen, with a caption at each crossing and a small rear view; --no-hud and --no-rear switch them off.

What is physical: the geodesic, the aberration, the Doppler and gravitational shifts of the disk and of the
stars, the lensing, the blackbody emission of the Novikov-Thorne temperature in a semi-transparent layer of gas
on circular orbits. What is a choice: the temperature scale (--t-peak), the layer (H/r, optical depth, taper),
the procedural stars, the exposure. KNOWN ISSUES (README): rays that leave the ingoing chart (colored black)
and the last stretch next to the ring, which is traced in FP64.

Writes <out>/kerr_freefall.mp4, 4K stills, frames.csv (proper time, radius, outcome fractions per frame) and a
contact sheet. Needs ffmpeg and a CUDA GPU.
"""

import argparse
import csv
import dataclasses
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bhray import color, cpu, disk_model, kerr, regions, trajectory
from bhray.film import ExposureFilter, Film, WhiteBalanceFilter
from bhray.hud import Hud
from bhray.pacing import Pacing
from bhray.video import Overlay, open_encoder

R_OUT = 40.0       # gas only inside this radius (M); the taper makes it negligible well before
INSIDE_FACTOR = 1.05  # a camera closer to the horizon than this (in r / r_+) uses the rules for cameras inside


def tau_at_radius(wl, r_target):
    """Proper time at which the camera is at radius r_target (r decreases monotonically along the whole
    worldline, which ends at the turning point), by bisection."""
    if r_target <= wl.r_min:
        return wl.tau_end
    lo, hi = 0.0, wl.tau_end
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wl.radius(mid) > r_target else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=float, default=0.9, help="spin")
    p.add_argument("--r0", type=float, default=8.0, help="release radius (M)")
    p.add_argument("--incl", type=float, default=80.0, help="release angle from the spin axis (degrees)")
    p.add_argument("--vphi", type=float, default=0.0,
                   help="launch velocity relative to the ZAMO in the azimuthal direction (fraction of c; + = prograde)")
    p.add_argument("--vtheta", type=float, default=0.0,
                   help="launch velocity relative to the ZAMO in the polar direction (fraction of c; + = toward the equator)")
    p.add_argument("--orientation", choices=("gyro", "look_at"), default="gyro")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--ssaa", type=int, default=2)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=90.0, help="length of the film (the last frame is at this time)")
    p.add_argument("--pace", choices=("ramps", "uniform"), default="ramps",
                   help="ramps: slow motion around the regions; uniform: one pace for the whole film")
    p.add_argument("--far-pace", type=float, default=0.0,
                   help="ramps: beyond ~6 M the pace grows as r^this, so a fall from far away moves quickly through the "
                        "approach (0: one cruise pace out there; 2 with --r0 20: at 8 M after 31 s of 90)")
    p.add_argument("--no-hud", action="store_true", help="no map, pace panel or captions of the crossings")
    p.add_argument("--no-rear", action="store_true", help="no rear view picture-in-picture")
    p.add_argument("--rear-size", default=None, help="size of the rear view in pixels (default: a quarter of the frame, e.g. 480x270)")
    p.add_argument("--fov", type=float, default=110.0, help="horizontal field of view (degrees)")
    p.add_argument("--yaw", type=float, default=0.0,
                   help="turn the camera about its up axis by this angle (degrees); 180 looks back at the universe being left behind")
    p.add_argument("--sky-follows-exposure", action="store_true",
                   help="the stars dim and brighten with the automatic exposure (default: they keep their brightness)")
    p.add_argument("--frames", default=None, help="render only frames START:END (a test)")
    p.add_argument("--t-peak", type=float, default=4500.0,
                   help="hottest gas temperature (K) of the PROGRADE disk of this spin: the look. A retrograde disk keeps "
                        "the same mass and accretion rate (the same temperature scale), so it is cooler")
    p.add_argument("--disk-rotation", choices=("prograde", "retrograde"), default="prograde",
                   help="the gas orbits with the hole's spin (prograde) or against it (retrograde: inner edge at the "
                        "retrograde ISCO, 8.72 M for a = 0.9)")
    p.add_argument("--exposure", type=float, default=0.0, help="stops, added to the automatic exposure")
    p.add_argument("--look", choices=tuple(color.LOOKS), default="physical",
                   help="the camera's response (color.py): physical (Reinhard, the colour as it is), or vivid (automatic "
                        "white balance: every observed temperature times one factor, as a global Doppler shift; "
                        "compressed luminance, more saturation, soft highlights; the light itself, a blackbody at g T, "
                        "is the same)")
    p.add_argument("--white-balance", type=float, default=None,
                   help="look: the frame's log-average temperature is scaled to this (K; default: the look's; 0 = off)")
    p.add_argument("--saturation", type=float, default=None, help="look: saturation (default: the look's)")
    p.add_argument("--exposure-mode", choices=("auto", "fixed"), default="auto",
                   help="auto: the exposure follows the light (smoothly, 0.8 s); fixed: the hottest gas at rest is Y = 1")
    p.add_argument("--hold", type=float, default=1.5, help="seconds that the last frame is held while the film fades out")
    p.add_argument("--fp64-below", type=float, default=0.15, help="frames with the camera closer than this radius use FP64")
    p.add_argument("--p-max", type=float, default=1.0e4, help="rays from inside the horizon end as BEYOND above this |p|")
    p.add_argument("--star-width", type=int, default=16384)
    # streaks (decorative pattern carried by the gas at the exact Omega(r); streaks.py), opt-in, and the
    # exact early stops, on by default (they give the same image)
    p.add_argument("--streaks", type=float, default=0.0, help="streak contrast of the disk (sigma of the log flux; 0 = smooth; try 0.8)")
    p.add_argument("--streak-style", choices=("fine", "knots"), default="fine",
                   help="streak look (bhray/streaks.py): fine hairlines, or thick separate knots (try --streaks 1.6 "
                        "--streak-period 40 --slab-h 0.01)")
    p.add_argument("--streak-density", type=float, default=0.5, help="streaks: the density scales as flux^this")
    p.add_argument("--streak-period", type=float, default=100.0, help="streaks: life of a pattern layer (M)")
    p.add_argument("--slab-h", type=float, default=0.05, help="disk thickness H/r (0.02 keeps the streaks sharp at grazing views)")
    # the disk's edges (structs.trace_params; all off by default): the inner edge glows on into the plunging region
    # instead of ending at the ISCO, the outer disk thickens and breaks up instead of ending smoothly
    p.add_argument("--isco-flux", type=float, default=0.0,
                   help="torque at the ISCO (Agol & Krolik 2000): the flux there is this times the peak flux (0: Novikov-Thorne, "
                        "zero at the ISCO; try 0.3). --t-peak stays the hottest gas")
    p.add_argument("--plunge", type=float, default=0.0,
                   help="gas inside the ISCO falls on the ISCO orbit's geodesic (Cunningham 1975) through the event horizon "
                        "to just above the inner one, starting with this inward speed |u^r| (0: no gas there; try 0.08); "
                        "glows only with --isco-flux")
    p.add_argument("--plunge-inflow", type=float, default=0.002,
                   help="plunging gas: the disk's inflow speed at the ISCO, from which its density follows by continuity "
                        "(small: it thins out within a short distance inside the ISCO and is nearly transparent further in)")
    p.add_argument("--plunge-beta", type=float, default=6.0,
                   help="plunging gas: T = T(ISCO) (r / r_ISCO)^this (steep: it glows just inside the ISCO, then fades, "
                        "well below the disk)")
    p.add_argument("--plunge-streaks", type=float, default=0.25,
                   help="plunging gas: streak contrast relative to the disk's, reached by 0.75 r_ISCO (faint spirals)")
    p.add_argument("--streak-grow", type=float, default=0.0,
                   help="the streak contrast grows outward as (1 + this (r / slab_taper)^2): the outer disk breaks up into "
                        "clumps (try 0.35)")
    p.add_argument("--slab-flare", type=float, default=0.0, help="the disk thickens outward as H = slab_h r (r / r_in)^this (try 0.3)")
    p.add_argument("--slab-taper", type=float, default=15.0, help="the disk's optical depth falls off beyond this radius (M)")
    # step size and escape radius (r_escape 300 changes nothing visible)
    p.add_argument("--eps", type=float, default=0.02,
                   help="step size (fraction of r per step) with the camera outside the horizon (measured 2026-12-03, FP32: "
                        "no more pixels off by > 1 level than at 0.01, 2x faster)")
    p.add_argument("--eps-inside", type=float, default=0.01,
                   help="step size with the camera inside (0.02 there: 0.5 %% of the pixels off by > 1 level, against 0.14 %%)")
    p.add_argument("--r-escape", type=float, default=300.0, help="rays end as sky beyond this radius, moving outward")
    p.add_argument("--other-universe", choices=("black", "mirror", "marked"), default="black",
                   help="camera between the horizons, the light that comes across the other horizon (outside the "
                        "chart): black (ended at launch); mirror: traced on into the mirror universe, an identical "
                        "copy of ours; marked: the same, with a cyan line at its edge that glows on its "
                        "side. mirror and marked need the exact stops")
    p.add_argument("--exact-stops", action=argparse.BooleanOptionalAction, default=True,
                   help="end the rays that cannot come back early: falling below the prograde photon orbit, and (camera "
                        "between the horizons) P(r_+) < 0 at launch; the same image, 4-8x faster between the horizons")
    # the GPU does not wait for the host's post-processing
    p.add_argument("--post-queue", type=int, default=3,
                   help="finished frames that may wait for the host's post-processing (on-screen display, encoding) "
                        "while the GPU traces the next ones; 0: no overlap, one frame at a time")
    p.add_argument("--stills", default="auto", help="'auto', 'none', or radii (M) for 4K stills, e.g. 3,1.3,1,0.3")
    p.add_argument("--out", default="out/freefall")
    args = p.parse_args()

    W, H = map(int, args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a = args.a
    r_plus, r_minus = kerr.r_horizon(a), 1.0 - np.sqrt(1.0 - a * a)

    t0 = time.perf_counter()
    # p_max 1e3: a camera that reaches the branch of r_- outside the chart has |p| growing without bound; the film stops
    # while the numbers are still sane (the default of the Worldline, 1e6, would let the last frames be garbage).
    wl = trajectory.Worldline(a, args.r0, args.incl, orientation=args.orientation, v_theta=args.vtheta, v_phi=args.vphi,
                              p_max=1.0e3)
    cross = wl.crossing_times()
    print(f"worldline (a = {a}, r0 = {args.r0} M, {args.incl:g} deg, v_phi = {args.vphi:+g}, v_theta = {args.vtheta:+g}, "
          f"{args.orientation}): tau_end = {wl.tau_end:.4f} M, r_min = {wl.r_min:.2e}, r_+ at tau = {cross['r_plus']}, "
          f"r_- at tau = {cross['r_minus']} ({time.perf_counter() - t0:.1f} s)")
    print(f"  E = {wl.E:.4f}, L_z = {wl.Lz:+.4f}, Q = {wl.Q:.4f}; ended by: {wl.ended_by}")
    if wl.tau_end < 1.0:
        raise SystemExit("the camera moves away from the hole (launch too fast in the tangential direction): nothing to film")
    if not wl.falls_in:
        print(f"  WARNING: the camera does not cross the event horizon: its turning point is a periapsis at r = {wl.r_min:.3f} M; "
              f"the film ends there")
    elif wl.ended_by == "p_max":
        print("  NOTE: the camera reaches the inner horizon on the branch that the ingoing chart does not cover "
              "(momentum blows up): the film ends there, at r = %.4f M" % wl.r_min)
    n_total = int(round(args.seconds * args.fps))
    n_hold = int(round(args.hold * args.fps))
    a_disk = disk_model.disk_spin(a, args.disk_rotation)     # the spin as the gas sees it (-a: retrograde)
    isco = kerr.r_isco(a_disk)
    print(f"disk: {args.disk_rotation}, inner edge at the ISCO r = {isco:.3f} M")
    events = regions.events(wl, a, isco=isco)
    pacing = Pacing(wl, a, args.pace, (n_total - 1) / args.fps, isco=isco, far_slope=args.far_pace)        # the last frame (index n_total - 1) is the end
    taus = pacing.tau_at(np.arange(n_total) / args.fps)
    n_inside = int(np.sum([wl.radius(t) < r_plus for t in taus]))
    print(f"{n_total} frames at {args.fps} fps = {args.seconds:g} s; {n_inside} frames inside the event horizon")
    print("\n".join(pacing.describe(events)))

    unit = disk_model.temperature_unit_for_peak(args.t_peak, a, args.isco_flux)   # fixed by the prograde disk: same Mdot either way
    table = color.blackbody_table()
    t_hot = disk_model.peak_temperature(a_disk, unit, args.isco_flux)
    print(f"hottest gas {t_hot:,.0f} K")
    y_ref = float(table.xyz(np.array([t_hot]))[0, 1])   # hottest gas at rest -> Y = 1
    first, last = (0, n_total) if args.frames is None else map(int, args.frames.split(":"))
    look = color.LOOKS[args.look]
    if args.white_balance is not None:
        look = dataclasses.replace(look, white_balance=args.white_balance or None)
    if args.saturation is not None:
        look = dataclasses.replace(look, saturation=args.saturation)
    print(f"look: {args.look} {look}")
    film = Film(size=(W, H), ssaa=args.ssaa, star_width=args.star_width, streak_style=args.streak_style, look=look)
    print(f"star texture and kernels ready; tracing on {film.tracer.device_name}")
    overlay = Overlay((W, H), args.seconds + args.hold, "bhray", "falling into a Kerr black hole", time_scale=1.0)
    exposure, balance = ExposureFilter(args.fps), WhiteBalanceFilter(args.fps)
    rear_on = not args.no_rear and not args.no_hud
    rear_film, exposure_rear, balance_rear = None, ExposureFilter(args.fps), WhiteBalanceFilter(args.fps)
    if rear_on:
        rw, rh = map(int, args.rear_size.lower().split("x")) if args.rear_size else (W // 4, H // 4)
        rear_film = Film(size=(rw, rh), ssaa=2, star_texture=film.tex, streak_style=args.streak_style, look=look)
    hud = None if args.no_hud else Hud((W, H), a, wl, pacing, events, isco=isco, yaw_deg=args.yaw,
                                       disk_label="gas disk" if args.disk_rotation == "prograde" else "gas disk (retrograde)",
                                       plunging=args.plunge > 0)
    video = out / "kerr_freefall.mp4"
    enc = open_encoder(video, (W, H), args.fps)
    log = open(out / "frames.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["frame", "film_s", "tau_M", "r_M", "pace_M_per_s", "region", "precision", "trace_ms", "escaped", "beyond",
                     "disk_absorbed", "horizon", "failed"])

    launch = (f"from rest at r = {args.r0:g} M" if args.vphi == 0 and args.vtheta == 0 else
              f"from r = {args.r0:g} M, v_phi = {args.vphi:+g} c, v_theta = {args.vtheta:+g} c")

    def yawed(cam, extra=0.0):
        """The camera turned about its up axis e_3 by --yaw (+ extra): forward' = cos(psi) e_1 + sin(psi) e_2, right' = -sin(psi) e_1 + cos(psi) e_2."""
        if args.yaw + extra == 0.0:
            return cam
        psi = np.radians(args.yaw + extra)
        E = cam.tetrad.copy()
        E[1], E[2] = np.cos(psi) * cam.tetrad[1] + np.sin(psi) * cam.tetrad[2], -np.sin(psi) * cam.tetrad[1] + np.cos(psi) * cam.tetrad[2]
        return dataclasses.replace(cam, tetrad=E, e_low=E @ kerr.metric(cam.pos, a))


    def params_for(r):
        inside = r < INSIDE_FACTOR * r_plus
        stops = dict(r_fall=kerr.r_photon_prograde(a), launch_check=bool(r_minus < r < r_plus),
                     mirror=args.other_universe != "black") if args.exact_stops else {}
        return inside, cpu.trace_params(a, disk_mode="slab", r_out=R_OUT, disk_rotation=args.disk_rotation, horizon_margin=-1.0 if inside else 0.01,
                                        p_max=args.p_max if inside else 1.0e30, max_steps=30000 if inside else 100_000,
                                        eps=args.eps_inside if inside else args.eps, r_escape=args.r_escape,
                                        slab_h=args.slab_h, streaks=args.streaks, streak_density=args.streak_density,
                                        streak_period=args.streak_period, streak_grow=args.streak_grow,
                                        slab_flare=args.slab_flare, slab_taper=args.slab_taper, isco_flux=args.isco_flux,
                                        plunge=args.plunge, plunge_beta=args.plunge_beta,
                                        plunge_streaks=args.plunge_streaks, plunge_inflow=args.plunge_inflow, **stops)

    def mirrored_at(r):
        """True if the frame at camera radius r shows the mirror universe."""
        return args.other_universe != "black" and args.exact_stops and r_minus < r < r_plus

    def seam_spin(r):
        return a if args.other_universe == "marked" and mirrored_at(r) else None

    def render(tau, film, filtered=True):
        r = wl.radius(tau)
        inside, params = params_for(r)
        precision = "fp64" if r < args.fp64_below else None
        cam = yawed(wl.frame(tau, film.W * film.ssaa, film.H * film.ssaa, args.fov))
        fields, ms = film.trace(cam, params, unit=unit, precision=precision)
        y, gain = y_ref, 1.0
        if args.exposure_mode == "auto":
            y_auto = film.auto_exposure_slab(fields)
            if filtered:
                y = exposure.update(y_auto)
                gain = exposure.sky_gain() if args.sky_follows_exposure else 1.0
            elif y_auto is not None:
                y = y_auto
        k_frame = film.white_balance(fields)       # None without white balance (or nothing lit)
        k = balance.update(k_frame) if filtered else (k_frame if k_frame is not None else balance.update(None))
        img = film.frame(fields, a_disk, unit, y, exposure=args.exposure, sky_gain=gain, cam=cam, slab=True, failed_black=inside,
                         mirror_seam=seam_spin(r), balance=k)
        st = fields["status"]
        n = st.size
        frac = [float((st == s).sum()) / n for s in (1, 6, 3, 2)] + [float(((st == 4) | (st == 5) | (st == 0)).sum()) / n]
        return img, r, ms, ("fp64" if precision else film.tracer.precision.name), frac

    def render_rear(tau):
        """The rear view (the camera turned by 180 degrees from the film's direction), with its own exposure."""
        r = wl.radius(tau)
        inside, params = params_for(r)
        precision = "fp64" if r < args.fp64_below else None
        cam = yawed(wl.frame(tau, rear_film.W * rear_film.ssaa, rear_film.H * rear_film.ssaa, args.fov), 180.0)
        fields, _ = rear_film.trace(cam, params, unit=unit, precision=precision)
        y = exposure_rear.update(rear_film.auto_exposure_slab(fields)) if args.exposure_mode == "auto" else y_ref
        k = balance_rear.update(rear_film.white_balance(fields))
        return rear_film.frame(fields, a_disk, unit, y, exposure=args.exposure, sky_gain=1.0, cam=cam, slab=True, failed_black=inside,
                               mirror_seam=seam_spin(r), balance=k)

    # Post-processing on its own thread. The GPU part of a frame (trace, shading, glare,
    # 8-bit conversion and the copy to the host) needs nothing from the host's part (on-screen display, captions,
    # encoding, the CSV), so this thread runs the GPU loop and hands finished frames to a worker through a small
    # queue; the worker keeps their order. The host-side objects (hud, overlay, pacing, worldline) are only read
    # after setup. The copy to the host (6 MB per 1080p frame) is not overlapped with the kernels: about 1 ms.
    post_error = []

    def post(item):
        img, rear, t_film, tau, section, lines, row = item
        shown = img if hud is None else hud.apply(img, t_film, tau, rear)
        enc.stdin.write(overlay.apply(shown, t_film, section, lines).tobytes())
        if row is not None:
            writer.writerow(row)

    def post_worker(q):
        while (item := q.get()) is not None:
            if not post_error:
                try:
                    post(item)
                except BaseException as e:        # report in the main thread; keep draining so it never blocks
                    post_error.append(e)

    if args.post_queue > 0:
        post_q = queue.Queue(maxsize=args.post_queue)
        worker = threading.Thread(target=post_worker, args=(post_q,), daemon=True)
        worker.start()

    def submit(item):
        if post_error:
            raise post_error[0]
        if args.post_queue > 0:
            post_q.put(item)
        else:
            post(item)

    t_start = time.perf_counter()
    for k in range(first, last):
        tau = taus[k]
        t_film = k / args.fps
        img, r, ms, prec, frac = render(tau, film)
        rear = render_rear(tau) if rear_on else None
        pos = wl.state(tau)[1:4]
        flags = regions.flags(a, r, (pos[2] / r) ** 2)
        section = regions.label(flags)
        lines = [f"tau = {tau:7.3f} M   r = {r:6.3f} M   a = {a:.2f}",
                 f"free fall {launch} ({args.orientation} frame, "
                 f"{'looking forward' if args.yaw == 0 else f'turned {args.yaw:g} deg about the vertical'})"]
        if mirrored_at(r):     # the caption of the mirror universe (line + caption)
            lines.append(("glowing cyan line: the view into the mirror universe beyond the other horizon"
                          if args.other_universe == "marked" else "part of the view: the mirror universe beyond the other horizon")
                         + "; black: light the coordinates cannot follow")
        elif flags["horizon"]:
            lines.append("black: light that the ingoing coordinates cannot follow (README, known issues)")
        last_img, last_rear, last_tau, last_section, last_lines = img, rear, tau, section, lines
        pace_now = float(pacing.pace_at(t_film))
        row = ([k, f"{t_film:.3f}", f"{tau:.5f}", f"{r:.5f}", f"{pace_now:.4f}", section, prec, f"{ms:.1f}"]
               + [f"{f:.4f}" for f in frac])
        submit((img, rear, t_film, tau, section, lines, row))
        done = k - first + 1
        if done % 60 == 0 or k == last - 1:
            el = time.perf_counter() - t_start
            print(f"  frame {k + 1}/{n_total}  tau = {tau:7.3f}  r = {r:6.3f}  {prec}  {done / el:4.1f} frames/s  "
                  f"ETA {(last - k - 1) * el / done / 60:4.1f} min", flush=True)
    if last == n_total:
        for k in range(n_total, n_total + n_hold):    # hold the last frame while the film fades out
            submit((last_img, last_rear, k / args.fps, last_tau, last_section, last_lines, None))
    if args.post_queue > 0:
        post_q.put(None)
        worker.join()
    if post_error:
        raise post_error[0]
    enc.stdin.close()
    log.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {video} ({video.stat().st_size / 1e6:.0f} MB); non-finite samples replaced by black: {film.nonfinite}")

    if args.stills != "none":
        radii = [2.5, r_plus * 1.02, 0.5 * (r_plus + r_minus), 0.5 * r_minus, 0.1] if args.stills == "auto" \
            else [float(x) for x in args.stills.split(",")]
        big = Film(size=(3840, 2160), ssaa=2, star_texture=film.tex, streak_style=args.streak_style, look=look)
        for rs in radii:
            if rs < wl.r_min:
                print(f"  (no still at r = {rs:.3f}: the camera does not get that close, r_min = {wl.r_min:.3f})")
                continue
            tau = tau_at_radius(wl, rs)
            img, r, ms, prec, frac = render(tau, big, filtered=False)
            Image.fromarray(img).save(out / f"still_r{r:.3f}.png")
            print(f"  still r = {r:.3f} ({prec}, {ms:.0f} ms): escaped {frac[0]:.2f}, beyond {frac[1]:.2f}, disk {frac[2]:.2f}")

    n = max(last - first, 1)
    ids = "+".join(f"eq(n,{int(i * (n - 1) / 7)})" for i in range(8))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f"select='{ids}',scale=640:-1,tile=4x2",
                    "-frames:v", "1", str(out / "contact_sheet.png")], check=True)
    print(f"wrote {out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
