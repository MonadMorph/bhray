# A streaky, rotating disk seen nearly edge-on, in the spirit of NASA Goddard's 2019 visualization
# (svs.gsfc.nasa.gov/13326). The camera placement, timing and look are choices, not physics.
"""The slab disk with streaks, seen by a camera at rest: the disk turns, the streaks shear.

    uv run --extra gpu python scripts/render_streaks.py                              # 12 s, 1080p, ssaa 2
    uv run --extra gpu python scripts/render_streaks.py --frames 0:1 --stills none   # one test frame
    uv run --extra gpu python scripts/render_streaks.py --sweep --seconds 20         # the camera circles over the poles

Every frame is traced at its own time (TraceParams.streak_t0): the pattern is carried by the gas at its
circular-orbit Omega(r) and evaluated at each sample's emission time (csrc/slab.h, streaks.py), so the rotation,
the shear and the light-travel delays are those of the Kerr geometry; the pattern itself is decorative.
--rate sets how many M of time pass per second of video (the inner edge of the disk at a = 0.9 orbits in 28 M).
--sweep moves the camera on a circle through both poles (like NASA's 360-degree movie) while the disk turns.

Writes <out>/streaks.mp4, a 4K still of the first frame (--stills) and a contact sheet. Needs ffmpeg and a GPU.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bhray import camera, color, cpu, disk_model, kerr
from bhray.film import Film
from bhray.video import open_encoder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spin", type=float, default=0.9)
    p.add_argument("--r", type=float, default=70.0, help="camera radius (M)")
    p.add_argument("--incl", type=float, default=84.0, help="camera angle from the spin axis (deg; 90 = edge-on)")
    p.add_argument("--fov", type=float, default=30.0, help="horizontal field of view (deg)")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--ssaa", type=int, default=2)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--rate", type=float, default=8.0, help="M of time per second of video")
    p.add_argument("--sweep", action="store_true", help="the camera circles once through both poles")
    p.add_argument("--frames", default=None, help="render only frames START:END (a test)")
    p.add_argument("--streaks", type=float, default=0.8, help="streak contrast (sigma of the log flux; 0 = smooth)")
    p.add_argument("--streak-style", choices=("fine", "knots"), default="fine",
                   help="fine hairlines, or thick separate knots (try --streaks 1.6 --streak-period 40 --slab-h 0.01)")
    p.add_argument("--streak-density", type=float, default=0.5)
    p.add_argument("--streak-period", type=float, default=100.0, help="life of a pattern layer (M)")
    p.add_argument("--r-out", type=float, default=25.0, help="gas only inside this radius (M)")
    p.add_argument("--slab-h", type=float, default=0.02,
                   help="thickness H/r (0.02: the streaks stay sharp on the near side; at 0.05 a grazing ray smears them)")
    p.add_argument("--slab-taper", type=float, default=15.0)
    p.add_argument("--t-peak", type=float, default=4500.0, help="hottest gas temperature (K): the look")
    p.add_argument("--exposure", type=float, default=1.0, help="stops (relative to the hottest gas at rest = 1)")
    p.add_argument("--precision", choices=("fp32", "fp64"), default=None)
    p.add_argument("--stills", default="0", help="frame indices for 4K stills, or 'none'")
    p.add_argument("--png-every", type=int, default=0, help="also save every N-th frame as PNG in <out>/frames")
    p.add_argument("--out", default="out/streaks")
    args = p.parse_args()

    W, H = map(int, args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a = args.spin
    n_total = int(round(args.seconds * args.fps))
    first, last = (0, n_total) if args.frames is None else map(int, args.frames.split(":"))
    unit = disk_model.temperature_unit_for_peak(args.t_peak, a)
    y_ref = float(color.blackbody_table().xyz(np.array([disk_model.peak_temperature(a, unit)]))[0, 1])
    print(f"{W}x{H}, ssaa {args.ssaa}, {n_total} frames at {args.fps} fps, {args.rate:g} M per second; "
          f"a = {a}, camera r = {args.r:g} M, incl {args.incl:g} deg; streaks sigma {args.streaks:g}")

    def camera_and_params(k, f):
        t = k / args.fps * args.rate                                # time of the frame (M)
        incl, phi = args.incl, 0.0
        if args.sweep:                                              # through both poles: incl 0..360 deg
            th = (args.incl + 360.0 * k / n_total) % 360.0
            incl, phi = (th, 0.0) if th <= 180.0 else (360.0 - th, np.pi)
            incl = min(max(incl, 0.5), 179.5)                       # the static tetrad is singular on the axis
        cam = camera.static_camera(args.r, incl, a, f.W * f.ssaa, f.H * f.ssaa, args.fov, phi=phi)
        params = cpu.trace_params(a, disk_mode="slab", r_out=args.r_out, slab_h=args.slab_h, slab_taper=args.slab_taper,
                                  streaks=args.streaks, streak_density=args.streak_density,
                                  streak_period=args.streak_period, streak_t0=t,
                                  r_fall=kerr.r_photon_prograde(a),  # exact early stop
                                  r_escape=max(300.0, 2.0 * args.r))  # 300 M (no visible change against 1e4)
        return cam, params, t, incl

    film = Film(size=(W, H), ssaa=args.ssaa, precision=args.precision, streak_style=args.streak_style)
    print(f"tracing on {film.tracer.device_name}, {film.tracer.precision.name}")
    video = out / "streaks.mp4"
    enc = open_encoder(video, (W, H), args.fps)
    t_start, trace_ms = time.perf_counter(), 0.0
    for k in range(first, last):
        cam, params, t, incl = camera_and_params(k, film)
        fields, ms = film.trace(cam, params, unit=unit)
        trace_ms += ms
        frame = film.frame(fields, a, unit, y_ref, exposure=args.exposure, cam=cam, slab=True)
        enc.stdin.write(frame.tobytes())
        if args.png_every and k % args.png_every == 0:
            (out / "frames").mkdir(exist_ok=True)
            Image.fromarray(frame).save(out / "frames" / f"f{k:05d}.png")
        done = k - first + 1
        if done % 60 == 0 or k == last - 1:
            el = time.perf_counter() - t_start
            print(f"  frame {k + 1}/{n_total}  t = {t:6.1f} M  incl {incl:5.1f}  {done / el:4.1f} frames/s  "
                  f"(trace {trace_ms / done:.0f} ms/frame)", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {video}; non-finite samples replaced by black: {film.nonfinite}")

    if args.stills != "none":
        big = Film(size=(3840, 2160), ssaa=2, precision=args.precision, star_texture=film.tex,
                   streak_style=args.streak_style)
        for k in (int(x) for x in args.stills.split(",")):
            cam, params, t, incl = camera_and_params(k, big)
            fields, ms = big.trace(cam, params, unit=unit)
            Image.fromarray(big.frame(fields, a, unit, y_ref, exposure=args.exposure, cam=cam, slab=True)).save(
                out / f"still_f{k:04d}.png")
            print(f"  4K still of frame {k} (t = {t:.1f} M, incl {incl:.1f}): trace {ms:.0f} ms")
            del fields

    n = max(last - first, 1)
    if n >= 8:
        pick = [int(i * (n - 1) / 7) for i in range(8)]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
                        "select='" + "+".join(f"eq(n,{i})" for i in pick) + "',scale=640:-1,tile=4x2",
                        "-frames:v", "1", str(out / "contact_sheet.png")], check=True)
        print(f"wrote {out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
