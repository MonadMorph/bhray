# The flight path and the look (temperature scale, exposure) are choices, not physics.
"""Render the demo film of the static-camera renderer: one continuous flight.

    uv run --extra gpu python scripts/render_demo.py                       # 62 s, 1080p, ssaa 3
    uv run --extra gpu python scripts/render_demo.py --size 3840x2160 --ssaa 2 --out out/demo_4k
    uv run --extra gpu python scripts/render_demo.py --seconds 8 --frames 0:48 --out out/demo_test   # a quick test

The flight (times for the default 62 s; --seconds rescales them), a Kerr black
hole with a thin Novikov-Thorne disk, always a camera AT REST (hovering): this is
not a free fall, which is not implemented yet.
    0-14 s   approach: from r = 150 M to 62 M
    14-34 s  orbit: once around the hole while the inclination goes 80 -> 58 -> 86 degrees
    34-48 s  spin: a = 0.9 -> 0 -> 0.99 at r = 58 M (the exposure follows the hottest gas)
    48-62 s  close pass: down to r = 26 M
Light and geometry are physical (Kerr geodesics, Doppler and gravitational shifts,
blackbody emission); the temperature scale (--t-peak) is a free choice of look, and
the stars are a procedural placeholder (stars.py).

Writes <out>/kerr_demo.mp4 (H.264), hero stills (4K) and a contact sheet.
Needs ffmpeg on the PATH and a CUDA GPU.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from bhray import camera, color, cpu, disk_model
from bhray.film import Film
from bhray.video import Overlay, open_encoder

# time (s), spin a, camera radius r (M), inclination (deg), camera azimuth (deg), field of view (deg)
KEYS = [
    (0, 0.90, 150, 84, 0, 34),
    (14, 0.90, 62, 80, 30, 42),
    (24, 0.90, 62, 58, 180, 42),
    (34, 0.90, 62, 86, 390, 42),
    (40, 0.00, 58, 80, 420, 42),
    (48, 0.99, 58, 78, 450, 42),
    (56, 0.90, 34, 76, 520, 50),
    (62, 0.90, 26, 75, 560, 54),
]
SECTIONS = [(0, "APPROACH"), (14, "ORBIT"), (34, "SPIN   a = 0.9 > 0 > 0.99"), (48, "CLOSE PASS")]
R_OUT = 16.0       # sheet: disk outer radius (M); beyond ~12 M the disk is too cool to be seen at these temperatures
R_OUT_SLAB = 40.0  # slab: gas only inside this radius; the optical depth is tiny well before (taper 15 M)


def flight_path(duration):
    """Function t (seconds) -> (a, r, incl, phi_deg, fov), smooth (PCHIP) through KEYS, scaled to duration."""
    k = np.array(KEYS, dtype=float)
    t = k[:, 0] * duration / KEYS[-1][0]
    cols = [k[:, 1], np.log(k[:, 2]), k[:, 3], k[:, 4], k[:, 5]]
    f = [PchipInterpolator(t, c) for c in cols]
    return lambda s: (float(f[0](s)), float(np.exp(f[1](s))), float(f[2](s)), float(f[3](s)), float(f[4](s)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="1920x1080", help="output WIDTHxHEIGHT")
    p.add_argument("--ssaa", type=int, default=3, help="samples per pixel side (rays per frame = pixels x ssaa^2)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=62.0, help="length of the whole flight")
    p.add_argument("--frames", default=None, help="render only frames START:END (a test)")
    p.add_argument("--t-peak", type=float, default=4500.0, help="hottest gas temperature (K) at spin 0.9: the look")
    p.add_argument("--exposure", type=float, default=0.0, help="stops")
    p.add_argument("--precision", choices=("fp32", "fp64"), default=None)
    p.add_argument("--star-width", type=int, default=16384, help="texels around the equator of the star texture")
    p.add_argument("--stills", default="19,33,45,58", help="seconds (of the 62 s flight) for 4K stills, or 'none'")
    p.add_argument("--png-every", type=int, default=0, help="also save every N-th finished frame as PNG in <out>/frames")
    p.add_argument("--disk-rotation", choices=("prograde", "retrograde"), default="prograde",
                   help="the gas orbits with the spin or against it (the temperature scale stays that of the prograde disk)")
    p.add_argument("--disk", choices=("slab", "sheet"), default="slab",
                   help="slab: semi-transparent layer of gas (soft edges); sheet: opaque, zero thickness")
    p.add_argument("--out", default="out/demo")
    args = p.parse_args()

    W, H = map(int, args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_total = int(round(args.seconds * args.fps))
    first, last = (0, n_total) if args.frames is None else map(int, args.frames.split(":"))
    path = flight_path(args.seconds)
    unit = disk_model.temperature_unit_for_peak(args.t_peak, 0.9)  # one accretion model for the whole film
    table = color.blackbody_table()
    print(f"{W}x{H}, ssaa {args.ssaa} ({W * args.ssaa}x{H * args.ssaa} rays/frame), {args.fps} fps, "
          f"{n_total} frames = {args.seconds:g} s, rendering {first}:{last}; hottest gas {args.t_peak:.0f} K at a = 0.9")

    t0 = time.perf_counter()
    film = Film(size=(W, H), ssaa=args.ssaa, precision=args.precision, star_width=args.star_width)
    print(f"star texture and kernels ready in {time.perf_counter() - t0:.0f} s; tracing on {film.tracer.device_name}, "
          f"{film.tracer.precision.name}")
    overlay = Overlay((W, H), args.seconds, "bhray", "Kerr black hole, ray traced on the GPU",
                      time_scale=args.seconds / KEYS[-1][0])
    video = out / "kerr_demo.mp4"
    enc = open_encoder(video, (W, H), args.fps)

    slab = args.disk == "slab"

    def camera_and_params(a, r, incl, phi, fov, f):
        cam = camera.static_camera(r, incl, a, f.W * f.ssaa, f.H * f.ssaa, fov, phi=np.radians(phi))
        return cam, cpu.trace_params(a, r_out=R_OUT_SLAB if slab else R_OUT, disk_mode=args.disk,
                                     disk_rotation=args.disk_rotation)

    def y_ref_for(a):
        """Exposure anchored to the hottest gas of this spin: its rest-frame luminance maps to Y = 1."""
        return float(table.xyz(np.array([disk_model.peak_temperature(disk_model.disk_spin(a, args.disk_rotation), unit)]))[0, 1])

    t_start, trace_ms = time.perf_counter(), 0.0
    for k in range(first, last):
        t = k / args.fps
        a, r, incl, phi, fov = path(t)
        cam, params = camera_and_params(a, r, incl, phi, fov, film)
        fields, ms = film.trace(cam, params, unit=unit)
        trace_ms += ms
        frame = film.frame(fields, disk_model.disk_spin(a, args.disk_rotation), unit, y_ref_for(a), exposure=args.exposure, cam=cam, slab=slab)
        section = [name for start, name in SECTIONS if t >= start * args.seconds / KEYS[-1][0]][-1]
        frame = overlay.apply(frame, t, section, [f"a = {a:.2f}   r = {r:.0f} M   inclination {incl:.0f} deg   "
                                                 "camera at rest (not a free fall)"])
        enc.stdin.write(frame.tobytes())
        if args.png_every and k % args.png_every == 0:
            (out / "frames").mkdir(exist_ok=True)
            Image.fromarray(frame).save(out / "frames" / f"f{k:05d}.png")
        done = k - first + 1
        if done % 60 == 0 or k == last - 1:
            el = time.perf_counter() - t_start
            print(f"  frame {k + 1}/{n_total}  t = {t:5.1f} s  {done / el:4.1f} frames/s  ETA {(last - k - 1) * el / done / 60:4.1f} min  "
                  f"(trace {trace_ms / done:.0f} ms/frame)", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {video} ({video.stat().st_size / 1e6:.0f} MB); non-finite samples replaced by black: {film.nonfinite}")

    if args.stills != "none":
        big = Film(size=(3840, 2160), ssaa=2, precision=args.precision, star_texture=film.tex)
        for s in (float(x) for x in args.stills.split(",")):
            a, r, incl, phi, fov = path(s * args.seconds / KEYS[-1][0])
            cam, params = camera_and_params(a, r, incl, phi, fov, big)
            fields, ms = big.trace(cam, params, unit=unit)
            Image.fromarray(big.frame(fields, a, unit, y_ref_for(a), exposure=args.exposure, cam=cam, slab=slab)).save(
                out / f"still_{s:04.1f}s.png")
            print(f"  still at {s:g} s: a = {a:.2f}, r = {r:.0f}, incl = {incl:.0f} ({ms:.0f} ms trace)")
            del fields

    n = max(last - first, 1)
    pick = ",".join(str(int(i * (n - 1) / 7)) for i in range(8))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
                    f"select='" + "+".join(f"eq(n,{i})" for i in pick.split(",")) + "',scale=640:-1,tile=4x2",
                    "-frames:v", "1", str(out / "contact_sheet.png")], check=True)
    print(f"wrote {out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
