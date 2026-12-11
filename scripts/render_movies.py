"""Render demo movies (mp4 + gif) with the static-camera renderer.

    uv run --extra gpu python scripts/render_movies.py                  # all four
    uv run --extra gpu python scripts/render_movies.py --which incl,spin --frames 60 --size 640x360

Movies (written to out/movies/<name>.mp4 and .gif):
  incl      the camera moves from nearly edge-on to nearly face-on and back
            (spin 0.9, r = 40 M): the disk's far side is lensed over the hole
  spin      the spin grows from 0 to 0.99 and back, camera fixed (r = 30 M):
            the disk's inner edge (ISCO) moves in and the shadow flattens
  approach  static cameras at smaller and smaller radius, r = 90 -> 20 M and
            back. NOT an infall: a static observer needs ever more thrust
            to hover; the falling camera is not implemented yet.
  rotate    camera fixed; the pattern on the disk rotates with the gas
            (Omega = 1/(r^1.5 + a)). The rays do not change, so they are
            traced ONCE and only the coloring is repeated for every frame.

Every frame is traced on the GPU (kernel "tiled") if CuPy sees one, otherwise on
the CPU (slow). Needs ffmpeg on the PATH.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bhray import camera, cpu, shade


def tracer(precision=None):
    """Function (cam, params) -> per-pixel record, on the GPU if there is one."""
    from bhray import gpu

    if gpu.available():
        tr = gpu.tracer(precision)
        print(f"tracing on GPU {tr.device_name}, {tr.precision.name}")
        return lambda cam, params: tr.trace_image(cam, params, "tiled")[0]
    print(f"no GPU: tracing on the CPU, {cpu.num_threads()} threads (slow)")
    return cpu.trace_image


def loop01(k, n):
    """0 -> 1 -> 0 over n frames, smooth; frame n would equal frame 0 (seamless loop)."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)


def label(img, lines):
    """White text with a black outline, top left."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(14, img.shape[0] // 28))
    y = 8
    for text in lines:
        d.text((10, y), text, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        y += font.size + 4
    return np.asarray(im)


def encode(frames, path, fps, gif_width):
    """frames: list of (H, W, 3) uint8. Writes path.mp4 (H.264) and path.gif."""
    h, w, _ = frames[0].shape
    raw = b"".join(f.tobytes() for f in frames)
    src = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    mp4 = src + ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "18", "-movflags", "+faststart", f"{path}.mp4"]
    gif = src + ["-vf", f"scale={gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];"
                        "[b][p]paletteuse=dither=bayer:bayer_scale=5", "-loop", "0", f"{path}.gif"]
    for cmd in (mp4, gif):
        subprocess.run(cmd, input=raw, check=True)


# Each movie: a function (k, n) -> (camera args, spin, label lines), or the special "rotate".
def movie_incl(k, n, size):
    s = loop01(k, n)
    a, r, incl, fov = 0.9, 40.0, 88.0 - 78.0 * s, 50.0
    return dict(a=a, r=r, incl=incl, fov=fov, r_out=15.0), [
        "Kerr black hole, spin a = 0.90", f"camera at rest, r = {r:.0f} M, inclination {incl:4.1f} deg"]


def movie_spin(k, n, size):
    a = 0.99 * loop01(k, n)
    r, incl, fov = 30.0, 78.0, 40.0
    return dict(a=a, r=r, incl=incl, fov=fov, r_out=15.0), [
        f"spin a = {a:4.2f}", f"camera at rest, r = {r:.0f} M, inclination {incl:.0f} deg"]


def movie_approach(k, n, size):
    s = loop01(k, n)
    r = float(np.exp(np.log(90.0) - (np.log(90.0) - np.log(20.0)) * s))
    a, incl, fov = 0.9, 80.0, 50.0
    return dict(a=a, r=r, incl=incl, fov=fov, r_out=15.0), [
        "spin a = 0.90, static cameras (NOT a free fall)", f"camera at rest, r = {r:5.1f} M, inclination {incl:.0f} deg"]


CAMERA_MOVIES = {"incl": movie_incl, "spin": movie_spin, "approach": movie_approach}


def render_camera_movie(name, trace, args):
    width, height = map(int, args.size.lower().split("x"))
    frames, t0 = [], time.perf_counter()
    for k in range(args.frames):
        scene, lines = CAMERA_MOVIES[name](k, args.frames, args.size)
        cam = camera.static_camera(scene["r"], scene["incl"], scene["a"], width, height, scene["fov"])
        params = cpu.trace_params(scene["a"], r_out=scene["r_out"])
        rec = trace(cam, params)
        bad = np.count_nonzero((rec["status"] == cpu.MAXSTEPS) | (rec["status"] == cpu.BAD) | (rec["status"] == cpu.RUNNING))
        if bad:
            print(f"  warning: frame {k}: {bad} pixels failed (magenta)")
        frames.append(label(shade.debug_image(rec, params.disk_r_in), lines))
        if k % 20 == 0:
            print(f"  {name}: frame {k + 1}/{args.frames}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    return frames


def render_rotate(trace, args, t_total=120.0):
    """One trace, then one coloring per frame, the disk pattern at observer time t."""
    width, height = map(int, args.size.lower().split("x"))
    a, r, incl, fov = 0.9, 30.0, 75.0, 40.0
    cam = camera.static_camera(r, incl, a, width, height, fov)
    params = cpu.trace_params(a, r_out=15.0)
    t0 = time.perf_counter()
    rec = trace(cam, params)
    print(f"  rotate: traced once in {time.perf_counter() - t0:.1f} s; now {args.frames} colorings", flush=True)
    frames = []
    for k in range(args.frames):
        t = t_total * k / args.frames
        img = shade.debug_image(rec, params.disk_r_in, spin=a, t=t)
        frames.append(label(img, ["spin a = 0.90, rotating disk pattern", f"camera at rest, r = {r:.0f} M, incl {incl:.0f} deg, t = {t:5.1f} M"]))
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--which", default="incl,spin,approach,rotate", help="comma-separated: incl, spin, approach, rotate")
    p.add_argument("--size", default="960x540", help="WIDTHxHEIGHT of the mp4")
    p.add_argument("--frames", type=int, default=120, help="frames per movie")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--gif-width", type=int, default=480, help="width of the gif in pixels")
    p.add_argument("--out", default="out/movies", help="output directory")
    p.add_argument("--precision", choices=("fp32", "fp64"), default=None,
                   help="GPU precision (default: $BHRAY_PRECISION, else fp32)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trace = tracer(args.precision)
    for name in args.which.split(","):
        t0 = time.perf_counter()
        print(f"{name}:")
        frames = render_rotate(trace, args) if name == "rotate" else render_camera_movie(name, trace, args)
        encode(frames, str(out / name), args.fps, args.gif_width)
        Image.fromarray(frames[len(frames) // 2]).save(out / f"{name}_mid.png")
        print(f"  wrote {out / name}.mp4 and .gif ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
