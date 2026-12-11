"""The higher-order images of the disk (the "photon rings"), labeled by order.

    uv run python scripts/render_rings.py                                   # a = 0.9, face-on-ish and edge-on, 1200 px
    uv run python scripts/render_rings.py --a 0 --incl 0 --cut-only          # Schwarzschild, on the axis: widths vs e^pi

Image order. Light from the disk can reach the camera directly or after looping around the hole. Count the times a
ray, traced back from the camera, crosses the equatorial plane before it meets the disk: n = 0 is the direct image,
n = 1 the first ring (the light went once more through the plane, behind or under the hole), n = 2 the next, and so
on. Each extra half-orbit near the unstable photon orbits shrinks the image by e^gamma, gamma the Lyapunov exponent
of those orbits; gamma = pi for Schwarzschild, so each ring is ~23 times thinner than the one before (Johnson et al.
2020, doi 10.1126/sciadv.aaz1310; for the thin-disk ring orders: Gralla, Holz & Wald 2019,
doi 10.1103/PhysRevD.100.024018).

How the order is counted (no kernel change): bhray/rings.py (CPU rays advanced a few steps at a time, sign
changes of z counted on the host).

Outputs (in --out): rings_a<a>_incl<incl>.png (physical look | order map; top: the whole view; bottom: a zoom, a second
camera with a narrow field of view turned toward the shadow edge along the cut, so that n = 2 is resolved),
cut_a<a>_incl<incl>.csv (radial cut: angle from the center, order, status, disk radius), and the ring widths printed.
The look: blackbody at g T(r) of the Novikov-Thorne disk, fixed exposure, no glare, sky black.
"""

import argparse
import csv
import dataclasses
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bhray import camera, color, cpu, disk_model, kerr, shade
from bhray.rings import trace_with_order

# order map colors: n = 0, 1, 2, 3, >= 4; sky; shadow (horizon); failed
ORDER_RGB = np.array([[205, 120, 40], [0, 200, 170], [235, 60, 160], [250, 250, 90], [255, 255, 255]], np.uint8)
SKY_RGB, HOLE_RGB, FAIL_RGB = np.array([18, 22, 40], np.uint8), np.array([0, 0, 0], np.uint8), np.array([90, 0, 90], np.uint8)


def order_image(rec, order):
    img = np.empty(rec.shape + (3,), np.uint8)
    img[:] = FAIL_RGB
    img[rec["status"] == cpu.ESCAPED] = SKY_RGB
    img[rec["status"] == cpu.HORIZON] = HOLE_RGB
    disk = rec["status"] == cpu.DISK
    img[disk] = ORDER_RGB[np.minimum(order[disk], 4)]
    return img


def y_ref_of(rec, a, unit):
    """The exposure of shade.physical_image for this record (log-average disk luminance -> KEY), to reuse it."""
    disk = rec["status"] == cpu.DISK
    xyz = color.blackbody_table().xyz(rec["disk_g"][disk] * disk_model.temperature(rec["disk_r"][disk], a, unit))
    lum = xyz[:, 1][xyz[:, 1] > 0]
    return float(np.exp(np.mean(np.log(lum)))) / shade.KEY


def physical(rec, a, unit, exposure, y_ref):
    img = shade.physical_image(rec, a, unit, exposure=exposure, sky_level=0.0, y_ref=y_ref)
    img[rec["status"] == cpu.ESCAPED] = 0
    return img


def legend(img, counts):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    y = 10
    for k, name in enumerate(["n = 0 (direct)", "n = 1", "n = 2", "n = 3", "n >= 4"]):
        d.rectangle([10, y, 28, y + 14], fill=tuple(int(c) for c in ORDER_RGB[k]))
        d.text((34, y + 1), f"{name}: {counts.get(k, 0)} px", fill=(240, 240, 240))
        y += 20
    return np.asarray(im)


def make_cam(args, incl, size, fov, yaw_deg=0.0):
    """Static camera at (r, incl), looking at the hole, turned by yaw_deg toward its +right axis (forward' =
    cos e_1 + sin e_2: exact in the camera's frame)."""
    cam = camera.static_camera(args.r, incl, args.a, size[0], size[1], fov,
                               up=(1.0, 0.0, 0.0) if incl == 0 else (0.0, 0.0, 1.0))
    if yaw_deg == 0.0:
        return cam
    psi = np.radians(yaw_deg)
    E = cam.tetrad.copy()
    E[1] = np.cos(psi) * cam.tetrad[1] + np.sin(psi) * cam.tetrad[2]
    E[2] = -np.sin(psi) * cam.tetrad[1] + np.cos(psi) * cam.tetrad[2]
    return dataclasses.replace(cam, tetrad=E, e_low=E @ kerr.metric(cam.pos, args.a))


def trace_view(args, cam):
    params = cpu.trace_params(args.a, r_out=args.r_out, eps=args.eps)
    states, pts = cpu.camera_rays(cam)
    rec, order = trace_with_order(states.reshape(-1, 7), pts.reshape(-1), params)
    return rec.reshape(cam.height, cam.width), order.reshape(cam.height, cam.width), params


def counts_of(rec, order):
    disk = rec["status"] == cpu.DISK
    c = {k: int(((order == k) & disk).sum()) for k in range(4)}
    c[4] = int(((order >= 4) & disk).sum())
    return c


def render(args, incl, unit, edge):
    a, W = args.a, args.size
    t0 = time.perf_counter()
    rec, order, params = trace_view(args, make_cam(args, incl, (W, W), args.fov))
    print(f"incl {incl:g} deg: {W}x{W} view traced in {time.perf_counter() - t0:.0f} s; pixels per order {counts_of(rec, order)}")
    y_ref = y_ref_of(rec, a, unit)
    phys, omap = physical(rec, a, unit, args.exposure, y_ref), legend(order_image(rec, order), counts_of(rec, order))
    # the zoom: from just inside the shadow edge to past the start of the n = 1 band, along the cut (+right)
    lo, hi = edge["edge"], edge.get("n1_start", edge["edge"] + 0.1)
    zfov = 1.6 * (hi - lo)
    center = lo + 0.4 * zfov
    t0 = time.perf_counter()
    zcam = make_cam(args, incl, (W, W), zfov, yaw_deg=center)
    zrec, zorder, _ = trace_view(args, zcam)
    print(f"  zoom: {zfov:.4f} deg wide around {center:.4f} deg, traced in {time.perf_counter() - t0:.0f} s; "
          f"pixels per order {counts_of(zrec, zorder)}")
    zphys, zomap = physical(zrec, a, unit, args.exposure, y_ref), legend(order_image(zrec, zorder), counts_of(zrec, zorder))
    sheet = np.zeros((2 * W + 60, 2 * W, 3), np.uint8)
    sheet[:W, :W], sheet[:W, W:] = phys, omap
    sheet[W + 60:, :W], sheet[W + 60:, W:] = zphys, zomap
    im = Image.fromarray(sheet)
    d = ImageDraw.Draw(im)
    # where the zoom is, in the whole view (the yaw is along the +right axis: horizontal, to the right of center)
    px_per_deg = (W / 2) / np.degrees(np.arctan(np.tan(np.radians(args.fov / 2))))
    zx, zh = W / 2 + center * px_per_deg, zfov * px_per_deg / 2
    for off in (0, W):
        d.rectangle([off + zx - zh, W / 2 - zh, off + zx + zh, W / 2 + zh], outline=(255, 255, 255))
    d.text((10, W + 8), f"a = {a:g}, camera at rest at r = {args.r:g} M, {incl:g} deg from the spin axis; top: fov "
           f"{args.fov:g} deg; bottom: zoom, fov {zfov:.3f} deg (white box); disk {params.disk_r_in:.2f}-{args.r_out:g} M, opaque sheet",
           fill=(230, 230, 230))
    d.text((10, W + 30), "left: physical look (same fixed exposure in both, no glare, black sky); right: image order n = "
           "crossings of the equatorial plane before the ray meets the disk", fill=(230, 230, 230))
    out = Path(args.out) / f"rings_a{a:g}_incl{incl:g}.png"
    im.save(out)
    print(f"  wrote {out}")


def cut(args, incl):
    """A radial cut through the image: N rays from the center of the view outward, in the direction of the
    camera's +right axis; the width (in angle) of each order's band, and the ratio of successive widths."""
    a = args.a
    n = args.cut_rays
    half = np.radians(args.cut_fov) / 2
    # a 1-row camera whose field of view spans [-half, half]; keep the right half
    cam = camera.static_camera(args.r, incl, a, 2 * n, 1, args.cut_fov, up=(1.0, 0.0, 0.0) if incl == 0 else (0.0, 0.0, 1.0))
    params = cpu.trace_params(a, r_out=args.r_out, eps=args.eps)
    states, pts = cpu.camera_rays(cam)
    states, pts = states.reshape(-1, 7)[n:], pts.reshape(-1)[n:]
    t0 = time.perf_counter()
    rec, order = trace_with_order(states, pts, params)
    u = (2.0 * (np.arange(n, 2 * n) + 0.5) / (2 * n) - 1.0) * np.tan(half)   # pixel coordinate tan(angle)
    ang = np.degrees(np.arctan(u))
    step = ang[1] - ang[0]
    print(f"cut at incl {incl:g} deg: {n} rays, {step * 3600:.3f} arcsec per ray, traced in {time.perf_counter() - t0:.0f} s")
    with open(Path(args.out) / f"cut_a{a:g}_incl{incl:g}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["angle_deg", "order", "status", "disk_r"])
        for k in range(n):
            w.writerow([f"{ang[k]:.9f}", int(order[k]), int(rec["status"][k]), f"{rec['disk_r'][k]:.6f}"])
    disk = rec["status"] == cpu.DISK
    widths = {}
    for k in range(0, 6):
        sel = disk & (order == k)
        if sel.any():
            widths[k] = int(sel.sum()) * step
            idx = np.flatnonzero(sel)
            print(f"  n = {k}: {sel.sum():7d} rays = {widths[k]:.6f} deg wide, from {ang[idx[0]]:.6f} to {ang[idx[-1]]:.6f} deg "
                  f"(disk r {rec['disk_r'][idx].min():.3f}-{rec['disk_r'][idx].max():.3f} M)")
    for k in range(1, 6):
        if k in widths and k + 1 in widths and widths[k + 1] > 0:
            print(f"  width(n = {k}) / width(n = {k + 1}) = {widths[k] / widths[k + 1]:.2f}   (e^pi = {np.exp(np.pi):.2f})")
    hole = np.flatnonzero(rec["status"] == cpu.HORIZON)
    out = {"edge": float(ang[hole[-1]]) if hole.size else 0.0}
    if hole.size:
        print(f"  shadow edge (last horizon ray) at {ang[hole[-1]]:.6f} deg")
    n1 = np.flatnonzero(disk & (order == 1))
    if n1.size:
        out["n1_start"] = float(ang[n1[0]])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=float, default=0.9)
    p.add_argument("--r", type=float, default=100.0, help="camera radius (M), at rest")
    p.add_argument("--incl", default="17,80", help="camera angles from the spin axis (degrees), comma separated")
    p.add_argument("--fov", type=float, default=16.0, help="field of view of the images (degrees)")
    p.add_argument("--size", type=int, default=1200, help="image side in pixels")
    p.add_argument("--r-out", type=float, default=30.0, help="disk outer radius (M)")
    p.add_argument("--eps", type=float, default=0.005, help="step size (fraction of r)")
    p.add_argument("--t-peak", type=float, default=6000.0, help="hottest gas temperature (K): the look")
    p.add_argument("--exposure", type=float, default=0.0, help="stops")
    p.add_argument("--cut-rays", type=int, default=100_000, help="rays in the radial cut")
    p.add_argument("--cut-fov", type=float, default=8.0, help="the cut spans half of this angle (degrees)")
    p.add_argument("--cut-only", action="store_true")
    p.add_argument("--out", default="out/rings")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    unit = disk_model.temperature_unit_for_peak(args.t_peak, args.a)
    print(f"a = {args.a}, ISCO {kerr.r_isco(args.a):.3f} M, r_+ {kerr.r_horizon(args.a):.3f} M, camera r = {args.r} M; "
          f"{cpu.num_threads()} CPU threads")
    for incl in (float(x) for x in args.incl.split(",")):
        edge = cut(args, incl)
        if not args.cut_only:
            render(args, incl, unit, edge)


if __name__ == "__main__":
    main()
