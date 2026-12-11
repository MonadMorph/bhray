"""Turning the per-pixel record into an image.

Only a debug look for now, made to check the geometry by eye:
  * sky: a checkerboard in (theta, phi), 10 degrees per square, bluish in the
    northern hemisphere (theta < 90 deg) and brownish in the southern one;
  * disk: orange checkerboard in (r, phi), brightness scaled by g^4 (the
    bolometric Doppler + gravitational factor), so the approaching side is
    brighter;
  * horizon: black; failed rays (step limit or NaN): magenta.
Physical colors (blackbody at g T(r), tone mapping) come later.
"""

import numpy as np

from . import color, cpu, disk_model


def debug_image(rec, r_in, spin=None, t=0.0, sense=1.0):
    """rec: per-pixel record (H, W). Returns an (H, W, 3) uint8 image.

    With spin=None the disk pattern is static. With a spin a, the pattern is
    painted on the gas, which circles with Omega(r) = s/(r^{3/2} + s a) (s = sense: +1 prograde,
    -1 retrograde): the
    camera at observer time t sees a disk pixel as it was at the emission
    time t + t_end (t_end < 0 is stored by the backward ray), so the pattern
    azimuth is phi - Omega (t + t_end). Kerr-Schild t and phi differ from
    Boyer-Lindquist only by functions of r, which shift the pattern by a
    fixed amount at each radius and do not change its rotation rate."""
    h, w = rec.shape
    img = np.zeros((h, w, 3))
    st = rec["status"]

    # Sky checkerboard.
    sky = st == cpu.ESCAPED
    th, ph = rec["sky_theta"][sky], rec["sky_phi"][sky]
    sq = np.radians(10.0)
    check = (np.floor(th / sq) + np.floor((ph + np.pi) / sq)).astype(int) % 2
    north = th < np.pi / 2
    colors = np.where(
        north[:, None],
        np.where(check[:, None] == 0, [0.80, 0.85, 1.00], [0.20, 0.25, 0.55]),
        np.where(check[:, None] == 0, [1.00, 0.90, 0.75], [0.45, 0.30, 0.15]),
    )
    img[sky] = colors

    # Disk: checkerboard in (r, phi), brightness from g^4 (soft-clipped).
    disk = st == cpu.DISK
    r, phi, g = rec["disk_r"][disk], rec["disk_phi"][disk], rec["disk_g"][disk]
    if spin is not None:
        phi = phi - sense * (t + rec["t_end"][disk]) / (r**1.5 + sense * spin)
    check = (np.floor((r - r_in) / 2.0) + np.floor((phi + np.pi) / (np.pi / 6))).astype(int) % 2
    base = np.where(check[:, None] == 0, [1.0, 0.65, 0.25], [0.75, 0.35, 0.10])
    b = g**4
    img[disk] = base * np.clip(2 * b / (1 + b), 0, 1.3)[:, None]

    # Failures.
    img[(st == cpu.MAXSTEPS) | (st == cpu.BAD)] = [1.0, 0.0, 1.0]

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# Defaults of the physical look (first guesses at a dark, uncluttered frame; choices, not physics).
DEFAULT_EXPOSURE = 0.0    # stops relative to the automatic level
DEFAULT_SKY_LEVEL = 0.08  # brightness of the placeholder checkerboard sky, so that the shadow blends into it
KEY = 0.18                # the log-average luminance of the disk is shown as middle grey (Reinhard et al. 2002)


def physical_image(rec, a, t_unit, exposure=DEFAULT_EXPOSURE, sky_level=DEFAULT_SKY_LEVEL, y_ref=None, slab=False):
    """Like debug_image, but the disk is a thin Novikov-Thorne disk seen in its own light.

    For each disk pixel: the gas at radius r has temperature T(r) (disk_model),
    the light reaches the camera with frequency ratio g, so the camera sees a
    blackbody of temperature g T(r) (color.py). Its XYZ is then tone mapped to
    sRGB.

      a         the disk spin (disk_model.disk_spin: the spin, or minus the spin for a retrograde
                disk; it only sets T(r));  t_unit: temperature scale (disk_model.temperature_unit or
                temperature_unit_for_peak)
      exposure  stops relative to the automatic level, +1 doubles the brightness
      y_ref     the disk luminance that maps to 1 before tone mapping. None (automatic
                exposure): chosen so that the log-average luminance exp(mean(ln Y)) of
                this frame's disk becomes KEY = 0.18, as in Reinhard et al. (2002). The
                picture is then equally exposed whatever the temperature scale, and
                bright spots (the Doppler-boosted side) roll off toward white. Pass a
                fixed number for a movie so that the brightness does not flicker.
      sky_level the placeholder checkerboard sky (not physical) is dimmed by this
                factor so that the disk, which is bright, stands out.
      slab      the record comes from the semi-transparent disk (disk_mode 1): the disk light is the XYZ the
                ray collected (acc_*), tone mapped, and the sky is seen through the gas with weight trans.
    Sky, horizon and failed rays keep the debug colors."""
    img = debug_image(rec, 0.0).astype(float) / 255.0
    img[rec["status"] == cpu.ESCAPED] *= sky_level
    if slab:
        sky = rec["status"] == cpu.ESCAPED
        img[sky] *= rec["trans"][sky][:, None]
        xyz = np.stack([rec["acc_x"], rec["acc_y"], rec["acc_z"]], axis=-1)
        lit = xyz[..., 1] > 0
        if lit.any():
            if y_ref is None:
                y_ref = np.exp(np.mean(np.log(xyz[..., 1][lit]))) / KEY
            img[lit] = np.clip(img[lit] + color.tone_map(xyz[lit], y_ref, exposure), 0.0, 1.0)
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    disk = rec["status"] == cpu.DISK
    if disk.any():
        t_obs = rec["disk_g"][disk] * disk_model.temperature(rec["disk_r"][disk], a, t_unit)
        xyz = color.blackbody_table().xyz(t_obs)
        if y_ref is None:
            lum = xyz[:, 1][xyz[:, 1] > 0]
            y_ref = np.exp(np.mean(np.log(lum))) / KEY if lum.size else 1.0
        img[disk] = color.tone_map(xyz, y_ref, exposure)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
