# A placeholder sky. Real stars (a catalogue or a panorama) would replace this file's
# texture; lookup() would stay.
"""A procedural sky: stars with a Milky-Way-like band, as an equirectangular texture.

Not real data. It exists so that the lensing of a rich sky can be seen: stars
are stretched into arcs near the shadow and the band bends around it. The
direction a ray came from (the record's sky_theta, sky_phi: polar angle from
+z and azimuth) indexes the texture, which is sampled with bilinear filtering.

Texture layout: row v is the polar angle theta = (v + 1/2) pi / H, column u the
azimuth phi = (u + 1/2) 2 pi / W - pi; two float16 channels, premultiplied:
    channel 0: Y0, the luminance of the light (display-linear units, 1 = the brightest star)
    channel 1: Y0 log10(T), T = the temperature of the blackbody that gives the color
so that interpolating between texels averages the temperature weighted by the light.
A moving camera sees every star as a blackbody of temperature g T (g = nu_camera /
nu_source = 1 / p_t, color.py), with the radiance of a blackbody: the color of a star ahead of a
falling camera turns blue and it gets brighter (sky_rgb). Doppler shifts change nothing at g = 1.

The star field is made of
  * point-like stars at random directions, denser near a great circle (the
    "galactic plane"), with magnitudes distributed like N(<m) ~ 10^(0.5 m),
    temperatures ~ 6000 K (log-normal) and so blackbody colors (color.py);
  * a faint diffuse glow along the same plane (the unresolved stars).
Each star is a Gaussian blob a texel or two wide; near the poles the blob is
widened in azimuth so that it stays round on the sky.
"""

import numpy as np

from . import color
from .xp import array_module

# Normal of the "galactic plane" (colatitude 62 degrees, longitude 30 degrees).
_GAL_NORMAL = np.array([np.sin(np.radians(62)) * np.cos(np.radians(30)),
                        np.sin(np.radians(62)) * np.sin(np.radians(30)),
                        np.cos(np.radians(62))])
BAND_WIDTH = np.radians(9.0)  # Gaussian width of the plane in galactic latitude


def _band_weight(direction):
    """Relative star density at unit vectors (n, 3): 0.4 off the plane, up to 3.0 in it."""
    b = np.arcsin(np.clip(direction @ _GAL_NORMAL, -1, 1))
    return 0.4 + 2.6 * np.exp(-0.5 * (b / BAND_WIDTH) ** 2)


def _star_directions(rng, n):
    """n unit vectors distributed with density _band_weight (rejection sampling)."""
    out = []
    count = 0
    while count < n:
        v = rng.normal(size=(2 * n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        keep = rng.random(len(v)) < _band_weight(v) / 3.0
        out.append(v[keep])
        count += keep.sum()
    return np.concatenate(out)[:n]


def make_star_texture(width=16384, n_stars=150_000, seed=7, glow=0.02):
    """Star texture, shape (width // 2, width, 2), float16: (Y0, Y0 log10 T), see above.

    width: texels around the equator (a texel is 360/width degrees: 0.022 degrees
    for 16384); n_stars: number of point stars; glow: peak linear brightness of
    the diffuse band."""
    H, W = width // 2, width
    rng = np.random.default_rng(seed)
    buf = np.zeros((H, W, 2), dtype=np.float32)

    # --- diffuse band, row by row (a chunk of rows at a time)
    phi = (np.arange(W) + 0.5) * (2 * np.pi / W) - np.pi
    gx = _GAL_NORMAL[0] * np.cos(phi) + _GAL_NORMAL[1] * np.sin(phi)
    glow_logT = np.log10(4500.0)  # the diffuse band is a warm 4500 K
    for v0 in range(0, H, 256):
        theta = (np.arange(v0, min(v0 + 256, H)) + 0.5) * (np.pi / H)
        dot = np.sin(theta)[:, None] * gx[None, :] + np.cos(theta)[:, None] * _GAL_NORMAL[2]
        b = np.arcsin(np.clip(dot, -1, 1))
        band = (glow * np.exp(-0.5 * (b / (0.9 * BAND_WIDTH)) ** 2)).astype(np.float32)
        buf[v0:v0 + len(theta), :, 0] += band
        buf[v0:v0 + len(theta), :, 1] += band * glow_logT

    # --- stars
    dirs = _star_directions(rng, n_stars)
    theta = np.arccos(np.clip(dirs[:, 2], -1, 1))
    phi = np.arctan2(dirs[:, 1], dirs[:, 0])
    m_max = 9.0
    u = rng.random(n_stars)
    mag = np.log10(1 + u * (10 ** (0.5 * m_max) - 1)) / 0.5  # N(<m) ~ 10^(0.5 m) on [0, m_max]
    flux = 10 ** (-0.4 * mag)                                 # 1 for the brightest
    amp = 0.9 * flux**0.5                                     # peak linear luminosity (compressed)
    logT = np.log10(np.clip(np.exp(rng.normal(np.log(6000.0), 0.35, n_stars)), 2800.0, 20000.0))

    sig_v = 0.9 + 1.0 * flux**0.25  # texels: bright stars are a little bigger
    cu, cv = (phi + np.pi) * (W / (2 * np.pi)) - 0.5, theta * (H / np.pi) - 0.5
    for i in range(n_stars):
        sv = sig_v[i]
        su = sv / max(np.sin(theta[i]), 0.1)  # round on the sky: wider in azimuth near the poles
        rv, ru = int(np.ceil(3.5 * sv)), int(np.ceil(3.5 * su))
        v0, u0 = int(np.round(cv[i])), int(np.round(cu[i]))
        vs = np.arange(max(v0 - rv, 0), min(v0 + rv + 1, H))
        us = np.arange(u0 - ru, u0 + ru + 1)
        gv = np.exp(-0.5 * ((vs - cv[i]) / sv) ** 2)
        gu = np.exp(-0.5 * ((us - cu[i]) / su) ** 2)
        stamp = (amp[i] * np.outer(gv, gu)).astype(np.float32)
        buf[vs[0]:vs[-1] + 1, us % W, 0] += stamp
        buf[vs[0]:vs[-1] + 1, us % W, 1] += stamp * logT[i]
    return np.clip(buf, 0.0, 6.0e4).astype(np.float16)


def lookup(tex, theta, phi):
    """Bilinear lookup of the texture channels for sky directions (theta, phi): 1-D arrays of
    the same library as tex (NumPy or CuPy). Returns float32 (n, channels). The azimuth
    wraps around; at the poles the rows are clamped."""
    xp = array_module(tex)
    H, W = tex.shape[:2]
    u = (phi + np.pi) * (W / (2 * np.pi)) - 0.5
    v = theta * (H / np.pi) - 0.5
    u0, v0 = xp.floor(u), xp.floor(v)
    fu, fv = (u - u0)[:, None].astype(xp.float32), (v - v0)[:, None].astype(xp.float32)
    iu0 = u0.astype(xp.int64) % W
    iu1 = (iu0 + 1) % W
    iv0 = xp.clip(v0.astype(xp.int64), 0, H - 1)
    iv1 = xp.clip(iv0 + 1, 0, H - 1)
    top = tex[iv0, iu0].astype(xp.float32) * (1 - fu) + tex[iv0, iu1].astype(xp.float32) * fu
    bottom = tex[iv1, iu0].astype(xp.float32) * (1 - fu) + tex[iv1, iu1].astype(xp.float32) * fu
    return top * (1 - fv) + bottom * fv


def sky_rgb(tex, theta, phi, g=None):
    """Linear RGB of the sky seen along directions (theta, phi) by a camera for which the
    light has the frequency ratio g = nu_camera / nu_source (1-D, same length; None = 1).

    A star of luminance Y0 and temperature T is seen as a blackbody of temperature g T:
        XYZ_seen = Y0 XYZ(g T) / Y(T)
    (XYZ(T) from color.BlackbodyTable; the ratio keeps the radiance of a blackbody: I_nu/nu^3
    is invariant). For g = 1 this is Y0 times the color of T at luminance 1."""
    xp = array_module(tex)
    y0, y0logT = lookup(tex, theta, phi).T
    # The temperature is y0logT / y0, meaningless where the light is negligible (the tails of the
    # float16 texture hold rounding noise): there, and in general, keep it within the range of the
    # stars (2800-20000 K, the band 4500 K), so that Y(T) is never zero and the ratios stay finite.
    valid = y0 > 1e-5
    logT = xp.where(valid, y0logT / xp.maximum(y0, 1e-5), np.log10(6000.0))
    logT = xp.clip(logT, np.log10(2500.0), np.log10(40000.0))
    T = 10.0 ** logT.astype(xp.float64)
    table = color.blackbody_table()
    xyz_T = table.xyz(T)
    xyz_g = xyz_T if g is None else table.xyz(T * xp.asarray(g, dtype=xp.float64))
    xyz = xyz_g * (y0.astype(xp.float64) / xyz_T[:, 1])[:, None]
    M = color.XYZ_TO_SRGB
    rgb = xp.stack([M[i, 0] * xyz[:, 0] + M[i, 1] * xyz[:, 1] + M[i, 2] * xyz[:, 2] for i in range(3)], axis=1)
    return xp.maximum(rgb, 0.0).astype(xp.float32)
