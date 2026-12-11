"""The regions around a Kerr black hole (units G = c = M = 1) and when a falling camera crosses them.

What each region is, and what is visible about it
-------------------------------------------------
* Event horizon r_+ = 1 + sqrt(1 - a^2) and inner horizon r_- = 1 - sqrt(1 - a^2): surfaces r = const.
* Ergosurface (stationary limit): where g_tt = 0, i.e. r_E(theta) = 1 + sqrt(1 - a^2 cos^2 theta). Inside it (the
  ergosphere) the Killing vector d/dt is spacelike: no observer can stay at rest, everything is dragged around.
* Photon region: the set of points where light can move on a sphere r = const (a "spherical photon orbit"),
  with r between the prograde and the retrograde equatorial photon orbits,
      r_pro = 2 (1 + cos((2/3) arccos(-a))),   r_ret = 2 (1 + cos((2/3) arccos(a))),
  and, at each such r, the latitudes |cos theta| <= sqrt(u(r)). With E = 1, the orbit's constants are
      xi = L_z / E = - (r^3 - 3 r^2 + a^2 r + a^2) / (a (r - 1)),
      eta = Q / E^2 = r^3 (4 a^2 - r (r - 3)^2) / (a^2 (r - 1)^2)
  (Bardeen 1973; Teo 2003, Gen. Relativ. Gravit. 35, 1909, doi 10.1023/A:1026286607562), and the turning
  latitudes solve Theta = eta + a^2 u - xi^2 u / (1 - u) = 0 with u = cos^2 theta, i.e.
      a^2 u^2 + (eta + xi^2 - a^2) u - eta = 0.
  For a = 0 the region is the sphere r = 3 (u = 1).
* ISCO: the innermost stable circular orbit in the equatorial plane (kerr.r_isco).

None of these is an object that can be seen: they are properties of the spacetime. The film draws them on a
map (hud.py) and announces the camera's crossings (events() below). The latitude theta of a point is taken as
cos^2(theta) = z^2 / r^2 with r the Kerr-Schild radius (the same in Boyer-Lindquist coordinates).
"""

import numpy as np

from . import kerr

REGION_NAMES = ("photon", "ergo", "horizon", "inner")


def horizons(a):
    """(r_+, r_-)."""
    return kerr.r_horizon(a), 1.0 - np.sqrt(max(1.0 - a * a, 0.0))


def ergosurface_radius(a, cos2):
    """r_E = 1 + sqrt(1 - a^2 cos^2 theta) (numpy arrays allowed); 2 on the equator, r_+ on the axis."""
    return 1.0 + np.sqrt(np.maximum(1.0 - a * a * np.asarray(cos2, dtype=float), 0.0))


def photon_bounds(a):
    """(r_pro, r_ret): radii of the prograde and retrograde equatorial photon orbits (both 3 for a = 0)."""
    if a < 1e-12:
        return 3.0, 3.0
    return (2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(-a))), 2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(a))))


def photon_constants(a, r):
    """(xi, eta) of the spherical photon orbit of radius r (E = 1); arrays allowed; needs a > 0."""
    r = np.asarray(r, dtype=float)
    xi = -(r**3 - 3 * r**2 + a * a * r + a * a) / (a * (r - 1.0))
    eta = r**3 * (4 * a * a - r * (r - 3.0) ** 2) / (a * a * (r - 1.0) ** 2)
    return xi, eta


def photon_u(a, r):
    """cos^2 of the highest latitude reached by the spherical photon orbit of radius r (0 on the equatorial
    orbits r_pro and r_ret, 1 for the polar orbit); clipped to [0, 1]. NaN outside [r_pro, r_ret]."""
    r = np.asarray(r, dtype=float)
    r_pro, r_ret = photon_bounds(a)
    if a < 1e-12:
        return np.where(np.abs(r - 3.0) < 1e-12, 1.0, np.nan)
    xi, eta = photon_constants(a, r)
    b = eta + xi**2 - a * a
    u = (-b + np.sqrt(b * b + 4 * a * a * eta)) / (2 * a * a)
    u = np.clip(u, 0.0, 1.0)
    return np.where((r >= r_pro - 1e-12) & (r <= r_ret + 1e-12), u, np.nan)


def in_photon_region(a, r, cos2):
    """True where (r, cos^2 theta) lies in the photon region (arrays allowed)."""
    r_pro, r_ret = photon_bounds(a)
    r = np.asarray(r, dtype=float)
    inside_r = (r >= r_pro) & (r <= r_ret)
    with np.errstate(invalid="ignore"):
        return inside_r & (np.asarray(cos2) <= np.nan_to_num(photon_u(a, np.where(inside_r, r, r_pro)), nan=-1.0))


def flags(a, r, cos2):
    """Which regions the point (r, cos^2 theta) is in: dict of booleans for REGION_NAMES. 'horizon' means
    r < r_+ (inside the event horizon), 'inner' r < r_-."""
    r_plus, r_minus = horizons(a)
    return {"photon": bool(in_photon_region(a, r, cos2)), "ergo": bool(r < ergosurface_radius(a, cos2)),
            "horizon": bool(r < r_plus), "inner": bool(r < r_minus)}


def label(f):
    """The region name shown on the screen for the flags f (the innermost region first)."""
    if f["inner"]:
        return "INSIDE THE INNER HORIZON"
    if f["horizon"]:
        return "INSIDE THE EVENT HORIZON"
    parts = [n for k, n in (("ergo", "ERGOSPHERE"), ("photon", "PHOTON REGION")) if f[k]]
    return " + ".join(parts) if parts else "OUTSIDE ALL THE REGIONS"


def meridian_curves(a, n=400, isco=None):
    """Curves in the Kerr-Schild meridian half-plane (rho, z), rho = sqrt(x^2 + y^2) >= 0, as dict of arrays (n, 2):
    'horizon', 'inner', 'ergo' (each from the north pole to the south pole), 'photon' (the closed boundary of the
    photon region; None for a = 0, where it is the sphere 'photon_sphere'), 'ring' = (a, 0), 'isco' = (rho, 0) (isco: the
    radius, default the prograde ISCO)."""
    isco = kerr.r_isco(a) if isco is None else isco
    r_plus, r_minus = horizons(a)
    th = np.linspace(0.0, np.pi, n)

    def spheroid(r, theta):
        return np.stack([np.sqrt(r * r + a * a) * np.sin(theta), r * np.cos(theta)], axis=1)

    out = {"horizon": spheroid(r_plus, th), "inner": spheroid(r_minus, th),
           "ergo": spheroid(ergosurface_radius(a, np.cos(th) ** 2), th), "ring": np.array([a, 0.0]),
           "isco": np.array([np.sqrt(isco ** 2 + a * a), 0.0])}
    if a < 1e-12:
        out["photon"], out["photon_sphere"] = None, spheroid(3.0, th)
        return out
    r_pro, r_ret = photon_bounds(a)
    r = np.linspace(r_pro, r_ret, n)
    c = np.sqrt(photon_u(a, r))
    upper = np.stack([np.sqrt(r * r + a * a) * np.sqrt(1 - c * c), r * c], axis=1)
    lower = upper[::-1] * np.array([1.0, -1.0])
    out["photon"] = np.vstack([upper, lower])
    return out


def events(wl, a, n=20000, isco=None):
    """The crossings of the regions along the worldline wl (trajectory.Worldline), in order of proper time:
    a list of dicts {key, tau, r, cos2} with the keys
      'photon_in', 'photon_out'  entering / leaving the photon region (first time only),
      'isco'                     r falls below the ISCO (isco: its radius, default the prograde one;
                                 kerr.r_isco(-a) for a retrograde disk),
      'ergo'                     entering the ergosphere,
      'r_plus', 'r_minus'        crossing the horizons,
      'end'                      the end of the worldline (tau_end).
    (A region that is never entered, or that the camera starts in, gives no event.)"""
    isco = kerr.r_isco(a) if isco is None else isco
    taus = np.linspace(0.0, wl.tau_end, n)
    pos = np.array([wl.state(t)[1:4] for t in taus])
    r = np.array([kerr.ks_radius(p, a) for p in pos])
    cos2 = (pos[:, 2] / r) ** 2
    r_plus, r_minus = horizons(a)
    in_ph = in_photon_region(a, r, cos2)
    series = {"photon_in": in_ph, "isco": r < isco, "ergo": r < ergosurface_radius(a, cos2),
              "r_plus": r < r_plus, "r_minus": r < r_minus}
    out = []
    for key, mask in series.items():
        if mask.any() and not mask[0]:
            i = int(np.argmax(mask))
            out.append({"key": key, "tau": float(taus[i]), "r": float(r[i]), "cos2": float(cos2[i])})
    if in_ph.any():
        i_in = int(np.argmax(in_ph))
        left = ~in_ph[i_in:]
        if left.any():
            i = i_in + int(np.argmax(left))
            out.append({"key": "photon_out", "tau": float(taus[i]), "r": float(r[i]), "cos2": float(cos2[i])})
    out.append({"key": "end", "tau": float(wl.tau_end), "r": float(r[-1]), "cos2": float(cos2[-1])})
    return sorted(out, key=lambda e: e["tau"])
