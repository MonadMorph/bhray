"""Slow, independent NumPy reference for the Kerr geometry (host side).

Same conventions as csrc/kerr_schild.h: M = 1, Cartesian Kerr-Schild
coordinates (t, x, y, z), black hole spinning in the +phi direction about +z.
Used to build camera tetrads and as a check on the C code.
"""

import numpy as np

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def r_horizon(a):
    """Outer horizon r_+ = 1 + sqrt(1 - a^2)."""
    return 1.0 + np.sqrt(1.0 - a * a)


def r_photon_prograde(a):
    """Prograde circular photon orbit r = 2 (1 + cos(2/3 arccos(-a))) (Bardeen, Press & Teukolsky 1972).
    No photon has an inner radial turning point between r_+ and this radius
    (Carter's radial potential, checked numerically over (L_z, Q)): the exact early stop trace_params(r_fall=...)."""
    return 2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(-a)))


def r_isco(a, prograde=True):
    """Innermost stable circular orbit (Bardeen, Press & Teukolsky 1972).

    A negative a means the orbit runs against the spin: Kerr with spin a seen with phi
    mirrored is Kerr with spin -a, so r_isco(-a) = r_isco(a, prograde=False). This is the
    "disk spin" convention of disk_model.disk_spin."""
    if a < 0:
        return r_isco(-a, not prograde)
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    sign = -1 if prograde else 1
    return 3 + z2 + sign * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def circular_orbit(r, a):
    """Energy E and angular momentum L per unit rest mass, and angular velocity
    Omega = dphi/dt, of the prograde circular equatorial geodesic at radius r
    (Bardeen, Press & Teukolsky 1972, eqs. 2.12-2.13, divided by r^{3/2}). With a < 0 these are
    the retrograde orbit of the hole of spin |a|, in the mirrored azimuth (disk_model.disk_spin):

        s     = 1 - 3/r + 2a/r^{3/2}
        E     = (1 - 2/r + a/r^{3/2}) / sqrt(s)
        L     = sqrt(r) (1 - 2a/r^{3/2} + a^2/r^2) / sqrt(s)
        Omega = 1 / (r^{3/2} + a)

    The radius is the Boyer-Lindquist r, which equals the Kerr-Schild r. Valid
    for r > r_photon; the orbit is stable only for r >= r_isco(a)."""
    r = np.asarray(r, dtype=float)
    s = 1.0 - 3.0 / r + 2.0 * a / r**1.5
    E = (1.0 - 2.0 / r + a / r**1.5) / np.sqrt(s)
    L = np.sqrt(r) * (1.0 - 2.0 * a / r**1.5 + a * a / (r * r)) / np.sqrt(s)
    return E, L, 1.0 / (r**1.5 + a)


def ks_radius(pos, a):
    """r(x, y, z): positive root of r^4 - (|x|^2 - a^2) r^2 - a^2 z^2 = 0."""
    x, y, z = pos
    w = x * x + y * y + z * z - a * a
    return np.sqrt(0.5 * (w + np.sqrt(w * w + 4 * a * a * z * z)))


def ks_f_and_l(pos, a):
    """f and the covector l_mu = (1, l_x, l_y, l_z)."""
    x, y, z = pos
    r = ks_radius(pos, a)
    S = r * r + a * a
    f = 2 * r**3 / (r**4 + a * a * z * z)
    l = np.array([1.0, (r * x + a * y) / S, (r * y - a * x) / S, z / r])
    return f, l


def metric(pos, a):
    """g_{mu nu} = eta + f l_mu l_nu at spatial position pos."""
    f, l = ks_f_and_l(pos, a)
    return ETA + f * np.outer(l, l)


def inverse_metric(pos, a):
    """g^{mu nu} = eta - f l^mu l^nu, with l^mu = eta^{mu nu} l_nu."""
    f, l = ks_f_and_l(pos, a)
    lu = ETA @ l
    return ETA - f * np.outer(lu, lu)


def synge_sin_alpha(r):
    """Schwarzschild: a static camera at radius r sees the shadow edge at angle
    alpha from the direction to the hole, sin(alpha) = sqrt(27) sqrt(1 - 2/r) / r
    (Synge 1966)."""
    return np.sqrt(27.0) * np.sqrt(1.0 - 2.0 / r) / r


def angular_momentum_z(state):
    """L_z = x p_y - y p_x (conserved: rotation symmetry about the spin axis)."""
    state = np.asarray(state)
    return state[..., 1] * state[..., 5] - state[..., 2] * state[..., 4]
