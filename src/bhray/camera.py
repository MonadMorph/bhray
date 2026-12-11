"""Camera frames (tetrads), host side.

A camera is an event plus an orthonormal frame of the tangent space there:
e_0 = 4-velocity u, e_1 = forward, e_2 = right, e_3 = up, with
g(e_a, e_b) = diag(-1, 1, 1, 1). The frame is built by Gram-Schmidt with the
Lorentzian metric. The C code receives it with its index lowered,
e_low[a][mu] = g_{mu nu} e_a^nu.
"""

from dataclasses import dataclass

import numpy as np

from . import kerr


@dataclass
class CameraFrame:
    tetrad: np.ndarray   # (4, 4): tetrad[a] = e_a^mu (contravariant components)
    e_low: np.ndarray    # (4, 4): e_low[a][mu] = g_{mu nu} e_a^nu
    t: float             # camera event: Kerr-Schild time ...
    pos: np.ndarray      # ... and position (x, y, z)
    tan_half_fov: float  # tan(horizontal field of view / 2)
    width: int
    height: int


def ks_position(r, theta, phi, a):
    """Cartesian Kerr-Schild position for (r, theta, phi):
    x + i y = sqrt(r^2 + a^2) sin(theta) e^{i phi}, z = r cos(theta)."""
    rho = np.sqrt(r * r + a * a) * np.sin(theta)
    return np.array([rho * np.cos(phi), rho * np.sin(phi), r * np.cos(theta)])


def static_velocity(pos, a):
    """4-velocity of an observer at rest (u along d/dt). Exists only where d/dt
    is timelike, i.e. outside the ergoregion."""
    g = kerr.metric(pos, a)
    if g[0, 0] >= 0:
        raise ValueError("inside the ergoregion: no observer can stay at rest here")
    return np.array([1.0 / np.sqrt(-g[0, 0]), 0.0, 0.0, 0.0])


def tetrad(u, pos, a, forward=None, up=(0.0, 0.0, 1.0)):
    """Orthonormal frame (rows e_0..e_3 = u, forward, right, up) at pos.

    forward and up are spatial 3-vectors giving the desired directions
    (default forward: toward the hole). They are made orthogonal to u and to
    each other with the Lorentzian metric; right is seeded with forward x up.
    """
    g = kerr.metric(pos, a)

    def ip(v, w):
        return v @ g @ w

    def orthonormalize(w, basis):
        # Remove the components along each earlier basis vector. Dividing by
        # g(e, e) = -1 or +1 handles the timelike e_0 and the spacelike ones alike.
        for e in basis:
            w = w - ip(w, e) / ip(e, e) * e
        return w / np.sqrt(abs(ip(w, w)))

    fwd3 = -np.asarray(pos, float) if forward is None else np.asarray(forward, float)
    up3 = np.asarray(up, float)
    right3 = np.cross(fwd3, up3)
    if np.linalg.norm(right3) < 1e-9 * np.linalg.norm(fwd3) * np.linalg.norm(up3):
        raise ValueError("forward is parallel to up; choose another 'up'")

    e0 = orthonormalize(np.asarray(u, float), [])
    e1 = orthonormalize(np.concatenate([[0.0], fwd3]), [e0])
    e3 = orthonormalize(np.concatenate([[0.0], up3]), [e0, e1])
    e2 = orthonormalize(np.concatenate([[0.0], right3]), [e0, e1, e3])
    return np.array([e0, e1, e2, e3])


def make_camera(u, pos, a, width, height, fov_deg, t=0.0, forward=None, up=(0.0, 0.0, 1.0)):
    """Camera at event (t, pos) moving with 4-velocity u."""
    E = tetrad(u, pos, a, forward=forward, up=up)
    g = kerr.metric(pos, a)
    return CameraFrame(
        tetrad=E,
        e_low=E @ g,  # e_low[a][mu] = sum_nu e_a^nu g_{nu mu}
        t=t,
        pos=np.asarray(pos, float),
        tan_half_fov=np.tan(np.radians(fov_deg) / 2),
        width=width,
        height=height,
    )


def static_camera(r, incl_deg, a, width, height, fov_deg, phi=0.0, up=(0.0, 0.0, 1.0)):
    """A camera at rest at radius r, at polar angle incl_deg from the spin axis
    (90 = in the disk plane), looking at the hole."""
    pos = ks_position(r, np.radians(incl_deg), phi, a)
    return make_camera(static_velocity(pos, a), pos, a, width, height, fov_deg, up=up)
