"""The disk pattern rotates with the gas: azimuth phi - Omega (t + t_end)."""

import numpy as np

from bhray import cpu, shade


def disk_record(r, phi, t_end, shape=(1, 1)):
    rec = np.zeros(shape, dtype=cpu.RAY_RESULT_DTYPE)
    rec["status"] = cpu.DISK
    rec["disk_r"], rec["disk_phi"], rec["t_end"], rec["disk_g"] = r, phi, t_end, 1.0
    return rec


def test_default_is_static():
    rec = disk_record(6.0, 0.3, -20.0)
    assert (shade.debug_image(rec, 2.0) == shade.debug_image(rec, 2.0, spin=None, t=123.0)).all()


def test_pattern_rotates_with_omega():
    """Observer time t with emission time t + t_end must look like a static
    pattern whose azimuth is phi - Omega (t + t_end), and the same pattern one
    orbital period later."""
    a, r, phi, t_end, t = 0.6, 7.0, 0.3, -25.0, 40.0
    omega = 1.0 / (r**1.5 + a)
    rotated = shade.debug_image(disk_record(r, phi, t_end), 2.0, spin=a, t=t)
    shifted = shade.debug_image(disk_record(r, phi - omega * (t + t_end), 0.0), 2.0)
    assert (rotated == shifted).all()
    period = 2 * np.pi / omega
    later = shade.debug_image(disk_record(r, phi, t_end), 2.0, spin=a, t=t + period)
    assert (later == rotated).all()


def test_pattern_moves_prograde():
    """Over time the pattern drifts toward larger phi: a feature at azimuth phi0
    at emission time 0 is seen at phi0 + Omega t_emit later."""
    a, r = 0.0, 8.0
    omega = 1.0 / r**1.5
    # Square boundaries are every pi/6 in azimuth: find the pattern phase at t = 0 and a small t later.
    phis = np.linspace(-np.pi, np.pi, 2000, endpoint=False)
    rec = disk_record(r, phis, 0.0, shape=(1, len(phis)))
    img0 = shade.debug_image(rec, 2.0, spin=a, t=0.0)[0, :, 0].astype(int)
    dt = 0.2 * (np.pi / 6) / omega  # a fifth of a square
    img1 = shade.debug_image(rec, 2.0, spin=a, t=dt)[0, :, 0].astype(int)
    dphi = 2 * np.pi / len(phis)
    b0 = np.flatnonzero(img0[1:] != img0[:-1]) * dphi   # square boundaries at t = 0
    b1 = np.flatnonzero(img1[1:] != img1[:-1]) * dphi   # ... and at t = dt
    # Boundaries are pi/6 apart, so a shift is only defined modulo pi/6 (a boundary
    # can also wrap past phi = pi). Prograde = +Omega dt = a fifth of a square;
    # a retrograde pattern would show 4/5 of a square.
    square = np.pi / 6
    shift = np.mod(b1[: len(b0)] - b0, square)
    assert np.allclose(shift, omega * dt, atol=1.5 * dphi)
