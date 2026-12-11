"""Tests of ray tracing (csrc/geodesic.cpp) against conservation laws and exact results."""

import numpy as np
import pytest

from bhray import camera, cpu, kerr


@pytest.mark.parametrize("a", [0.0, 0.9])
def test_conservation_along_rays(a):
    """H stays 0 and L_z stays constant along escaping rays.

    Rays that end at the horizon are not checked: traced backward they creep
    toward r_+ while |p| grows without bound (light that would have come out of
    the hole), so the integration loses accuracy in its last steps. Those pixels
    are black whatever the details; whether a ray falls in or escapes is decided
    much earlier, near the photon orbit (see test_synge_shadow_edge).
    """
    cam = camera.static_camera(25.0, 75.0, a, 48, 27, 50.0)
    params = cpu.trace_params(a, disk=False)
    states, pts = cpu.camera_rays(cam)
    rec, end = cpu.trace_states(states.reshape(-1, 7), pts.reshape(-1), params)

    assert np.all((rec["status"] == cpu.ESCAPED) | (rec["status"] == cpu.HORIZON))
    esc = rec["status"] == cpu.ESCAPED
    assert esc.sum() > 100
    assert rec["h_err"][esc].max() < 1e-8

    lz0 = kerr.angular_momentum_z(states.reshape(-1, 7)[esc])
    lz1 = kerr.angular_momentum_z(end[esc])
    np.testing.assert_allclose(lz1, lz0, atol=1e-6)


@pytest.mark.parametrize("r_cam", [6.0, 10.0, 30.0])
def test_synge_shadow_edge(r_cam):
    """Schwarzschild, static camera at r: rays closer than alpha to the direction
    of the hole fall in, with sin(alpha) = sqrt(27) sqrt(1 - 2/r) / r."""
    a = 0.0
    cam = camera.static_camera(r_cam, 90.0, a, 2, 2, 40.0)
    params = cpu.trace_params(a, disk=False, eps=0.005)

    def falls_in(alpha):
        d = [np.cos(alpha), np.sin(alpha), 0.0]  # (forward, right, up)
        return cpu.trace_directions(cam, d, params)["status"][0] == cpu.HORIZON

    lo, hi = 0.0, np.pi / 2 + 0.6  # falls in at lo, escapes at hi
    assert falls_in(lo) and not falls_in(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if falls_in(mid) else (lo, mid)

    sin_alpha = kerr.synge_sin_alpha(r_cam)
    # For r < 3 the edge is beyond 90 degrees; sin is ambiguous, so compare angles.
    expected = np.arcsin(sin_alpha) if r_cam >= 3 else np.pi - np.arcsin(sin_alpha)
    assert 0.5 * (lo + hi) == pytest.approx(expected, abs=1e-9)  # measured: ~1e-11


def edge_angle(cam, params, sign, hi):
    """Bisection for the shadow edge along the camera's horizontal line, on the
    right (sign = +1) or left (sign = -1): the angle from 'forward' at which rays
    stop falling in."""

    def falls_in(psi):
        d = [np.cos(psi), sign * np.sin(psi), 0.0]
        return cpu.trace_directions(cam, d, params)["status"][0] == cpu.HORIZON

    lo = 0.0
    assert falls_in(lo) and not falls_in(hi)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if falls_in(mid) else (lo, mid)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("a", [0.0, 0.5, 0.9, 0.99])
def test_kerr_equatorial_shadow_width(a):
    """Kerr, distant camera in the equatorial plane (edge-on). The shadow's
    horizontal edges are rays skimming the prograde and retrograde circular
    photon orbits, whose impact parameters b = L_z / E are exact:
        b_pro   = 6 cos(arccos(-a) / 3) - a,   b_retro = 6 cos(arccos(a) / 3) + a
    (b = sqrt(27) for a = 0). A static camera at radius D sees an edge at angle
    psi with sin(psi) = b sqrt(1 - 2/D) / D up to O(1/D^2). The two edges are also
    shifted together by O(a/D) (frame dragging, and Kerr-Schild "toward the hole"
    differing slightly from the Boyer-Lindquist radial direction), so we compare
    the total width psi_left + psi_right, which that common shift cancels out of.
    """
    D = 1.0e4
    cam = camera.static_camera(D, 90.0, a, 2, 2, 40.0)
    params = cpu.trace_params(a, disk=False, eps=0.005, r_escape=2 * D)
    width = edge_angle(cam, params, +1, 0.002) + edge_angle(cam, params, -1, 0.002)

    b_pro = 6 * np.cos(np.arccos(-a) / 3) - a
    b_retro = 6 * np.cos(np.arccos(a) / 3) + a
    k = np.sqrt(1 - 2 / D) / D
    expected = np.arcsin(b_pro * k) + np.arcsin(b_retro * k)
    assert width == pytest.approx(expected, rel=1e-7)  # measured: ~5e-9


@pytest.mark.parametrize("n_steps", [1, 7, 64])
def test_rounds_match_single_pass(n_steps):
    """Advancing each ray n_steps at a time (the per-ray path of the persistent
    and wavefront GPU kernels) gives exactly the same image as one pass."""
    a = 0.9
    cam = camera.static_camera(40.0, 85.0, a, 64, 36, 50.0)
    params = cpu.trace_params(a, r_out=15.0)
    ref = cpu.trace_image(cam, params)
    rec = cpu.trace_image_rounds(cam, params, n_steps)
    assert np.all(rec["status"] != cpu.RUNNING)
    for field in rec.dtype.names:
        np.testing.assert_array_equal(rec[field], ref[field], err_msg=field)


def test_max_steps_is_enforced():
    a = 0.0
    cam = camera.static_camera(40.0, 85.0, a, 8, 6, 50.0)
    params = cpu.trace_params(a, max_steps=50)
    rec = cpu.trace_image(cam, params)
    assert np.all(rec["steps"] <= 50)
    assert np.all((rec["status"] == cpu.MAXSTEPS) == (rec["steps"] == 50))


@pytest.mark.parametrize("a,rotation", [(0.0, "prograde"), (0.9, "prograde"), (0.9, "retrograde")])
def test_face_on_disk_redshift(a, rotation):
    """Camera at rest on the spin axis looking down at the disk. Every ray has
    L_z = 0, so g = 1 / (u^t(r_hit) p_t), and p_t = sqrt(-g_tt) at the camera.
    Retrograde gas: u^t with a -> -a (Bardeen, Press & Teukolsky 1972, lower sign)."""
    r_cam = 30.0
    cam = camera.static_camera(r_cam, 0.0, a, 2, 2, 40.0, up=(1.0, 0.0, 0.0))
    params = cpu.trace_params(a, disk=True, r_out=25.0, disk_rotation=rotation)
    alphas = np.radians(np.linspace(2, 40, 30))
    dirs = np.stack([np.cos(alphas), np.sin(alphas), 0 * alphas], axis=1)
    rec = cpu.trace_directions(cam, dirs, params)
    hit = rec[rec["status"] == cpu.DISK]
    assert len(hit) > 10

    r = hit["disk_r"]
    assert r.min() >= params.disk_r_in
    sa = a if rotation == "prograde" else -a
    ut = (r**1.5 + sa) / np.sqrt(r**1.5 * (r**1.5 - 3 * np.sqrt(r) + 2 * sa))
    pt = np.sqrt(-kerr.metric(cam.pos, a)[0, 0])
    np.testing.assert_allclose(hit["disk_g"], 1.0 / (ut * pt), rtol=1e-6)
