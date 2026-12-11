"""Tests of the camera (camera.py and csrc/camera.cpp)."""

import numpy as np
import pytest

from bhray import camera, cpu, kerr

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

# (spin, camera radius, inclination in degrees), all outside the ergoregion.
CASES = [(0.0, 30.0, 80.0), (0.0, 6.0, 45.0), (0.9, 20.0, 85.0), (0.99, 10.0, 30.0)]


@pytest.mark.parametrize("a, r, incl", CASES)
def test_tetrad_is_orthonormal(a, r, incl):
    cam = camera.static_camera(r, incl, a, 8, 6, 40.0)
    g = kerr.metric(cam.pos, a)
    np.testing.assert_allclose(cam.tetrad @ g @ cam.tetrad.T, ETA, atol=1e-12)
    # forward points toward the hole
    assert cam.tetrad[1, 1:] @ cam.pos < 0


@pytest.mark.parametrize("a, r, incl", CASES)
def test_pixel_rays_are_null_and_normalized(a, r, incl):
    """Every pixel's initial momentum has H = 0 and p . u_cam = 1."""
    cam = camera.static_camera(r, incl, a, 16, 9, 60.0)
    states, pts = cpu.camera_rays(cam)
    u = cam.tetrad[0]
    for s, pt in zip(states.reshape(-1, 7), pts.reshape(-1)):
        assert abs(cpu.hamiltonian(s, pt, a)) < 1e-12
        p = np.concatenate([[pt], s[4:7]])  # covariant p_mu
        assert p @ u == pytest.approx(1.0, abs=1e-12)


def test_no_static_camera_in_ergoregion():
    a = 0.9
    with pytest.raises(ValueError):
        camera.static_camera(1.6, 90.0, a, 8, 6, 40.0)  # r_+ = 1.44 < 1.6 < 2
