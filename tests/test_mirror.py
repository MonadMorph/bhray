"""Tests of the mirror map, on the CPU library (the GPU is compared in test_gpu.py).

For a camera between the horizons, a ray with P(r_+) = p_t (r_+^2 + a^2) + a p_phi < 0 is mapped by the isometry
Psi ((t, phi) -> (-t, -phi) in Boyer-Lindquist, composed with a time shift and a rotation that fix the camera's event):
  1. in ingoing Kerr coordinates the components change as p_t -> -p_t, p_phi -> -p_phi, p_theta fixed,
     p_r -> p_r + 2 P(r) / Delta (checked here with an independent NumPy decomposition), at the same position and time;
  2. the image is a null ray (H = 0), with P(r_+) > 0: it crosses the horizon of our exterior;
  3. Psi o Psi = identity;
  4. with mirror on, the other rays are traced exactly as before, and the mapped ones are traced on (not BEYOND),
     the same in one go and in rounds (the per-ray path of the persistent and wavefront kernels).
"""

import numpy as np
import pytest

from bhray import cpu, kerr
from bhray import trajectory as T

A = 0.9
RP, RM = kerr.r_horizon(A), 1.0 - np.sqrt(1.0 - A * A)


@pytest.fixture(scope="module")
def cams():
    """Cameras of the falling worldline at two radii between the horizons (one near r_+, one nearer r_-)."""
    wl = T.Worldline(A, 8.0, 80.0, orientation="gyro", p_max=1e3)
    cr = wl.crossing_times()
    out = []
    for f in (0.3, 0.85):
        tau = cr["r_plus"] + f * (cr["r_minus"] - cr["r_plus"])
        assert RM < wl.radius(tau) < RP
        out.append(wl.frame(tau, 48, 27, 110.0))
    return out


def big_p(states, pts):
    S, pt = states.reshape(-1, 7), pts.reshape(-1)
    return pt * (RP * RP + A * A) + A * (S[:, 1] * S[:, 5] - S[:, 2] * S[:, 4]), S, pt


def ingoing_components(s, pt):
    """(p_r, p_theta, p_phi~) of the ingoing Kerr coordinates, x + iy = (r + i a) sin(th) e^{i phi~}, t_KS = v - r."""
    x, y, z = s[1:4]
    r = cpu.radius(x, y, z, A)
    ct = z / r
    st = np.sqrt(1 - ct * ct)
    e = (x + 1j * y) / ((r + 1j * A) * st)
    q = (r + 1j * A) * e
    J = np.array([[st * e.real, st * e.imag, ct], [(q * ct).real, (q * ct).imag, -r * st], [-y, x, 0.0]])
    c = J @ s[4:7]
    return np.array([c[0] - pt, c[1], c[2]]), r


def test_the_map_in_ingoing_kerr_components(cams):
    for cam in cams:
        P, S, pt = big_p(*cpu.camera_rays(cam))
        idx = np.flatnonzero(P < 0)
        assert idx.size > 20
        for k in idx[::7]:
            s2, pt2, ok = cpu.mirror_ray(S[k], pt[k], A)
            assert ok
            assert np.array_equal(s2[:4], S[k, :4])                       # the same event
            (pr, pth, pph), r = ingoing_components(S[k], pt[k])
            (pr2, pth2, pph2), _ = ingoing_components(s2, pt2)
            delta = r * r - 2 * r + A * A
            Pr = (r * r + A * A) * pt[k] + A * pph
            scale = abs(pr) + abs(2 * Pr / delta) + abs(pth) + abs(pph)
            assert pt2 == pytest.approx(-pt[k], rel=1e-14)
            assert pph2 == pytest.approx(-pph, abs=1e-11 * scale)
            assert pth2 == pytest.approx(pth, abs=1e-11 * scale)
            assert pr2 == pytest.approx(pr + 2 * Pr / delta, abs=1e-11 * scale)


def test_images_are_null_rays_into_our_exterior_and_the_map_is_an_involution(cams):
    for cam in cams:
        P, S, pt = big_p(*cpu.camera_rays(cam))
        for k in np.flatnonzero(P < 0):
            s2, pt2, ok = cpu.mirror_ray(S[k], pt[k], A)
            assert ok
            norm2 = pt2 ** 2 + s2[4:] @ s2[4:]
            assert abs(cpu.hamiltonian(s2, pt2, A)) < 1e-12 * (1.0 + norm2)       # the camera rays have |p_t| ~ 1
            assert pt2 * (RP * RP + A * A) + A * (s2[1] * s2[5] - s2[2] * s2[4]) > 0
            s3, pt3, _ = cpu.mirror_ray(s2, pt2, A)
            assert pt3 == pytest.approx(pt[k], rel=1e-14)
            assert np.allclose(s3, S[k], rtol=1e-11, atol=1e-11 * np.sqrt(norm2))


def test_mirror_traces_the_images_and_leaves_the_other_rays_alone(cams):
    for cam in cams:
        base = dict(r_out=15.0, horizon_margin=-1.0, p_max=1e4, max_steps=30000, r_fall=kerr.r_photon_prograde(A),
                    launch_check=True)
        black = cpu.trace_image(cam, cpu.trace_params(A, **base))
        mirror = cpu.trace_image(cam, cpu.trace_params(A, mirror=True, **base))
        P, _, _ = big_p(*cpu.camera_rays(cam))
        neg = (P < 0).reshape(cam.height, cam.width)
        assert np.array_equal(black[~neg], mirror[~neg])                       # the same records, bit for bit
        assert (black["status"][neg] == cpu.BEYOND).all() and (black["steps"][neg] == 0).all()
        assert (mirror["mirrored"][neg] == 1).all() and (mirror["mirrored"][~neg] == 0).all()
        assert (mirror["steps"][neg] > 0).all()
        lit = np.isin(mirror["status"][neg], (cpu.ESCAPED, cpu.DISK))
        assert lit.any()                                                       # the mirror's sky or disk is seen
        assert np.all(mirror["h_err"][neg][lit] < 1e-6)
        rounds = cpu.trace_image_rounds(cam, cpu.trace_params(A, mirror=True, **base), 17)
        assert np.array_equal(rounds, mirror)


def test_mirror_needs_the_launch_check():
    assert cpu.trace_params(A, mirror=True).mirror == 0
    assert cpu.trace_params(A, mirror=True, launch_check=True).mirror == 1
