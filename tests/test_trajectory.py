"""Tests of trajectory.py.

Oracles, from the weakest to the strongest:
  * the SymPy derivatives of the metric against central finite differences of kerr.metric;
  * the Schwarzschild plunge against its closed form (a cycloid in proper time);
  * conservation of H, E, L_z, Carter's Q along a Kerr worldline up to the turning point;
  * the parallel-transported frame stays orthonormal, and transporting u itself with the
    same equation gives back u (the Christoffel code agrees with the Hamiltonian flow);
  * Schwarzschild symmetry: the transported radial axis stays radial;
  * the shadow edge seen by the falling camera = Synge's static-observer angle moved by
    the aberration of the camera's speed.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from bhray import camera, cpu, kerr
from bhray import trajectory as T

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def random_positions(rng, a, n):
    pts = []
    for _ in range(n):
        r, th, ph = rng.uniform(0.8, 30.0), rng.uniform(0.3, np.pi - 0.3), rng.uniform(-np.pi, np.pi)
        pts.append(camera.ks_position(r, th, ph, a))
    return pts


# ------------------------------------------------------------------ Christoffel symbols
@pytest.mark.parametrize("a", [0.0, 0.6, 0.99])
def test_metric_derivatives_match_finite_differences(a):
    rng = np.random.default_rng(1)
    for pos in random_positions(rng, a, 25):
        dg = T.metric_derivatives(pos, a)
        assert np.all(dg[0] == 0)  # stationary
        for k in range(3):
            h = 1e-6 * max(1.0, np.linalg.norm(pos))
            e = np.zeros(3)
            e[k] = h
            fd = (kerr.metric(pos + e, a) - kerr.metric(pos - e, a)) / (2 * h)
            assert np.abs(dg[k + 1] - fd).max() < 1e-6 * (np.abs(fd).max() + 1e-3)


@pytest.mark.parametrize("a", [0.0, 0.9])
def test_christoffel_symmetry_and_metric_compatibility(a):
    rng = np.random.default_rng(2)
    for pos in random_positions(rng, a, 10):
        G = T.christoffel(pos, a)
        assert np.abs(G - G.transpose(0, 2, 1)).max() < 1e-12 * (1 + np.abs(G).max())
        g, dg = kerr.metric(pos, a), T.metric_derivatives(pos, a)
        # nabla g = 0:  d_k g_{mu nu} = sum_s ( g_{mu s} Gamma^s_{k nu} + g_{nu s} Gamma^s_{k mu} )
        lhs = np.einsum("ms,skn->kmn", g, G) + np.einsum("ns,skm->kmn", g, G)
        assert np.abs(lhs - dg).max() < 1e-10 * (1 + np.abs(dg).max())


# ------------------------------------------------------------------ Schwarzschild plunge
def test_schwarzschild_plunge_matches_the_cycloid():
    """Fall from rest at r0 (M = 1): r = (r0/2)(1 + cos eta), tau = sqrt(r0^3/8)(eta + sin eta),
    through the horizon (r = 2) down to r = 0.1 (eta = 3.0)."""
    r0 = 20.0
    w = T.Worldline(0.0, r0, 80.0, r_floor=0.05)
    assert w.ended_by == "r_floor"
    assert w.E == pytest.approx(np.sqrt(1 - 2 / r0), rel=1e-14)
    for eta in np.linspace(0.3, 3.0, 12):
        tau = np.sqrt(r0**3 / 8) * (eta + np.sin(eta))
        r = 0.5 * r0 * (1 + np.cos(eta))
        assert w.radius(tau) == pytest.approx(r, rel=1e-9)   # measured 1e-11
    eta_h = np.arccos(2 * 2.0 / r0 - 1)
    assert w.crossing_times()["r_plus"] == pytest.approx(np.sqrt(r0**3 / 8) * (eta_h + np.sin(eta_h)), rel=1e-9)
    assert w.crossing_times()["r_minus"] is None  # a = 0 has no inner horizon


# ------------------------------------------------------------------ Kerr worldline
@pytest.fixture(scope="module")
def kerr_worldline():
    return T.Worldline(0.9, 20.0, 80.0)


def test_kerr_worldline_ends_at_the_turning_point(kerr_worldline):
    w = kerr_worldline
    assert w.ended_by == "turning_point"
    t = w.crossing_times()
    assert 0 < t["r_plus"] < t["r_minus"] < w.tau_end
    assert w.r_min == pytest.approx(w.Q / (2 * w.E**2), rel=0.05)  # r_min ~ Q / (2 E^2)
    assert 0 < w.r_min < 0.01
    assert abs(w.Lz) < 1e-14
    assert w.tau_end == pytest.approx(w.proper_time_grid(5)[-1])
    with pytest.raises(ValueError):
        w.state(w.tau_end * 1.01)


def test_conservation_along_the_worldline(kerr_worldline):
    w = kerr_worldline
    taus = np.append(np.linspace(0, 0.999 * w.tau_end, 200), w.tau_end)
    H = Lz = Q = 0.0
    for t in taus:
        y = w.state(t)
        H = max(H, abs(cpu.hamiltonian(y, w.pt, 0.9) + 0.5))
        Lz = max(Lz, abs(y[1] * y[5] - y[2] * y[4]))
        Q = max(Q, abs(T.carter_constant(y, w.pt, 0.9) / w.Q - 1))
    assert H < 1e-10       # H = -1/2: normalization of u (measured 1.2e-12)
    assert Lz < 1e-11      # L_z = 0 (measured 3.6e-13)
    assert Q < 1e-9        # Carter's constant, relative (measured 4.6e-12); E = -p_t is exact by construction


def test_tetrad_stays_orthonormal(kerr_worldline):
    w = kerr_worldline
    worst = 0.0
    for t in np.append(np.linspace(0, 0.999 * w.tau_end, 200), w.tau_end):
        E = w.tetrad(t)
        g = kerr.metric(w.state(t)[1:4], 0.9)
        worst = max(worst, np.abs(E @ g @ E.T - ETA).max())
    assert worst < 1e-9    # measured 1.6e-11


def test_parallel_transport_of_u_gives_u(kerr_worldline):
    """A geodesic's tangent is parallel transported: integrating e_0 with the same equation as
    the gyroscope axes must reproduce u from the Hamiltonian flow. Checks the Christoffel code."""
    w = kerr_worldline
    a, pt = 0.9, w.pt

    def rhs(tau, Y):
        ds = cpu.rhs(Y[:7], pt, a)
        M = np.einsum("mnr,n->mr", T.christoffel(Y[1:4], a), ds[:4])
        return np.concatenate([ds, -M @ Y[7:]])

    Y0 = np.concatenate([w._y0, cpu.rhs(w._y0, pt, a)[:4]])
    taus = np.linspace(0, w.tau_end, 60)
    sol = solve_ivp(rhs, [0, w.tau_end], Y0, method="DOP853", rtol=1e-12, atol=1e-13, t_eval=taus, max_step=0.5)
    worst = max(np.abs(sol.y[7:, i] - w.u(t)).max() / np.abs(w.u(t)).max() for i, t in enumerate(taus))
    assert worst < 1e-9    # measured 1.5e-10


# ------------------------------------------------------------------ Schwarzschild symmetry
def test_radial_infall_keeps_the_forward_axis_radial():
    w = T.Worldline(0.0, 20.0, 80.0, r_floor=0.5)
    for t in np.linspace(0, 0.99 * w.tau_end, 40):
        E = w.tetrad(t)
        pos = w.state(t)[1:4]
        n = pos / np.linalg.norm(pos)
        assert np.linalg.norm(np.cross(E[1, 1:], n)) < 1e-12     # e_1 spatial part along the radius (measured 1e-16)
        assert abs(E[2, 0]) < 1e-12 and abs(E[3, 0]) < 1e-12     # e_2, e_3 have no time component
        assert abs(E[2, 1:] @ n) < 1e-12 and abs(E[3, 1:] @ n) < 1e-12   # and are tangential


def test_initial_frame_equals_the_static_camera_for_a_nonrotating_hole():
    r0, incl = 20.0, 80.0
    w = T.Worldline(0.0, r0, incl, r_floor=5.0)
    f, s = w.frame(0.0, 64, 36, 50.0), camera.static_camera(r0, incl, 0.0, 64, 36, 50.0)
    assert np.allclose(f.tetrad, s.tetrad, atol=1e-12)
    assert np.allclose(f.e_low, s.e_low, atol=1e-12)
    assert np.allclose(f.pos, s.pos, atol=1e-14) and f.tan_half_fov == s.tan_half_fov
    assert (f.width, f.height) == (64, 36)


# ------------------------------------------------------------------ the shadow seen by the falling camera
def shadow_edge(cam):
    """Angle (radians) from the forward axis at which rays stop being captured by the hole:
    bisection on the camera-frame direction (cos alpha, sin alpha, 0) = (forward, right, up)."""
    params = cpu.trace_params(0.0, disk=False)

    def captured(alpha):
        rec = cpu.trace_directions(cam, [[np.cos(alpha), np.sin(alpha), 0.0]], params)
        return rec["status"][0] == cpu.HORIZON

    lo, hi = 0.0, np.pi / 2
    assert captured(lo) and not captured(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if captured(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def synge_angle(r):
    return np.arcsin(kerr.synge_sin_alpha(r))


def test_shadow_edge_at_rest_is_synges_angle():
    """tau = 0, v = 0: the falling camera is a static observer, so the shadow edge is Synge's angle."""
    w = T.Worldline(0.0, 20.0, 80.0, r_floor=5.0)
    assert shadow_edge(w.frame(0.0, 1, 1, 90.0)) == pytest.approx(synge_angle(20.0), abs=1e-6)


def test_shadow_edge_is_aberrated_by_the_fall():
    """At r = 8 on the way down from rest at r0 = 20 the camera moves inward at
    beta = sqrt(1 - (1 - 2/r)/E^2) (E^2 = 1 - 2/r0) relative to the static observer there. The
    shadow edge, a cone about the direction of motion, is seen at
        cos(alpha') = (cos(alpha_s) + beta) / (1 + beta cos(alpha_s)),
    smaller than Synge's alpha_s (the sky is squeezed toward the direction of motion)."""
    r0, r = 20.0, 8.0
    w = T.Worldline(0.0, r0, 80.0, r_floor=5.0)
    tau = brentq(lambda t: w.radius(t) - r, 0.0, w.tau_end)
    beta = np.sqrt(1 - (1 - 2 / r) / (1 - 2 / r0))
    cs = np.cos(synge_angle(r))
    expected = np.arccos((cs + beta) / (1 + beta * cs))
    got = shadow_edge(w.frame(tau, 1, 1, 90.0))
    assert got < synge_angle(r) - 0.1          # clearly smaller than the static angle (the direction of the effect)
    assert got == pytest.approx(expected, abs=1e-5)


# ------------------------------------------------------------------ orientation options
def test_look_at_always_looks_at_the_hole_and_gyro_starts_there():
    for orientation in ("gyro", "look_at"):
        w = T.Worldline(0.9, 12.0, 80.0, orientation=orientation)
        assert w.look_angle(0.0) < 1e-12
        for t in np.linspace(0, w.tau_end, 8):
            E = w.tetrad(t)
            g = kerr.metric(w.state(t)[1:4], 0.9)
            assert np.abs(E @ g @ E.T - ETA).max() < 1e-9
        if orientation == "look_at":
            assert max(w.look_angle(t) for t in np.linspace(0, w.tau_end, 8)) < 1e-9
        else:
            # not asserted how far the gyroscope drifts (reported in the commit notes), only that it is a real angle
            assert 0 <= w.look_angle(0.9 * w.tau_end) <= np.pi


def test_bad_arguments():
    with pytest.raises(ValueError):
        T.Worldline(0.9, 20.0, 80.0, orientation="spin")


# ------------------------------------------------------------------ proper time: Newtonian in Schwarzschild only
def newton_tau(r, r0):
    """Newtonian radial fall from rest (GM = 1), the cycloid: tau = sqrt(r0^3/8) (eta + sin eta), cos eta = 2r/r0 - 1."""
    eta = np.arccos(np.clip(2 * r / r0 - 1, -1, 1))
    return np.sqrt(r0**3 / 8) * (eta + np.sin(eta))


def tau_at_radius(w, r):
    lo, hi = 0.0, w.tau_end
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if w.radius(mid) > r else (lo, mid)
    return 0.5 * (lo + hi)


@pytest.mark.slow
def test_proper_time_is_newtonian_in_schwarzschild_but_not_in_kerr():
    """The proper time of a radial fall from rest is EXACTLY the Newtonian one in Schwarzschild (the cycloid), up to and
    through the horizon; in Kerr it is not: the radial equation gets terms of order a^2 / r^2. Measured (r0 = 8, a = 0.9,
    released at 80 degrees): the proper time to r_+ is 0.78 % shorter than the Newtonian cycloid's to the same r
    (0.9 % for a release in the equatorial plane, 3.4 % longer for a release 5 degrees from the axis)."""
    w0 = T.Worldline(0.0, 8.0, 80.0, r_floor=1e-3)
    for r in (4.0, 2.5, 2.0):
        assert tau_at_radius(w0, r) == pytest.approx(newton_tau(r, 8.0), rel=1e-9)
    w = T.Worldline(0.9, 8.0, 80.0)
    r_plus = kerr.r_horizon(0.9)
    ratio = tau_at_radius(w, r_plus) / newton_tau(r_plus, 8.0)
    assert 0.990 < ratio < 0.994
    polar = T.Worldline(0.9, 8.0, 5.0)
    assert 1.03 < tau_at_radius(polar, r_plus) / newton_tau(r_plus, 8.0) < 1.04


@pytest.mark.slow
def test_equatorial_radial_equation_of_kerr():
    """In the equatorial plane, for L_z = 0 and Q = 0 (Carter 1968, doi 10.1103/PhysRev.174.1559), the radial
    equation Sigma^2 (dr/dtau)^2 = R(r) reads (dr/dtau)^2 = (E^2 - 1)(1 + a^2/r^2) + 2/r + 2 a^2 E^2 / r^3:
    the Newtonian fall with the corrections of order a^2. The integrated worldline obeys it (measured 5e-12)."""
    a = 0.9
    w = T.Worldline(a, 8.0, 90.0, r_floor=1e-3)
    assert abs(w.Q) < 1e-12 and abs(w.Lz) < 1e-12
    for tau in np.linspace(0.5, 0.95 * w.tau_end, 20):
        r, rdot = T._r_and_rdot(w.state(tau), w.pt, a)
        pred = (w.E**2 - 1) * (1 + a * a / r**2) + 2 / r + 2 * a * a * w.E**2 / r**3
        assert rdot**2 == pytest.approx(pred, rel=1e-9)


# ------------------------------------------------------------------ launch with a velocity in theta and phi
LAUNCHES = [(0.0, 0.2), (0.0, -0.2), (0.15, 0.0), (-0.1, 0.25), (0.2, 0.2)]


@pytest.mark.parametrize("v_theta,v_phi", LAUNCHES)
def test_launch_has_the_zamo_frame_closed_forms(v_theta, v_phi):
    """Seen by the ZAMO, the launch u = gamma (n + v_theta e_theta + v_phi e_phi) has
    L_z = gamma v_phi sqrt(g_phiphi), p_theta = gamma v_theta sqrt(Sigma), E = alpha gamma + omega L_z,
    with g_phiphi = A sin^2(theta) / Sigma (all independent of the Kerr-Schild code). Measured to 1e-10."""
    a, r0, incl = 0.9, 8.0, 80.0
    th = np.radians(incl)
    Sigma = r0**2 + a**2 * np.cos(th) ** 2
    Delta = r0**2 - 2 * r0 + a**2
    A = (r0**2 + a**2) ** 2 - a**2 * Delta * np.sin(th) ** 2
    alpha, omega, g_pp = np.sqrt(Sigma * Delta / A), 2 * a * r0 / A, A * np.sin(th) ** 2 / Sigma
    gamma = 1 / np.sqrt(1 - v_theta**2 - v_phi**2)
    y0, pt = T.zamo_drop_state(a, r0, incl, 0.3, v_theta, v_phi)
    lz = y0[1] * y0[5] - y0[2] * y0[4]
    lz_expected = gamma * v_phi * np.sqrt(g_pp)
    e_expected = alpha * gamma + omega * lz_expected
    q_expected = (gamma * v_theta) ** 2 * Sigma + np.cos(th) ** 2 * (a**2 * (1 - e_expected**2) + lz_expected**2 / np.sin(th) ** 2)
    assert lz == pytest.approx(lz_expected, abs=1e-10)
    assert -pt == pytest.approx(e_expected, abs=1e-10)
    assert T.carter_constant(y0, pt, a) == pytest.approx(q_expected, abs=1e-9)


def test_launch_with_no_velocity_is_the_zamo_drop_and_too_fast_is_refused():
    base = T.zamo_drop_state(0.9, 8.0, 80.0)
    again = T.zamo_drop_state(0.9, 8.0, 80.0, 0.0, 0.0, 0.0)
    assert np.array_equal(base[0], again[0]) and base[1] == again[1]
    with pytest.raises(ValueError):
        T.zamo_drop_state(0.9, 8.0, 80.0, 0.0, 0.8, 0.7)


@pytest.mark.parametrize("v_theta,v_phi", [(0.0, -0.2), (0.1, -0.1), (-0.1, 0.1)])
def test_launched_worldline_conserves_its_constants(v_theta, v_phi):
    w = T.Worldline(0.9, 8.0, 80.0, v_theta=v_theta, v_phi=v_phi, p_max=1e3)
    assert w.falls_in
    for tau in np.linspace(0.0, 0.98 * w.tau_end, 25):
        y = w.state(tau)
        assert y[1] * y[5] - y[2] * y[4] == pytest.approx(w.Lz, abs=1e-8)
        assert T.carter_constant(y, w.pt, 0.9) == pytest.approx(w.Q, abs=1e-8)
        assert cpu.hamiltonian(y, w.pt, 0.9) == pytest.approx(-0.5, abs=1e-8)


@pytest.mark.slow
def test_what_the_launch_decides():
    """(a = 0.9, r0 = 8, 80 degrees; measured) a retrograde camera falls in and reaches its turning point; a prograde
    one with 2 r_- E < a L_z (v_phi = 0.2) reaches r_- on the branch that the ingoing chart does not cover and the
    integration stops there on |p| (ended_by p_max); a fast prograde one (v_phi = 0.3) never falls in: its turning
    point is a periapsis outside the horizon (r = 3.04); and a launch toward the equator crosses the disk plane."""
    r_plus, r_minus = kerr.r_horizon(0.9), 1 - np.sqrt(1 - 0.81)
    retro = T.Worldline(0.9, 8.0, 80.0, v_phi=-0.2, p_max=1e3)
    assert retro.falls_in and retro.ended_by == "turning_point" and retro.r_min < 0.01
    branch = T.Worldline(0.9, 8.0, 80.0, v_phi=0.2, p_max=1e3)
    assert branch.falls_in and branch.ended_by == "p_max" and branch.r_min == pytest.approx(r_minus, abs=0.01)
    assert 2 * r_minus * branch.E - 0.9 * branch.Lz < 0
    fast = T.Worldline(0.9, 8.0, 80.0, v_phi=0.3, p_max=1e3)
    assert not fast.falls_in and fast.ended_by == "turning_point" and fast.r_min == pytest.approx(3.04, abs=0.05)
    assert fast.r_min > r_plus
    dive = T.Worldline(0.9, 8.0, 80.0, v_theta=0.15, p_max=1e3)
    z = np.array([dive.state(t)[3] for t in np.linspace(0, dive.tau_end, 800)])
    assert (np.sign(z[1:]) != np.sign(z[:-1])).any()
