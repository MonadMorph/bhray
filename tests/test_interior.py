"""Rays from a camera that fell through the horizon (a = 0.9; cameras between the horizons, r = 1.0, and inside
the inner horizon, r = 0.3, on a zero-angular-momentum drop from r = 8 M at 80 degrees from the axis).

KNOWN ISSUE. Ingoing Kerr-Schild coordinates are regular across the future horizon, so the camera and the rays
that come from the outside universe cross it at a finite value of their parameters (these are the escaping rays:
about 1/3 of the sphere between the horizons). The other rays, traced back in time, creep toward a horizon
branch that the chart does not cover (the white-hole side): their momentum grows without bound, they never end
and finally overflow. TraceParams::p_max ends them early as RAY_BEYOND (drawn black). The rule is a
heuristic; FP64, with its larger exponent range, may deal with these rays better than FP32. Some rays inside the
inner horizon neither escape nor blow up, they use up their steps (RAY_MAXSTEPS): about 8 % of the sphere at r = 0.3, the
same at every step size and with up to 200000 steps (measured), so they are real; why they never end is not understood yet.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from bhray import camera, cpu, kerr

A = 0.9


def zamo_drop(a, r0, theta0):
    """Initial state (t, x, y, z, p_x, p_y, p_z) and p_t of a zero-angular-momentum observer at rest in its own frame
    at (r0, theta0): u^mu = (1, 0, 0, omega) / alpha in Boyer-Lindquist, the same components in Kerr-Schild (dr = 0)."""
    sigma, delta = r0**2 + a**2 * np.cos(theta0) ** 2, r0**2 - 2 * r0 + a**2
    big_a = (r0**2 + a**2) ** 2 - a**2 * delta * np.sin(theta0) ** 2
    alpha, omega = np.sqrt(sigma * delta / big_a), 2 * a * r0 / big_a
    pos = np.array([np.sqrt(r0**2 + a**2) * np.sin(theta0), 0.0, r0 * np.cos(theta0)])
    u = np.array([1 / alpha, 0.0, pos[0] * omega / alpha, 0.0])  # u^x = -y omega/alpha = 0 at phi = 0
    p_low = kerr.metric(pos, A if a is None else a) @ u
    return np.concatenate([[0.0], pos, p_low[1:]]), p_low[0]


@pytest.fixture(scope="module")
def worldline():
    y0, pt = zamo_drop(A, 8.0, np.radians(80.0))
    stop = lambda tau, y: kerr.ks_radius(y[1:4], A) - 0.2
    stop.terminal = True
    sol = solve_ivp(lambda tau, y: cpu.rhs(y, pt, A), [0, 100], y0, method="DOP853", rtol=1e-12, atol=1e-13,
                    max_step=0.5, events=stop)
    assert sol.status == 1  # stopped by the event: r = 0.2 reached, inside the inner horizon
    return sol, pt


def camera_at(worldline, radius, width=96, height=54):
    sol, pt = worldline
    r = np.array([kerr.ks_radius(sol.y[1:4, i], A) for i in range(sol.t.size)])
    i = int(np.argmin(np.abs(r - radius)))
    y = sol.y[:, i]
    return camera.make_camera(cpu.rhs(y, pt, A)[:4], y[1:4], A, width, height, 120.0, t=y[0])


def fractions(rec):
    return {name: float(np.mean(rec["status"] == code)) for code, name in cpu.STATUS_NAMES.items()}


def test_the_drop_crosses_both_horizons_in_finite_coordinates(worldline):
    sol, _ = worldline
    r = np.array([kerr.ks_radius(sol.y[1:4, i], A) for i in range(sol.t.size)])
    assert r[0] > 7.9 and r[-1] < 0.21
    assert (r < kerr.r_horizon(A)).any() and (r < 1 - np.sqrt(1 - A * A)).any()   # r_+ and r_- both crossed
    assert np.isfinite(sol.y).all() and np.abs(sol.y[0]).max() < 100              # finite Kerr-Schild time


def test_default_rules_end_every_ray_of_an_interior_camera(worldline):
    """The stop at r < 1.01 r_+ is a position test made for a camera outside: here it fires on the first step."""
    rec = cpu.trace_image(camera_at(worldline, 1.0), cpu.trace_params(A, disk=False))
    assert fractions(rec)["horizon"] == 1.0


@pytest.mark.parametrize("p_max", [1e3, 1e4, 1e6])
def test_p_max_separates_the_rays_from_outside_from_the_creeping_ones(worldline, p_max):
    """Between the horizons ~1/3 of the rays come from the outside and escape; the rest end as BEYOND, whatever
    the threshold in a wide range (measured: 0.334 / 0.666 for 10^3 ... 10^6)."""
    p = cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=20000, p_max=p_max)
    f = fractions(cpu.trace_image(camera_at(worldline, 1.0), p))
    assert f["escaped"] == pytest.approx(0.334, abs=0.03)
    assert f["beyond"] == pytest.approx(0.666, abs=0.03)
    assert f["bad"] == 0 and f["maxsteps"] == 0 and f["horizon"] == 0


@pytest.mark.slow
def test_known_issue_without_p_max_the_creeping_rays_overflow(worldline):
    """KNOWN ISSUE (README): with the rule off, the same rays (same fraction) run until their momentum overflows."""
    cam = camera_at(worldline, 1.0)
    rule = fractions(cpu.trace_image(cam, cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=20000, p_max=1e4)))
    none = fractions(cpu.trace_image(cam, cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=20000)))
    assert none["bad"] == pytest.approx(rule["beyond"], abs=0.01) and none["bad"] > 0.5
    assert none["escaped"] == pytest.approx(rule["escaped"], abs=0.003)     # the rule does not touch the good rays


def test_known_issue_some_rays_inside_the_inner_horizon_never_end(worldline):
    """KNOWN ISSUE, not understood: at r = 0.3 about 8 % of the rays neither escape nor blow up (they run to the
    step limit, with |p| of order 1, and do so whatever the step limit: 20000 ... 200000). They are drawn black
    in the films. (With the first step rule this was 1-4 %, depending on eps: some of these rays were thrown into
    BEYOND by the steps that the new rule limits; see the tests below.)"""
    p = cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=20000, p_max=1e4)
    f = fractions(cpu.trace_image(camera_at(worldline, 0.3), p))
    assert 0.05 < f["maxsteps"] < 0.12
    assert f["escaped"] == pytest.approx(0.378, abs=0.03) and f["beyond"] == pytest.approx(0.540, abs=0.03)


@pytest.mark.parametrize("radius", [0.3, 1.0])
@pytest.mark.slow
def test_interior_fractions_are_converged_in_the_step_size(worldline, radius):
    """With the step limited in position and in momentum, the outcome fractions of a camera inside the horizon do not
    depend on eps (measured at r = 0.3: 0.3779 / 0.0827 / 0.5394 for eps = 0.01, 0.0025 and 0.000625; with the first
    rule, h = eps |x| / |dx/dl| only, maxsteps was 0.013, 0.072, 0.083: not converged)."""
    cam = camera_at(worldline, radius, width=64, height=36)
    base = None
    for eps, steps in ((0.01, 20000), (0.0025, 80000)):
        f = fractions(cpu.trace_image(cam, cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=steps,
                                                            p_max=1e4, eps=eps)))
        if base is None:
            base = f
        for k in ("escaped", "beyond", "maxsteps"):
            assert f[k] == pytest.approx(base[k], abs=0.01), (radius, eps, k)


# A ray that the old step rule (h = eps |x| / |dx/dl|) threw out of the ergoregion: see the test below.
# Initial state (t, x, y, z, p_x, p_y, p_z) and p_t, pixel (479, 1129) of a 1920 x 1080, fov 110 camera of the free-fall
# film (gyroscope frame, a = 0.9, drop from r = 8 at 80 degrees) at r = 1.8.
SPURIOUS_RAY = (
    [27.89363160955196, 1.904554346813223, 0.5650553562573529, 0.2875902423932025,
     -1.0681862477559694, 0.5337824354439817, -0.04590795526529767], -0.00021459440259182167)


@pytest.mark.parametrize("eps", [0.01, 0.0025, 0.000625])
def test_a_ray_of_almost_zero_energy_is_not_thrown_out_of_the_ergoregion(eps):
    """REGRESSION (the flickers of the free-fall film). This ray has |p_t| = 2e-4 and turns around near the ergosurface
    (r = 1.983), where its coordinate speed |dx/dl| falls to 3e-3: with the step h = eps |x| / |dx/dl| alone the step was
    6.7 (a change of p by 3.4 |p|), the ray ended at r = 100 with a null-condition error of 500 and was reported as
    ESCAPED with a blueshift of 4700. Traced with 16 times smaller steps it creeps toward r_+ (BEYOND), and so it
    must with every step size now that the step also limits the change of the momentum."""
    y0, pt = SPURIOUS_RAY
    p = cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=400000, p_max=1e4, eps=eps)
    rec, _ = cpu.trace_states(np.array([y0]), np.array([pt]), p)
    assert rec["status"][0] == cpu.BEYOND


@pytest.mark.slow
def test_no_escaped_ray_of_an_interior_camera_has_the_wrong_sign_of_energy(worldline):
    """Rays that reach infinity have p_t > 0 in the convention of film.sky_g (g = 1/p_t); after the fix of the step
    none of the rays that escape from r = 1.27 (inside the horizon) violates it (before: 58 of 18306 in the film
    camera, which carried most of the star light), and the blueshift of the sky stays small (measured max 10)."""
    cam = camera_at(worldline, 1.27, width=320, height=180)
    p = cpu.trace_params(A, disk=False, horizon_margin=-1.0, max_steps=30000, p_max=1e4)
    rec = cpu.trace_image(cam, p)
    _, pts = cpu.camera_rays(cam)
    esc = rec["status"] == cpu.ESCAPED
    assert esc.sum() > 1000
    assert (pts[esc] > 0).all()
    assert (1.0 / pts[esc]).max() < 50.0


def test_p_max_does_not_change_a_camera_outside(worldline):
    """For a static camera the rays that reach the horizon end there (r_stop) long before |p| = 10^4."""
    cam = camera.static_camera(40.0, 80.0, A, 48, 27, 50.0)
    base = cpu.trace_image(cam, cpu.trace_params(A))
    with_rule = cpu.trace_image(cam, cpu.trace_params(A, p_max=1e4))
    assert np.array_equal(base["status"], with_rule["status"])
    assert np.array_equal(base["steps"], with_rule["steps"])
