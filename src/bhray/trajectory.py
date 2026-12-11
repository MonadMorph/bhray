"""The camera's worldline: where the falling camera is, and how it is oriented (host side).

A camera in free fall follows a timelike geodesic of the Kerr spacetime. This file
integrates it once, in the same Cartesian Kerr-Schild coordinates and with the same
Hamilton's equations as the light rays, so it crosses the outer horizon r_+ and the
inner horizon r_- at finite coordinate time, and then gives, for any proper time
tau, the camera's position x^mu, its 4-velocity u^mu and an orthonormal frame
(tetrad), which is what camera.CameraFrame needs. Nothing here touches the GPU.

1. The path (intrinsic, then coordinates, then numerics)
-------------------------------------------------------
Intrinsic: a geodesic is the curve x^mu(tau) with  D u^mu / d tau = 0,
u^mu = d x^mu / d tau, parametrized by proper time, so  g(u, u) = -1.
Hamiltonian form: with H = (1/2) sum_{mu,nu} g^{mu nu} p_mu p_nu and the covariant
momentum p_mu = sum_nu g_{mu nu} u^nu,
    d x^mu / d tau = d H / d p_mu,      d p_mu / d tau = - d H / d x^mu,
and H = -1/2 (a massless ray has H = 0). The metric does not depend on t, so
p_t = -E is constant and is kept outside the state; the state is the seven numbers
(t, x, y, z, p_x, p_y, p_z) as in csrc/. The right-hand side is the C function
ks_rhs, called through cpu.rhs, i.e. exactly what traces the rays. The integrator is
SciPy's DOP853 (eighth order) with rtol 1e-12.
Conserved along the path: H, E = -p_t, L_z = x p_y - y p_x, and Carter's constant
    Q = p_theta^2 + cos^2(theta) [ a^2 (1 - E^2) + L_z^2 / sin^2(theta) ]
(p_theta = sum_i p_i d x^i / d theta, at fixed r and phi~). They are the error meters.

Start: a zero-angular-momentum observer (ZAMO) at (r0, theta0, phi0), "at rest" in the
only sense a rotating spacetime has: L_z = 0 and no velocity relative to the ZAMO,
which circles with the frame-dragging angular velocity omega,
    u = (1/alpha) (d_t + omega d_phi),  alpha^2 = Sigma Delta / A,  omega = 2 a r / A,
    Sigma = r^2 + a^2 cos^2 theta, Delta = r^2 - 2 r + a^2,
    A = (r^2 + a^2)^2 - a^2 Delta sin^2 theta.
Since dr = 0 along it, the same components hold in Kerr-Schild coordinates.
Optionally the camera is launched with a velocity relative to the ZAMO in the theta
and phi directions, v_theta and v_phi (fractions of c, measured in the ZAMO's frame; v_theta > 0
points toward increasing theta, i.e. toward the equator for a start above it; v_phi > 0 is
prograde, with the hole's rotation). With the ZAMO's orthonormal triad
    e_theta = d_theta / sqrt(Sigma),   e_phi = d_phi / sqrt(g_phiphi),   g_phiphi = A sin^2(theta) / Sigma
(both orthogonal to the ZAMO's 4-velocity n because g_{t theta} = g_{theta phi} = 0 and
n . d_phi = 0), the launch is u = gamma (n + v_theta e_theta + v_phi e_phi), gamma = 1/sqrt(1 - v^2). The radial
velocity is zero, so dr = 0 and the Boyer-Lindquist components keep their value in Kerr-Schild
coordinates (checked: g(u, u) = -1). A tangential velocity gives L_z != 0 and a larger Q: the
camera then spirals in, and if the speed is large enough the turning point is a periapsis OUTSIDE the horizon,
where the film would end (falls_in says whether the camera crosses r_+).

End: with theta0 not on the equator, Q > 0 forbids r = 0: the camera reaches a
smallest radius r_min ~ Q / (2 E^2) (about 4e-4 M for a = 0.9, theta0 = 80 degrees)
and turns around, heading back out through the branch of r_- that the ingoing chart
does not cover (the coordinates and p blow up there). So the integration stops at the
turning point (dr/dtau changes sign from - to +; ignored during the first 1e-3 of proper time, where
rounding noise of dr/dtau = 0 at the release could fire it), or at r < r_floor (a = 0, where there is no
turning point), or when |p| > p_max, whichever comes first (ended_by says which).
Why a = 0 needs a floor far from 0: r = 0 is then a point singularity (Sigma = r^2)
and the Christoffel symbols grow like 1/r^2, so the transported frame needs ever
smaller steps (3.5 s of work down to r = 1e-3, minutes below). For a > 0 and
theta0 off the equator the turning point lies where Sigma = r^2 + a^2 cos^2(theta)
is still finite, and the whole fall costs 1-2 s. The default r_floor is therefore
1e-3 for a = 0 and 1e-6 otherwise; max_nfev stops a run that gets too expensive.

2. The orientation: a gyroscope frame
-------------------------------------
The spin axis of a gyroscope in free fall is parallel transported along the geodesic;
three orthogonal gyroscopes give three spatial axes e_1, e_2, e_3 that stay orthonormal
and orthogonal to u, and do not rotate relative to the local inertial frames (relative
to the distant stars they precess, by frame dragging). Intrinsic:  D e_a / d tau = 0.
In coordinates, with the Christoffel symbols Gamma^mu_{nu rho},
    d e_a^mu / d tau = - sum_{nu,rho} Gamma^mu_{nu rho} u^nu e_a^rho,
    Gamma^mu_{nu rho} = (1/2) sum_sigma g^{mu sigma} ( d_nu g_{sigma rho} + d_rho g_{sigma nu} - d_sigma g_{nu rho} ).
The derivatives d_k g_{mu nu} (k = x, y, z; d_t = 0) of g = eta + f l l come from SymPy
(metric_derivatives), by differentiating the closed form of r(x, y, z), f and l; they
are checked against finite differences in the tests. The three vectors are integrated
together with the geodesic and start from camera.tetrad(u, pos, a): forward toward the
hole, up along +z. e_0 = u.
orientation="look_at" instead rebuilds camera.tetrad(u, pos, a) at every tau (forward
toward the hole, no transport): easier framing, but the camera would need thrusters
or gyro-steering, since a freely falling frame rotates relative to the hole.

3. Pacing
---------
proper_time_grid(n) returns frame times uniform in proper time, the camera's own clock.
"""

from functools import cache

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from . import camera, cpu, kerr

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


# --------------------------------------------------------------------------------------
# Christoffel symbols
# --------------------------------------------------------------------------------------
@cache
def _metric_derivative_function():
    """The lambdified derivatives d_k g_{mu nu}, k = x, y, z (built once, a second or so).

    g_{mu nu} = eta_{mu nu} + f l_mu l_nu with r the positive root of
    r^4 - (x^2 + y^2 + z^2 - a^2) r^2 - a^2 z^2 = 0, f = 2 r^3 / (r^4 + a^2 z^2),
    l_mu = (1, (r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r)."""
    x, y, z, a = sp.symbols("x y z a", real=True)
    w = x**2 + y**2 + z**2 - a**2
    r = sp.sqrt((w + sp.sqrt(w**2 + 4 * a**2 * z**2)) / 2)
    f = 2 * r**3 / (r**4 + a**2 * z**2)
    S = r**2 + a**2
    l = [sp.Integer(1), (r * x + a * y) / S, (r * y - a * x) / S, z / r]
    entries = []  # g_{mu nu} for mu <= nu, differentiated with respect to x, y, z
    for q in (x, y, z):
        for mu in range(4):
            for nu in range(mu, 4):
                g = (ETA[mu, nu] if mu == nu else 0) + f * l[mu] * l[nu]
                entries.append(sp.diff(g, q))
    fn = sp.lambdify((x, y, z, a), entries, "numpy", cse=True)
    return fn


def metric_derivatives(pos, a):
    """dg[k, mu, nu] = d g_{mu nu} / d x^k at the spatial position pos = (x, y, z), shape (4, 4, 4).
    k = 0 is the time derivative, which is zero (the metric is stationary)."""
    vals = np.array(_metric_derivative_function()(pos[0], pos[1], pos[2], a), dtype=float)
    dg = np.zeros((4, 4, 4))
    i = 0
    for k in (1, 2, 3):
        for mu in range(4):
            for nu in range(mu, 4):
                dg[k, mu, nu] = dg[k, nu, mu] = vals[i]
                i += 1
    return dg


def christoffel(pos, a):
    """Gamma[mu, nu, rho] = Gamma^mu_{nu rho} at the spatial position pos, shape (4, 4, 4):
        Gamma^mu_{nu rho} = sum_sigma g^{mu sigma} Gamma_{sigma nu rho},
        Gamma_{sigma nu rho} = (1/2) ( d_nu g_{sigma rho} + d_rho g_{sigma nu} - d_sigma g_{nu rho} )."""
    dg = metric_derivatives(pos, a)
    g_inv = kerr.inverse_metric(pos, a)
    # lower[sigma, nu, rho] = (1/2) (dg[nu, sigma, rho] + dg[rho, sigma, nu] - dg[sigma, nu, rho])
    lower = 0.5 * (dg.transpose(1, 0, 2) + dg.transpose(1, 2, 0) - dg)
    return np.einsum("ms,snr->mnr", g_inv, lower)


# --------------------------------------------------------------------------------------
# Initial state, constants of motion
# --------------------------------------------------------------------------------------
def zamo_drop_state(a, r0, incl_deg, phi0=0.0, v_theta=0.0, v_phi=0.0):
    """Initial phase-space state of an observer launched from (r0, incl, phi0) with the velocity (v_theta, v_phi)
    (fractions of c) relative to the zero-angular-momentum observer (ZAMO) there; (0, 0) is the ZAMO itself.

    Returns (y0, pt): y0 = (t, x, y, z, p_x, p_y, p_z) with t = 0 and the covariant
    momentum p_mu = sum_nu g_{mu nu} u^nu, and pt = p_t = -E (constant of the motion).
    The ZAMO: u = (1/alpha) (1, -y omega, x omega, 0) in Cartesian components (a rotation about z). The launch:
    u = gamma (n + v_theta e_theta + v_phi e_phi), with e_theta the unit vector along d/dtheta at fixed (r, phi)
    and e_phi the unit vector along the rotation about z (see the module docstring)."""
    v2 = v_theta**2 + v_phi**2
    if v2 >= 1.0:
        raise ValueError(f"the launch speed must be below c: v_theta^2 + v_phi^2 = {v2}")
    th = np.radians(incl_deg)
    pos = camera.ks_position(r0, th, phi0, a)
    Sigma = r0**2 + a**2 * np.cos(th) ** 2
    Delta = r0**2 - 2 * r0 + a**2
    A = (r0**2 + a**2) ** 2 - a**2 * Delta * np.sin(th) ** 2
    alpha, omega = np.sqrt(Sigma * Delta / A), 2 * a * r0 / A
    n = np.array([1.0 / alpha, -pos[1] * omega / alpha, pos[0] * omega / alpha, 0.0])
    g = kerr.metric(pos, a)

    def unit(v):                       # spatial vector (0, v) of unit length in the metric g
        w = np.concatenate([[0.0], v])
        return w / np.sqrt(w @ g @ w)

    root = np.sqrt(r0**2 + a**2)
    phi_dir = unit(np.array([-pos[1], pos[0], 0.0]))
    theta_dir = unit(np.array([root * np.cos(th) * np.cos(phi0), root * np.cos(th) * np.sin(phi0), -r0 * np.sin(th)]))
    u = n if v2 == 0.0 else (n + v_theta * theta_dir + v_phi * phi_dir) / np.sqrt(1.0 - v2)
    norm = u @ g @ u
    if abs(norm + 1.0) > 1e-9:
        raise ValueError(f"the launch is not timelike here (g(u,u) = {norm}); r0 must be outside the ergosphere-free region")
    p_low = g @ u
    return np.concatenate([[0.0], pos, p_low[1:]]), float(p_low[0])


def carter_constant(y, pt, a):
    """Carter's constant Q = p_theta^2 + cos^2(theta) [a^2 (1 - E^2) + L_z^2 / sin^2(theta)]
    of a timelike geodesic (rest mass 1) at the state y, E = -pt."""
    x, yy, z = y[1:4]
    px, py, pz = y[4:7]
    r = kerr.ks_radius((x, yy, z), a)
    c = z / r
    th = np.arccos(c)
    phit = np.angle((x + 1j * yy) / (r + 1j * a))  # azimuth of x + i y = (r + i a) sin(theta) exp(i phi~)
    dxy = (r + 1j * a) * c * np.exp(1j * phit)     # d(x + i y)/d theta
    p_theta = px * dxy.real + py * dxy.imag - pz * r * np.sin(th)
    Lz = x * py - yy * px
    E = -pt
    return p_theta**2 + c**2 * (a**2 * (1 - E**2) + Lz**2 / np.sin(th) ** 2)


def _r_and_rdot(y, pt, a):
    """r and dr/dtau at the state y: dr/dx^i = (x r^3, y r^3, z r (r^2 + a^2)) / D,  D = r^4 + a^2 z^2."""
    x, yy, z = y[1:4]
    r = kerr.ks_radius((x, yy, z), a)
    D = r**4 + a**2 * z * z
    u = cpu.rhs(y[:7], pt, a)
    return r, (x * r**3 * u[1] + yy * r**3 * u[2] + z * r * (r * r + a * a) * u[3]) / D


# --------------------------------------------------------------------------------------
# The worldline
# --------------------------------------------------------------------------------------
class Worldline:
    """A free-falling camera: released from (r0, incl_deg, phi0) in a Kerr hole of spin a, as a ZAMO (the default) or
    with the velocity (v_theta, v_phi) relative to the ZAMO (fractions of c: see the module docstring).

    orientation: "gyro" (parallel-transported frame) or "look_at" (see the module docstring).
    Attributes: a, r0, E, Lz, Q, pt (constants of motion), tau_end (proper time at the end),
    r_min (smallest radius reached), ended_by ("turning_point", "r_floor" or "p_max"),
    falls_in (the camera crosses the event horizon), n_steps (steps of the integrator).
    Times are proper times tau in units of M.

    r_floor: stop when r falls below it (None: 1e-3 for a = 0, 1e-6 otherwise, see the module
    docstring); p_max: stop when a covariant momentum component exceeds it; max_nfev: give up
    (RuntimeError) after this many evaluations of the right-hand side; max_step: largest
    step of the integrator in tau (keeps the dense output accurate)."""

    def __init__(self, a, r0, incl_deg=80.0, phi0=0.0, orientation="gyro", v_theta=0.0, v_phi=0.0,
                 rtol=1e-12, atol=1e-13, r_floor=None, p_max=1e6, max_step=0.5, max_nfev=600_000):
        if orientation not in ("gyro", "look_at"):
            raise ValueError("orientation must be 'gyro' or 'look_at'")
        self.a, self.r0, self.incl_deg, self.phi0, self.orientation = a, r0, incl_deg, phi0, orientation
        self.v_theta, self.v_phi = v_theta, v_phi
        if r_floor is None:
            r_floor = 1e-3 if a == 0 else 1e-6
        self.r_floor = r_floor
        y0, pt = zamo_drop_state(a, r0, incl_deg, phi0, v_theta, v_phi)
        self.pt, self.E = pt, -pt
        self.Lz = y0[1] * y0[5] - y0[2] * y0[4]
        self.Q = carter_constant(y0, pt, a)
        self._y0 = y0
        self.r_plus = kerr.r_horizon(a)
        self.r_minus = 1.0 - np.sqrt(1.0 - a * a)

        gyro = orientation == "gyro"
        Y0 = y0
        if gyro:
            u0 = cpu.rhs(y0, pt, a)[:4]
            tet0 = camera.tetrad(u0, y0[1:4], a)
            Y0 = np.concatenate([y0, tet0[1:].ravel()])

        n_eval = [0]

        def rhs(tau, Y):
            n_eval[0] += 1
            if n_eval[0] > max_nfev:
                raise RuntimeError(f"free-fall integration needs more than {max_nfev} right-hand-side evaluations "
                                   f"(at tau = {tau:.6g}); raise r_floor")
            ds = cpu.rhs(Y[:7], pt, a)
            if not gyro:
                return ds
            # d e^mu / d tau = - sum_{nu,rho} Gamma^mu_{nu rho} u^nu e^rho, for the three spatial vectors
            M = np.einsum("mnr,n->mr", christoffel(Y[1:4], a), ds[:4])
            return np.concatenate([ds, -(Y[7:].reshape(3, 4) @ M.T).ravel()])

        def ev_turn(tau, Y):
            # dr/dtau is zero at the release (up to rounding): keep it from firing the "- to +" event there
            return _r_and_rdot(Y, pt, a)[1] if tau > 1e-3 else -1.0
        ev_turn.terminal, ev_turn.direction = True, 1

        def ev_floor(tau, Y):
            return _r_and_rdot(Y, pt, a)[0] - r_floor
        ev_floor.terminal, ev_floor.direction = True, -1

        def ev_p(tau, Y):
            return np.abs(Y[4:7]).max() - p_max
        ev_p.terminal, ev_p.direction = True, 1

        def crossing(level):
            def ev(tau, Y):
                return _r_and_rdot(Y, pt, a)[0] - level
            ev.terminal, ev.direction = False, -1
            return ev

        events = [ev_turn, ev_floor, ev_p, crossing(self.r_plus)]
        if self.r_minus > 0:
            events.append(crossing(self.r_minus))
        tau_max = 3.0 * r0**1.5 + 100.0
        sol = solve_ivp(rhs, [0.0, tau_max], Y0, method="DOP853", rtol=rtol, atol=atol,
                        events=events, dense_output=True, max_step=max_step)
        if sol.status == -1:
            raise RuntimeError(f"integration failed: {sol.message}")
        self._sol = sol
        self.tau_end = float(sol.t[-1])
        self.n_steps = int(sol.t.size) - 1
        names = ["turning_point", "r_floor", "p_max"]
        fired = [n for n, te in zip(names, sol.t_events[:3]) if te.size]
        self.ended_by = fired[0] if fired else "tau_max"
        self._crossings = {"r_plus": sol.t_events[3], "r_minus": sol.t_events[4] if self.r_minus > 0 else np.array([])}
        self.r_min = float(min(_r_and_rdot(sol.y[:, i], pt, a)[0] for i in range(sol.t.size)))
        self.falls_in = bool(sol.t_events[3].size)

    # ---- queries -------------------------------------------------------------------
    def _check(self, tau):
        if tau < -1e-12 or tau > self.tau_end + 1e-12:
            raise ValueError(f"tau = {tau} is outside the worldline [0, {self.tau_end}]")
        return min(max(tau, 0.0), self.tau_end)

    def state(self, tau):
        """(t, x, y, z, p_x, p_y, p_z) at proper time tau (dense output of the integrator)."""
        return self._sol.sol(self._check(tau))[:7]

    def u(self, tau):
        """Contravariant 4-velocity u^mu = d x^mu / d tau = d H / d p_mu at tau."""
        return cpu.rhs(self.state(tau), self.pt, self.a)[:4]

    def radius(self, tau):
        """The Kerr-Schild (= Boyer-Lindquist) radius r at tau."""
        return kerr.ks_radius(self.state(tau)[1:4], self.a)

    def tetrad(self, tau):
        """Orthonormal frame at tau: rows e_0 = u, e_1 = forward, e_2 = right, e_3 = up,
        contravariant components e_a^mu, shape (4, 4)."""
        tau = self._check(tau)
        y = self._sol.sol(tau)
        u = cpu.rhs(y[:7], self.pt, self.a)[:4]
        if self.orientation == "look_at":
            return camera.tetrad(u, y[1:4], self.a)
        return np.vstack([u, y[7:].reshape(3, 4)])

    def frame(self, tau, width, height, fov_deg):
        """The camera.CameraFrame (what the renderer needs) at proper time tau."""
        E = self.tetrad(tau)
        y = self.state(tau)
        pos = y[1:4]
        return camera.CameraFrame(tetrad=E, e_low=E @ kerr.metric(pos, self.a), t=float(y[0]), pos=pos,
                                  tan_half_fov=np.tan(np.radians(fov_deg) / 2), width=width, height=height)

    def crossing_times(self):
        """{"r_plus": tau, "r_minus": tau}: proper time of the inward crossing of each horizon
        (None if not reached)."""
        return {k: (float(v[0]) if v.size else None) for k, v in self._crossings.items()}

    def look_angle(self, tau):
        """Angle (radians) between the forward axis e_1 and the direction to the hole's center,
        both seen in the camera's rest frame: d = (0, -x, -y, -z) projected orthogonally to u,
        d_perp = d + g(d, u) u. With c = g(e_1, d_perp) the component along e_1 and
        v = d_perp - c e_1 the rest, angle = atan2(sqrt(g(v, v)), c) (accurate for small
        angles, unlike arccos). Zero for orientation="look_at"; for "gyro" it measures how far
        the hole has drifted away from the center of the view."""
        E = self.tetrad(tau)
        pos = self.state(tau)[1:4]
        g = kerr.metric(pos, self.a)
        u, e1 = E[0], E[1]
        d = np.concatenate([[0.0], -pos])
        d = d + (d @ g @ u) * u
        c = e1 @ g @ d
        v = d - c * e1
        return float(np.arctan2(np.sqrt(max(v @ g @ v, 0.0)), c))

    def proper_time_grid(self, n_frames):
        """n_frames times uniform in proper time, from 0 to tau_end inclusive."""
        return np.linspace(0.0, self.tau_end, n_frames)
