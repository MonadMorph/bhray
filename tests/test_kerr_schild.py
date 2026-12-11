"""Tests of the Kerr-Schild metric and Hamilton's equations (csrc/kerr_schild.cpp).

The oracle: SymPy builds H(x, p) from the closed-form r(x, y, z) and
differentiates it symbolically. The C code uses hand-derived gradients, so
agreement checks the derivation (and the code) independently.
"""

import numpy as np
import pytest
import sympy as sp

from bhray import cpu, kerr

SPINS = [0.0, 0.6, 0.99]


@pytest.fixture(scope="module")
def oracle():
    """Lambdified H and Hamilton's right-hand side from SymPy."""
    x, y, z, px, py, pz, pt, a = sp.symbols("x y z p_x p_y p_z p_t a", real=True)
    w = x**2 + y**2 + z**2 - a**2
    r = sp.sqrt((w + sp.sqrt(w**2 + 4 * a**2 * z**2)) / 2)
    f = 2 * r**3 / (r**4 + a**2 * z**2)
    S = r**2 + a**2
    l = [(r * x + a * y) / S, (r * y - a * x) / S, z / r]
    p = [px, py, pz]
    L = -pt + sum(li * pi for li, pi in zip(l, p))
    H = (-(pt**2) + px**2 + py**2 + pz**2 - f * L**2) / 2

    # Hamilton's equations: dt = dH/dp_t, dx^i = dH/dp_i, dp_i = -dH/dx^i.
    rhs = [sp.diff(H, pt)] + [sp.diff(H, q) for q in p] + [-sp.diff(H, q) for q in (x, y, z)]
    args = (x, y, z, px, py, pz, pt, a)
    return sp.lambdify(args, H, "numpy"), sp.lambdify(args, rhs, "numpy")


def random_states(rng, a, n):
    """Random phase-space points: far away, near the hole, and inside the horizon
    (staying away from the r = 0 disk)."""
    radii = np.concatenate([rng.uniform(3, 50, n // 2), rng.uniform(0.6, 3, n - n // 2)])
    theta = rng.uniform(0.2, np.pi - 0.2, n)  # keep away from z = 0 near r = 0
    phi = rng.uniform(-np.pi, np.pi, n)
    rho = np.sqrt(radii**2 + a**2) * np.sin(theta)
    pos = np.stack([rho * np.cos(phi), rho * np.sin(phi), radii * np.cos(theta)], axis=1)
    mom = rng.normal(size=(n, 3))
    pt = rng.normal(size=n)
    t = rng.normal(size=n)
    return np.column_stack([t, pos, mom]), pt


@pytest.mark.parametrize("a", SPINS)
def test_radius_solves_its_definition(a):
    rng = np.random.default_rng(1)
    states, _ = random_states(rng, a, 200)
    for s in states:
        x, y, z = s[1:4]
        r = cpu.radius(x, y, z, a)
        assert r == pytest.approx(kerr.ks_radius((x, y, z), a), rel=1e-12)
        # (x^2 + y^2)/(r^2 + a^2) + z^2/r^2 = 1
        assert (x * x + y * y) / (r * r + a * a) + z * z / (r * r) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("a", SPINS)
def test_metric_times_inverse_is_identity(a):
    rng = np.random.default_rng(2)
    states, _ = random_states(rng, a, 50)
    for s in states:
        g = kerr.metric(s[1:4], a)
        ginv = kerr.inverse_metric(s[1:4], a)
        np.testing.assert_allclose(g @ ginv, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("a", SPINS)
def test_c_matches_sympy(oracle, a):
    H_sym, rhs_sym = oracle
    rng = np.random.default_rng(3)
    states, pts = random_states(rng, a, 200)
    for s, pt in zip(states, pts):
        args = (*s[1:7], pt, a)
        assert cpu.hamiltonian(s, pt, a) == pytest.approx(H_sym(*args), rel=1e-10, abs=1e-12)
        expected = np.array(rhs_sym(*args), dtype=float)
        np.testing.assert_allclose(cpu.rhs(s, pt, a), expected, rtol=1e-9, atol=1e-11)
