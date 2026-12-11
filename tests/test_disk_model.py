"""Tests of the Page-Thorne flux (disk_model.flux).

The closed form (Li et al. 2005) is long, so three independent checks:
  1. the Page-Thorne integral form
         F = Mdot / (4 pi r) * (-dOmega/dr) / (E - Omega L)^2 * int_{r_isco}^r (E - Omega L) dL/dr' dr',
     with dL/dr from SymPy and the integral by quadrature (a different formula,
     not a rearrangement of the closed form);
  2. energy conservation: the energy radiated to infinity is the energy the gas
     loses on its way from infinity to the ISCO,
         int_{r_isco}^inf 4 pi r E F dr = Mdot (1 - E_isco);
  3. the zero at the ISCO and the Newtonian limit far away.
"""

import numpy as np
import pytest
import sympy as sp
from scipy import integrate

from bhray import disk_model, kerr

SPINS = [0.0, 0.5, 0.9, 0.99]
# "disk spins" (disk_model.disk_spin): a negative value is a retrograde disk around the spin |a|
DISK_SPINS = SPINS + [-0.5, -0.9, -0.99]


def test_circular_orbit_isco_energy():
    """At the ISCO, E = sqrt(1 - 2/(3 r_isco)) (Bardeen, Press & Teukolsky 1972, eq. 2.21);
    radiative efficiency 1 - E: 5.72 % for a = 0, 15.6 % for a = 0.9."""
    for a in DISK_SPINS:
        r = kerr.r_isco(a)
        E, L, Om = kerr.circular_orbit(r, a)
        assert E == pytest.approx(np.sqrt(1 - 2 / (3 * r)), rel=1e-9)
        assert Om == pytest.approx(1 / (r**1.5 + a), rel=1e-14)
    assert 1 - kerr.circular_orbit(6.0, 0.0)[0] == pytest.approx(1 - np.sqrt(8 / 9), rel=1e-12)
    assert 1 - kerr.circular_orbit(kerr.r_isco(0.9), 0.9)[0] == pytest.approx(0.1558, abs=2e-4)


def test_circular_orbit_is_a_geodesic_minimum_of_energy_at_isco():
    """dE/dr = 0 at the ISCO (and positive outside): the orbit is marginally stable there."""
    for a in DISK_SPINS:
        r0 = kerr.r_isco(a)
        h = 1e-5 * r0
        dE = (kerr.circular_orbit(r0 + h, a)[0] - kerr.circular_orbit(r0 - h, a)[0]) / (2 * h)
        assert abs(dE) < 1e-6
        assert kerr.circular_orbit(r0 * 1.5, a)[0] > kerr.circular_orbit(r0, a)[0]


@pytest.mark.parametrize("a", DISK_SPINS)
def test_flux_zero_at_isco_and_positive_outside(a):
    r0 = kerr.r_isco(a)
    assert disk_model.flux(r0, a) == 0.0
    assert disk_model.flux(r0 * 0.9, a) == 0.0  # inside: no emission in this model
    r = r0 * np.array([1.001, 1.05, 1.3, 2.0, 5.0, 30.0, 300.0])
    assert np.all(disk_model.flux(r, a) > 0)
    assert disk_model.flux(r0 * 1.001, a) < disk_model.flux(r0 * 1.3, a)  # rises from zero


@pytest.mark.parametrize("a", DISK_SPINS)
def test_flux_newtonian_limit(a):
    """Far from the hole F -> 3/(8 pi r^3) (1 - sqrt(r_isco/r)) (Shakura & Sunyaev, zero torque)."""
    r = 1e4
    newton = 3 / (8 * np.pi * r**3) * (1 - np.sqrt(kerr.r_isco(a) / r))
    assert disk_model.flux(r, a) == pytest.approx(newton, rel=2e-3)


@pytest.fixture(scope="module")
def integral_form():
    """F from the Page-Thorne integral, with E, L, Omega of the circular orbit and dL/dr from SymPy."""
    r, a = sp.symbols("r a", positive=True)
    s = 1 - 3 / r + 2 * a / r ** sp.Rational(3, 2)
    E = (1 - 2 / r + a / r ** sp.Rational(3, 2)) / sp.sqrt(s)
    L = sp.sqrt(r) * (1 - 2 * a / r ** sp.Rational(3, 2) + a**2 / r**2) / sp.sqrt(s)
    Om = 1 / (r ** sp.Rational(3, 2) + a)
    integrand = sp.lambdify((r, a), (E - Om * L) * sp.diff(L, r), "numpy")
    prefactor = sp.lambdify((r, a), -sp.diff(Om, r) / (E - Om * L) ** 2 / (4 * sp.pi * r), "numpy")

    def flux_integral(rr, aa):
        val, _ = integrate.quad(integrand, kerr.r_isco(aa), rr, args=(aa,), epsabs=0, epsrel=1e-12, limit=200)
        return prefactor(rr, aa) * val

    return flux_integral


@pytest.mark.parametrize("a", DISK_SPINS)
def test_closed_form_equals_integral_form(a, integral_form):
    r0 = kerr.r_isco(a)
    for r in r0 * np.array([1.01, 1.2, 1.7, 3.0, 8.0, 40.0]):
        assert disk_model.flux(r, a) == pytest.approx(integral_form(r, a), rel=1e-7)


@pytest.mark.parametrize("a", DISK_SPINS)
def test_energy_conservation(a):
    """Luminosity at infinity = Mdot (1 - E_isco): integrate 4 pi r E F from the ISCO to infinity."""
    r0 = kerr.r_isco(a)

    def integrand(r):
        return 4 * np.pi * r * kerr.circular_orbit(r, a)[0] * disk_model.flux(r, a)

    inner, _ = integrate.quad(integrand, r0, 10 * r0, epsabs=0, epsrel=1e-10, limit=200)
    outer, _ = integrate.quad(integrand, 10 * r0, np.inf, epsabs=0, epsrel=1e-10, limit=200)
    efficiency = 1 - kerr.circular_orbit(r0, a)[0]
    assert inner + outer == pytest.approx(efficiency, rel=1e-6)


def test_retrograde_disk_spin_and_isco():
    """disk_spin and the signed ISCO: the retrograde ISCO is r_isco(a, prograde=False) (9 M for a -> 1, 6 M at a = 0);
    the retrograde disk of a = 0.9 radiates 3.9 % of the rest mass (prograde: 15.6 %)."""
    assert disk_model.disk_spin(0.9, "retrograde") == -0.9 and disk_model.disk_spin(0.9) == 0.9
    assert kerr.r_isco(-0.9) == kerr.r_isco(0.9, prograde=False) == pytest.approx(8.7174, abs=1e-4)
    assert kerr.r_isco(-0.0) == pytest.approx(6.0) and kerr.r_isco(-0.999999) == pytest.approx(9.0, abs=1e-3)
    assert 1 - kerr.circular_orbit(kerr.r_isco(-0.9), -0.9)[0] == pytest.approx(0.0389, abs=2e-4)
    with pytest.raises(KeyError):
        disk_model.disk_spin(0.9, "sideways")


def test_temperature_scale():
    """T = unit * F^(1/4); the peak-temperature option reproduces the requested peak."""
    for a in (0.0, 0.9):
        unit = disk_model.temperature_unit_for_peak(1.0e4, a)
        assert disk_model.peak_temperature(a, unit) == pytest.approx(1.0e4, rel=1e-12)
        r = np.geomspace(kerr.r_isco(a) * 1.001, 100, 500)
        assert disk_model.temperature(r, a, unit).max() <= 1.0e4 * (1 + 1e-12)
    # T^4 ~ Mdot / M^2 and Mdot = mdot_edd * L_Edd / (eta c^2) ~ mdot_edd * M, so
    #   double mdot_edd            -> T x 2^(1/4)
    #   double M at fixed mdot_edd -> T^4 ~ 1/M     -> T x 2^(-1/4)  (big holes are cooler)
    #   double M at fixed Mdot     -> T^4 ~ 1/M^2   -> T x 2^(-1/2)  (Mdot fixed: mdot_edd halves)
    t = disk_model.temperature_unit
    assert t(1e6, 0.2) / t(1e6, 0.1) == pytest.approx(2**0.25, rel=1e-12)
    assert t(2e6, 0.1) / t(1e6, 0.1) == pytest.approx(2**-0.25, rel=1e-12)
    assert t(2e6, 0.05) / t(1e6, 0.1) == pytest.approx(2**-0.5, rel=1e-12)
