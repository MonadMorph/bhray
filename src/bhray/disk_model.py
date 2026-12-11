# The temperature scale (temperature_unit) is a choice of look, not physics.
"""Emission of the thin disk: the Novikov-Thorne / Page-Thorne temperature T(r).

The geometry of the disk (a sheet in the plane z = 0 from r_in to r_out, gas on
circular orbits) is in csrc/disk.*; this file says how hot it is.

Prograde or retrograde. The gas may orbit with the hole's spin or against it. Kerr with
spin a, seen with the azimuth mirrored (phi -> -phi), is Kerr with spin -a. So a
retrograde disk around spin a is a prograde disk around spin -a, seen in a mirror, and
every property of the gas that does not depend on the direction of phi (ISCO, flux,
temperature, efficiency) is the prograde formula with a replaced by the "disk spin"
a_d = disk_spin(a, rotation) = +a or -a. All functions here take a_d in place of a.

Physics, in one paragraph. A steady thin disk feeds gas inward at a constant
rate Mdot. Each ring moves slowly from one circular geodesic to the next one in,
so it must give up energy and angular momentum; conservation of rest mass,
energy and angular momentum fixes how much energy leaves each face of the disk
per unit area and time, as measured by the gas itself: the flux F(r) (Novikov &
Thorne 1973; Page & Thorne 1974). The inner edge is the ISCO and the torque
there is assumed zero, so F = 0 at the ISCO. The gas is optically thick, so each
surface element radiates as a blackbody, F = sigma T^4, which gives T(r).

Units: G = c = M = 1 (lengths in M) as everywhere. flux() returns F per unit
Mdot, in units of Mdot / M^2, so the code needs no mass or accretion rate; they
only set the temperature scale (temperature_unit), which multiplies the shape.

References:
  Novikov & Thorne (1973), Astrophysics of black holes, in Black Holes (Les Houches).
  Page & Thorne (1974), ApJ 191:499, https://doi.org/10.1086/152990
  Li et al. (2005), ApJS 157:335, https://doi.org/10.1086/428089  (closed form used here)
  Bardeen, Press & Teukolsky (1972), ApJ 178:347, https://doi.org/10.1086/151796
"""

import numpy as np
from scipy import constants as const

from . import kerr
from .xp import array_module

ROTATIONS = {"prograde": 1.0, "retrograde": -1.0}


def disk_spin(a, rotation="prograde"):
    """The spin as the disk gas sees it: +a for a prograde disk, -a for a retrograde one (see the module
    docstring). Pass it as the spin to flux, temperature, peak_flux, kernel_temperature_table and to
    kerr.r_isco / kerr.circular_orbit."""
    return ROTATIONS[rotation] * a


M_SUN = 1.98841e30  # kg: IAU 2015 nominal GM_sun / CODATA G


def _roots(a):
    """x_1, x_2, x_3: the three real roots of x^3 - 3x + 2a = 0 (Page & Thorne 1974)."""
    t = np.arccos(a)
    return 2 * np.cos((t - np.pi) / 3), 2 * np.cos((t + np.pi) / 3), -2 * np.cos(t / 3)


def flux(r, a):
    """Flux per unit accretion rate, F / (Mdot / M^2), of the thin disk at radius r.

    Closed form of the Page-Thorne integral (Li et al. 2005, eq. 1), with
    x = sqrt(r), x_0 = sqrt(r_isco) and x_1, x_2, x_3 the roots of
    x^3 - 3x + 2a = 0:

        F = 3/(8 pi) 1/(x^4 (x^3 - 3x + 2a)) [ x - x_0 - (3/2) a ln(x/x_0)
              - sum_i 3 (x_i - a)^2 / (x_i (x_i - x_j)(x_i - x_k)) ln((x - x_i)/(x_0 - x_i)) ]

    (j, k are the other two roots). Zero at and inside the ISCO. For large r it
    tends to the Newtonian 3/(8 pi r^3) (1 - sqrt(r_isco/r)).
    Works on NumPy or CuPy arrays (the result is of the same kind)."""
    xp = array_module(r)
    r = xp.asarray(r, dtype=float)
    r_ms = kerr.r_isco(a)
    x, x0 = xp.sqrt(xp.maximum(r, r_ms)), np.sqrt(r_ms)
    roots = _roots(a)
    bracket = x - x0 - 1.5 * a * xp.log(x / x0)
    for i, xi in enumerate(roots):
        xj, xk = (roots[j] for j in range(3) if j != i)
        if abs(xi) < 1e-12:  # a = 0: this root is 0 and its coefficient (x_i - a)^2 / x_i -> 0
            continue
        coeff = 3 * (xi - a) ** 2 / (xi * (xi - xj) * (xi - xk))
        bracket = bracket - coeff * xp.log((x - xi) / (x0 - xi))
    f = 3 / (8 * np.pi) * bracket / (x**4 * (x**3 - 3 * x + 2 * a))
    return xp.where(r > r_ms, xp.maximum(f, 0.0), 0.0)


def temperature_unit(mass_msun, mdot_edd, eta=0.1):
    """Kelvin per unit of flux^(1/4): the emitted temperature is
    T(r) = temperature_unit * flux(r, a)^(1/4).

    In physical units F = flux * Mdot c^2 / r_g^2 with r_g = G M / c^2, and
    F = sigma_SB T^4. The accretion rate is given as a fraction of the
    Eddington rate, Mdot = mdot_edd * L_Edd / (eta c^2), L_Edd = 4 pi G M m_p c /
    sigma_T, with the conventional efficiency eta = 0.1 (a convention for naming
    the rate, not the efficiency of the disk, which depends on the spin).

    mass_msun: black-hole mass in solar masses; mdot_edd: Mdot in Eddington units."""
    G, c = const.G, const.c
    m = mass_msun * M_SUN
    r_g = G * m / c**2
    sigma_t = const.physical_constants["Thomson cross section"][0]
    l_edd = 4 * np.pi * G * m * const.m_p * c / sigma_t
    mdot_c2 = mdot_edd * l_edd / eta  # Mdot c^2 in watts
    return (mdot_c2 / (r_g**2 * const.sigma)) ** 0.25


def peak_flux(a):
    """Largest flux of the disk (per unit Mdot / M^2); it sits a little outside the ISCO."""
    return flux(np.geomspace(kerr.r_isco(a) * 1.0001, 300.0, 4000), a).max()


def temperature_unit_for_peak(t_peak, a):
    """The temperature_unit that makes the hottest point of the disk t_peak kelvin
    (a free choice of look, instead of a mass and an accretion rate)."""
    return t_peak / peak_flux(a) ** 0.25


def peak_temperature(a, unit):
    """Hottest gas temperature (K) of the disk for a given temperature_unit."""
    return unit * peak_flux(a) ** 0.25


def temperature(r, a, unit):
    """Emitted (gas-frame) temperature in kelvin at radius r."""
    return unit * flux(r, a) ** 0.25


KERNEL_TEMP_N = 1024  # BH_N_TEMP in csrc/slab.h


def kernel_temperature_table(a, unit, r_in, r_out):
    """Gas temperature in K at KERNEL_TEMP_N radii, log-spaced from r_in to r_out, as float32:
    the table the kernels interpolate (temperature in the slab model). The first entry (r_in,
    the ISCO) is 0 by construction of the Novikov-Thorne flux."""
    r = r_in * (r_out / r_in) ** np.linspace(0.0, 1.0, KERNEL_TEMP_N)
    return temperature(r, a, unit).astype(np.float32)
