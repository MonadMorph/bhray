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
there is assumed zero, so F = 0 at the ISCO, unless isco_flux > 0: a torque at the ISCO
(magnetic stresses; Agol & Krolik 2000) adds a constant to the Page-Thorne integral, which
keeps the flux finite there. Inside the ISCO the gas plunges (plunge_table). The gas is optically thick, so each
surface element radiates as a blackbody, F = sigma T^4, which gives T(r).

Units: G = c = M = 1 (lengths in M) as everywhere. flux() returns F per unit
Mdot, in units of Mdot / M^2, so the code needs no mass or accretion rate; they
only set the temperature scale (temperature_unit), which multiplies the shape.

References:
  Novikov & Thorne (1973), Astrophysics of black holes, in Black Holes (Les Houches).
  Page & Thorne (1974), ApJ 191:499, https://doi.org/10.1086/152990
  Li et al. (2005), ApJS 157:335, https://doi.org/10.1086/428089  (closed form used here)
  Bardeen, Press & Teukolsky (1972), ApJ 178:347, https://doi.org/10.1086/151796
  Agol & Krolik (2000), ApJ 528:161, https://doi.org/10.1086/308177  (torque at the inner edge)
  Cunningham (1975), ApJ 202:788, https://doi.org/10.1086/154033  (the plunging region)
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


def flux(r, a, isco_flux=0.0):
    """Flux per unit accretion rate, F / (Mdot / M^2), of the thin disk at radius r.

    Closed form of the Page-Thorne integral (Li et al. 2005, eq. 1), with
    x = sqrt(r), x_0 = sqrt(r_isco) and x_1, x_2, x_3 the roots of
    x^3 - 3x + 2a = 0:

        F = 3/(8 pi) 1/(x^4 (x^3 - 3x + 2a)) [ x - x_0 - (3/2) a ln(x/x_0)
              - sum_i 3 (x_i - a)^2 / (x_i (x_i - x_j)(x_i - x_k)) ln((x - x_i)/(x_0 - x_i)) ]

    (j, k are the other two roots). Zero at and inside the ISCO. For large r it
    tends to the Newtonian 3/(8 pi r^3) (1 - sqrt(r_isco/r)).
    isco_flux > 0: a torque at the ISCO adds a constant to the bracket (the integration constant of
    Page & Thorne's solution; Agol & Krolik 2000), chosen so that the flux at the ISCO is isco_flux times
    the zero-torque peak flux; it falls off as r^(-7/2) (inside the ISCO: still 0).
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
    if isco_flux > 0:
        bracket = bracket + isco_flux * peak_flux(a) * (8 * np.pi / 3) * x0**4 * (x0**3 - 3 * x0 + 2 * a)
        inside = r < r_ms
    else:
        inside = r <= r_ms
    f = 3 / (8 * np.pi) * bracket / (x**4 * (x**3 - 3 * x + 2 * a))
    return xp.where(inside, 0.0, xp.maximum(f, 0.0))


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


def peak_flux(a, isco_flux=0.0):
    """Largest flux of the disk (per unit Mdot / M^2); it sits a little outside the ISCO (with a large
    isco_flux: at the ISCO)."""
    r_ms = kerr.r_isco(a)
    return flux(np.concatenate([[r_ms], np.geomspace(r_ms * 1.0001, 300.0, 4000)]), a, isco_flux).max()


def temperature_unit_for_peak(t_peak, a, isco_flux=0.0):
    """The temperature_unit that makes the hottest point of the disk t_peak kelvin
    (a free choice of look, instead of a mass and an accretion rate)."""
    return t_peak / peak_flux(a, isco_flux) ** 0.25


def peak_temperature(a, unit, isco_flux=0.0):
    """Hottest gas temperature (K) of the disk for a given temperature_unit."""
    return unit * peak_flux(a, isco_flux) ** 0.25


def temperature(r, a, unit, isco_flux=0.0):
    """Emitted (gas-frame) temperature in kelvin at radius r."""
    return unit * flux(r, a, isco_flux) ** 0.25


KERNEL_TEMP_N = 1024  # BH_N_TEMP in csrc/slab.h


def kernel_temperature_table(a, unit, r_in, r_out, isco_flux=0.0):
    """Gas temperature in K at KERNEL_TEMP_N radii, log-spaced from r_in to r_out, as float32:
    the table the kernels interpolate (temperature in the slab model). The first entry (r_in,
    the ISCO) is 0 by construction of the Novikov-Thorne flux (without a torque: isco_flux = 0)."""
    r = r_in * (r_out / r_in) ** np.linspace(0.0, 1.0, KERNEL_TEMP_N)
    return temperature(r, a, unit, isco_flux).astype(np.float32)


PLUNGE_N = 256  # BH_N_PLUNGE in csrc/slab.h


def plunge_velocity(r, a, E, L):
    """The plunging gas (csrc/slab.cpp: plunge_g): u^r, and u^t, u^phi in ingoing Kerr-Schild coordinates, of the
    equatorial geodesic with energy E and angular momentum L (the hole's azimuth) at radius r (array)."""
    r = np.asarray(r, dtype=float)
    r2, a2 = r * r, a * a
    S = r2 + a2
    P = E * S - a * L
    K = r2 + (L - a * E) ** 2
    D = r2 - 2 * r + a2
    sR = np.sqrt(np.maximum(P * P - D * K, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        # P >= 0: rationalized (regular at the horizons); P < 0 (prograde, between the horizons): the plain form
        ut = np.where(P >= 0, (P * P * (S + 2 * r) + 4 * r2 * K) / (S * P + 2 * r * sR), (S * P - 2 * r * sR) / D)
        uph = np.where(P >= 0, a * K / (P + sR), a * (P - sR) / D)
    return -sR / r2, (-a * (a * E - L) + ut) / r2, (-(a * E - L) + uph) / r2


def plunge_inner_radius(a, E, L, ut_max=200.0):
    """Inner end of the plunging gas, between the horizons: the radius below which u^t (ingoing Kerr-Schild) of
    the gas exceeds ut_max, but at least 2 % of the way from r_- to r_+. The prograde stream crosses the inner
    horizon on the branch that the ingoing chart does not cover, so u^t grows without bound toward r_-; in FP32
    the error of g grows as u^t^2 (0.5 % at 200). A camera inside the horizon only sees gas at larger r than its
    own, so this hides the gas's end from all but its last moments (a = 0.9: 0.60 M, r_- = 0.56 M)."""
    from scipy.optimize import brentq

    r_p, r_m = kerr.r_horizon(a), 1.0 - np.sqrt(1.0 - a * a)
    floor = r_m + 0.02 * (r_p - r_m)
    excess = lambda r: float(plunge_velocity(r, a, E, L)[1]) - ut_max   # noqa: E731
    if excess(floor) <= 0:
        return floor
    return brentq(excess, floor, r_p, xtol=1e-10)


def plunge_table(a, E, L, r_lo, r_in, u0, beta, t_in, fade=0.08, inflow=None):
    """The plunging-region table of the kernels (csrc/slab.h), float32 (PLUNGE_N, 4), at radii log-spaced from
    r_lo (the horizon) to r_in (the ISCO). The gas keeps the ISCO orbit's E and L (Cunningham 1975) and leaves
    the ISCO with the inward speed u0 (|u^r|; the geodesic alone starts from rest there), so its speed is
    u = sqrt(u0^2 + u^r^2). Columns:
      0  temperature t_in (r / r_in)^beta (a simple profile, continuous at the ISCO);
      1  density / density at r_in = (r_in / r) u_i / sqrt(u_i^2 + u^r^2) (continuity at a fixed H / r) with
         u_i = inflow (default u0), the disk's inflow speed at the ISCO: the smaller, the faster the gas thins out
         (the disk drifts in far slower than the plunging gas falls, so it is nearly transparent), faded to 0 over the last
         `fade` (relative) before r_lo;
      2  the time since it crossed the ISCO, int_r^r_in u^t / u dr (M);
      3  the azimuth it turned since, int_r^r_in u^phi / u dr, in turns (the streaks wind into spirals)."""
    from scipy.integrate import cumulative_trapezoid

    fine = r_lo * (r_in / r_lo) ** np.linspace(0.0, 1.0, 20001)
    ur, ut, uph = plunge_velocity(fine, a, E, L)
    speed = np.sqrt(u0 * u0 + ur * ur)
    # integrals from r to r_in: cumulative from r_in down
    delay = -cumulative_trapezoid((ut / speed)[::-1], fine[::-1], initial=0.0)[::-1]
    turned = -cumulative_trapezoid((uph / speed)[::-1], fine[::-1], initial=0.0)[::-1] / (2 * np.pi)
    r = r_lo * (r_in / r_lo) ** np.linspace(0.0, 1.0, PLUNGE_N)
    s = np.clip((r / r_lo - 1.0) / fade, 0.0, 1.0)
    ui = u0 if inflow is None else inflow
    dens = (r_in / r) * ui / np.interp(r, fine, np.sqrt(ui * ui + ur * ur)) * s * s * (3 - 2 * s)
    out = np.stack([t_in * (r / r_in) ** beta, dens, np.interp(r, fine, delay), np.interp(r, fine, turned)], axis=-1)
    return out.astype(np.float32)


def slab_tables(params, unit):
    """The slab's tables for trace parameters params (cpu.trace_params) and a temperature scale: the gas
    temperature (kernel_temperature_table) and the plunging region's (plunge_table, None without one)."""
    temp = kernel_temperature_table(params.a * params.disk_sense, unit, params.disk_r_in, params.disk_r_out,
                                    params.isco_flux)
    plunge = None
    if params.plunge_r > 0:
        plunge = plunge_table(params.a, params.plunge_e, params.plunge_l, params.plunge_r, params.disk_r_in,
                              params.plunge_u0, params.plunge_beta, float(temp[0]), inflow=params.plunge_inflow)
    return temp, plunge
