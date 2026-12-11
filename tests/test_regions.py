"""Tests of regions.py.

The photon region is checked against the definition of a spherical photon orbit in Carter's radial equation,
R(r) = (r^2 + a^2 - a xi)^2 - Delta (eta + (xi - a)^2) with R = R' = 0 (an orbit of constant r), which does not use the
closed forms of xi(r) and eta(r) that regions.py implements (Bardeen 1973, Teo 2003, doi 10.1023/A:1026286607562)."""

import numpy as np
import pytest

from bhray import kerr, regions
from bhray import trajectory as T


def radial_potential(a, r, xi, eta):
    delta = r * r - 2 * r + a * a
    return (r * r + a * a - a * xi) ** 2 - delta * (eta + (xi - a) ** 2)


@pytest.mark.parametrize("a", [0.3, 0.9, 0.99])
def test_spherical_photon_orbits_have_a_double_root_of_the_radial_potential(a):
    r_pro, r_ret = regions.photon_bounds(a)
    for r in np.linspace(r_pro, r_ret, 9)[1:-1]:
        xi, eta = regions.photon_constants(a, r)
        h = 1e-5
        d = (radial_potential(a, r + h, xi, eta) - radial_potential(a, r - h, xi, eta)) / (2 * h)
        assert abs(radial_potential(a, r, xi, eta)) < 1e-9 * r**4
        assert abs(d) < 1e-6 * r**3


def test_equatorial_photon_orbits_and_the_schwarzschild_limit():
    r_pro, r_ret = regions.photon_bounds(0.9)
    assert r_pro == pytest.approx(1.5579, abs=1e-4) and r_ret == pytest.approx(3.9103, abs=1e-4)
    for r in (r_pro, r_ret):                       # equatorial: eta = Q / E^2 = 0
        assert abs(regions.photon_constants(0.9, r)[1]) < 1e-9
    assert regions.photon_bounds(0.0) == (3.0, 3.0)
    assert regions.photon_bounds(1.0 - 1e-9)[0] == pytest.approx(1.0, abs=1e-3)   # extreme Kerr: prograde photon orbit at r = 1
    assert regions.photon_bounds(0.5)[0] < 3.0 < regions.photon_bounds(0.5)[1]


def test_turning_latitudes_and_the_polar_orbit():
    a = 0.9
    r_pro, r_ret = regions.photon_bounds(a)
    for r in np.linspace(r_pro + 0.05, r_ret - 0.05, 12):
        u = float(regions.photon_u(a, r))
        xi, eta = regions.photon_constants(a, r)
        assert 0.0 <= u < 1.0 + 1e-12
        theta_fn = eta + a * a * u - xi**2 * u / (1 - u) if u < 1 - 1e-12 else 0.0   # Theta(theta) at the turning latitude
        assert abs(theta_fn) < 1e-8 * (1 + abs(eta))
    ends = regions.photon_u(a, np.array([r_pro, r_ret]))
    assert np.allclose(ends, 0.0, atol=1e-6)
    r_polar = [x.real for x in np.roots([1, -3, a * a, a * a]) if abs(x.imag) < 1e-9 and r_pro < x.real < r_ret][0]
    assert float(regions.photon_u(a, r_polar)) == pytest.approx(1.0, abs=1e-9)    # xi = 0: over the poles
    assert np.isnan(regions.photon_u(a, 5.0)) and np.isnan(regions.photon_u(a, 1.2))


def test_photon_region_membership():
    a = 0.9
    assert regions.in_photon_region(a, 2.0, 0.0)             # equatorial plane, between the two orbits
    assert not regions.in_photon_region(a, 5.0, 0.0) and not regions.in_photon_region(a, 1.3, 0.0)
    assert not regions.in_photon_region(a, 2.0, 0.95)        # too close to the axis at r = 2
    assert regions.in_photon_region(a, 2.56, 0.999)          # at the radius of the polar orbit (2.56 for a = 0.9)
    assert not regions.in_photon_region(a, 2.9, 0.999)       # farther out the orbits do not reach so high a latitude
    inside = regions.in_photon_region(a, np.array([2.0, 5.0, 2.56]), np.array([0.0, 0.0, 0.999]))
    assert inside.tolist() == [True, False, True]


def test_ergosurface_and_horizons():
    a = 0.9
    r_plus, r_minus = regions.horizons(a)
    assert r_plus == pytest.approx(1.4359, abs=1e-4) and r_minus == pytest.approx(0.5641, abs=1e-4)
    assert regions.ergosurface_radius(a, 0.0) == pytest.approx(2.0)
    assert regions.ergosurface_radius(a, 1.0) == pytest.approx(r_plus)       # touches the horizon at the poles
    c = np.linspace(0, 1, 50)
    assert (regions.ergosurface_radius(a, c) >= r_plus - 1e-12).all()
    # g_tt = 0 on the ergosurface (Kerr-Schild metric of the package)
    for cos2 in (0.0, 0.2, 0.7):
        r = float(regions.ergosurface_radius(a, cos2))
        th = np.arccos(np.sqrt(cos2))
        pos = np.array([np.sqrt(r * r + a * a) * np.sin(th), 0.0, r * np.cos(th)])
        assert abs(kerr.metric(pos, a)[0, 0]) < 1e-9


def test_flags_and_labels():
    a = 0.9
    cases = [(7.0, 0.03, "OUTSIDE ALL THE REGIONS"), (3.0, 0.0, "PHOTON REGION"), (1.8, 0.03, "ERGOSPHERE + PHOTON REGION"),
             (1.3, 0.03, "INSIDE THE EVENT HORIZON"), (0.4, 0.03, "INSIDE THE INNER HORIZON")]
    for r, cos2, name in cases:
        assert regions.label(regions.flags(a, r, cos2)) == name
    assert regions.label(regions.flags(a, 1.45, 0.9)) == "ERGOSPHERE"     # high latitude: r_E = 1.52, and below r_pro


def test_meridian_curves_lie_on_their_spheroids():
    a = 0.9
    c = regions.meridian_curves(a)
    r_plus, r_minus = regions.horizons(a)
    for key, r in (("horizon", r_plus), ("inner", r_minus)):
        rho, z = c[key][:, 0], c[key][:, 1]
        assert np.allclose(rho**2 / (r * r + a * a) + z**2 / r**2, 1.0, atol=1e-12)
    rho, z = c["ergo"][:, 0], c["ergo"][:, 1]
    assert rho.max() == pytest.approx(np.sqrt(4 + a * a), rel=1e-4) and z[0] == pytest.approx(r_plus)   # the ergosurface touches the horizon at the pole
    ph = c["photon"]
    assert ph[:, 1].max() > 1.0 and ph[:, 1].min() < -1.0 and abs(ph[:, 1].max() + ph[:, 1].min()) < 1e-9
    assert np.allclose(ph[0], [np.sqrt(regions.photon_bounds(a)[0] ** 2 + a * a), 0.0], atol=1e-6)   # starts on the equator
    assert c["isco"][0] == pytest.approx(np.sqrt(kerr.r_isco(a) ** 2 + a * a))
    assert regions.meridian_curves(0.0)["photon"] is None


@pytest.fixture(scope="module")
def drop():
    return T.Worldline(0.9, 8.0, 80.0, p_max=1e3)


def test_events_of_the_default_drop(drop):
    ev = regions.events(drop, 0.9)
    keys = [e["key"] for e in ev]
    assert keys == ["photon_in", "isco", "ergo", "photon_out", "r_plus", "r_minus", "end"] or \
        keys == ["photon_in", "isco", "ergo", "r_plus", "photon_out", "r_minus", "end"]
    taus = [e["tau"] for e in ev]
    assert taus == sorted(taus)
    by = {e["key"]: e for e in ev}
    assert by["photon_in"]["r"] == pytest.approx(regions.photon_bounds(0.9)[1], abs=0.02)   # enters through the retrograde edge
    assert by["isco"]["r"] == pytest.approx(kerr.r_isco(0.9), abs=0.01)
    assert by["r_plus"]["tau"] == pytest.approx(drop.crossing_times()["r_plus"], abs=2e-3)
    assert by["r_minus"]["tau"] == pytest.approx(drop.crossing_times()["r_minus"], abs=2e-3)
    assert by["ergo"]["r"] == pytest.approx(regions.ergosurface_radius(0.9, by["ergo"]["cos2"]), abs=0.01)
    assert by["end"]["tau"] == drop.tau_end


def test_events_when_the_camera_never_falls_in():
    w = T.Worldline(0.9, 8.0, 80.0, v_phi=0.3, p_max=1e3)       # periapsis at r = 3.04: inside the photon region only
    keys = [e["key"] for e in regions.events(w, 0.9)]
    assert "r_plus" not in keys and "isco" not in keys and "photon_in" in keys and keys[-1] == "end"
