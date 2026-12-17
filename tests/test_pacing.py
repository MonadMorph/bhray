"""Tests of pacing.py: the map from film time to proper time is a monotone, continuous, invertible function that ends
at the end of the worldline after `seconds`; uniform pacing is linear; the ramps slow the film down at the region
boundaries and give every crossing its own stretch of film."""

import numpy as np
import pytest

from bhray import pacing, regions
from bhray import trajectory as T


@pytest.fixture(scope="module")
def drop():
    return T.Worldline(0.9, 8.0, 80.0, p_max=1e3)


@pytest.fixture(scope="module")
def ramps(drop):
    return pacing.Pacing(drop, 0.9, "ramps", 90.0, n=6000)


def test_uniform_pacing_is_linear(drop):
    p = pacing.Pacing(drop, 0.9, "uniform", 70.0, n=3000)
    assert p.cruise == pytest.approx(drop.tau_end / 70.0, rel=1e-9)
    t = np.linspace(0, 70, 11)
    assert np.allclose(p.tau_at(t), t * drop.tau_end / 70.0, rtol=1e-9, atol=1e-9)
    assert np.allclose(p.pace_at(t), p.cruise)


def test_ramps_cover_the_whole_worldline_in_the_given_time(ramps, drop):
    assert ramps.film_t[0] == 0.0 and ramps.film_t[-1] == pytest.approx(90.0, rel=1e-12)
    assert (np.diff(ramps.film_t) > 0).all()
    assert ramps.tau_at(0.0) == 0.0 and ramps.tau_at(90.0) == pytest.approx(drop.tau_end)
    taus = np.linspace(0, drop.tau_end, 50)
    assert np.allclose(ramps.tau_at(ramps.film_time_at(taus)), taus, atol=1e-9)         # inverse maps


def test_the_pace_is_the_derivative_of_proper_time_in_film_time(ramps):
    t = np.linspace(1.0, 89.0, 40)
    h = 1e-3
    numeric = (ramps.tau_at(t + h) - ramps.tau_at(t - h)) / (2 * h)
    assert np.allclose(numeric, ramps.pace_at(t), rtol=1.5e-2)   # the 6000-point grid of the fixture: measured 0.8 % at the worst point


def test_ramps_slow_down_at_the_regions_and_run_at_cruise_far_away(ramps, drop):
    r_plus = regions.horizons(0.9)[0]
    t_hor = float(ramps.film_time_at(drop.crossing_times()["r_plus"]))
    assert ramps.pace_at(t_hor) < 0.07 * ramps.cruise
    assert ramps.pace_at(0.0) == pytest.approx(ramps.cruise, rel=1e-9)      # r0 = 8 M is beyond the 'far' knot
    assert ramps.pace_at(1.0) == pytest.approx(ramps.cruise, rel=0.05)
    assert ramps.cruise * ramps.weight.min() > 0.02                         # never slower than 0.02 M/s (frames stay distinct)
    assert r_plus > 1.0


def test_the_pace_never_jumps(ramps):
    t, pace = ramps.curve(2000)
    assert np.abs(np.diff(np.log(pace))).max() < 0.15      # continuous: log pace changes by < 15 % between samples


def test_every_crossing_gets_its_own_stretch_of_film(ramps, drop):
    ev = regions.events(drop, 0.9)
    times = [float(ramps.film_time_at(e["tau"])) for e in ev]
    assert times == sorted(times)
    gaps = np.diff(times)
    assert gaps[:-1].min() > 3.0 and gaps[-1] > 1.0          # measured: 3.5 s at the shortest; the last (r_- to the end) 1.8 s
    assert times[0] > 30.0                                   # the quiet approach is not the whole film


def test_knots_and_arguments():
    for a in (0.0, 0.5, 0.9):
        k = pacing.ramp_knots(a)
        r = [x[0] for x in k]
        assert r == sorted(r) and len(set(r)) == len(r)
    with pytest.raises(ValueError):
        pacing.Pacing(T.Worldline(0.9, 8.0, 80.0, p_max=1e3), 0.9, "fast", 10.0)


def test_far_pace_speeds_up_the_approach_only():
    """far_slope: beyond the outermost knot the pace grows as (r / r_far)^far_slope; inside it the weights are those
    of the ramps; the film still lasts `seconds`; from r0 = 20 M the approach to 8 M takes much less of the film."""
    far = T.Worldline(0.9, 20.0, 80.0, p_max=1e3)
    base = pacing.Pacing(far, 0.9, "ramps", 90.0, n=6000)
    fast = pacing.Pacing(far, 0.9, "ramps", 90.0, n=6000, far_slope=2.0)
    r_far = pacing.ramp_knots(0.9)[-1][0]
    assert fast.film_t[-1] == pytest.approx(90.0, rel=1e-9)
    inside = base.radius <= r_far
    assert np.allclose(fast.weight[inside], base.weight[inside], rtol=1e-12)
    out = ~inside
    assert np.allclose(fast.weight[out], (base.radius[out] / r_far) ** 2, rtol=1e-12)
    t8 = lambda p: float(np.interp(-8.0, -p.radius, p.film_t))
    assert t8(base) > 60.0 and t8(fast) < 35.0
    assert pacing.Pacing(far, 0.9, "ramps", 90.0, n=6000, far_slope=0.0).weight == pytest.approx(base.weight)
