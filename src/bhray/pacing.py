"""Pacing: how much of the camera's proper time passes per second of film.

"Uniform" pacing (a constant number of M of proper time per second) hides what happens in a fall from far away:
for the default drop every region boundary (ISCO, ergosurface, photon region, event horizon, inner horizon) is
crossed in the last 4 s of a 70 s film. "Ramps" keep the camera's own clock as the film's clock but let the
pace change smoothly with the camera's radius, slowing down toward the region boundaries:

    pace(tau) = base * w(r(tau))       [M of proper time per second of film]

with the weight w = 1 far away and smaller values at the radii of the regions, interpolated (linearly in
log w) between the knots below, and `base` chosen so that the whole film lasts `seconds`:

    film time t(tau) = integral_0^tau dtau' / (base w(r(tau')))   ->   t(tau_end) = seconds.

The film is still uniform in film time (frame k at t = k / fps): only the mapping to proper time changes, and the
pace is shown on the screen. r decreases monotonically along the worldlines of the film (released at rest in r), so
w can be a function of r.
"""

import numpy as np

from . import kerr, regions

# relative pace at each region radius (1 = cruise, far away). Tuned by hand on a 90 s film of the two default
# worldlines (ZAMO drop and the spiral v_phi 0.1, v_theta -0.15 from r0 = 8 M, a = 0.9): the first crossing at
# 42-45 s, then the crossings 3-15 s apart, 10-15 s between the horizons, the slowest pace 0.025-0.034 M/s.
RAMP_WEIGHTS = {"far": 1.0, "photon_outer": 0.6, "isco": 0.20, "ergo": 0.14, "photon_inner": 0.06,
                "r_plus": 0.05, "between": 0.15, "r_minus": 0.10, "inside": 0.10}


def ramp_knots(a, isco=None):
    """The (radius, weight) knots for spin a, sorted by increasing radius (duplicates, as for a = 0, merged).
    isco: the radius of the disk's inner edge (default the prograde ISCO; a retrograde disk's is beyond the photon
    region, so the cruise knot moves out with it)."""
    isco = kerr.r_isco(a) if isco is None else isco
    r_plus, r_minus = regions.horizons(a)
    r_pro, r_ret = regions.photon_bounds(a)
    w = RAMP_WEIGHTS
    pts = [(0.0, w["inside"]), (r_minus, w["r_minus"]), (0.5 * (r_plus + r_minus), w["between"]), (r_plus, w["r_plus"]),
           (r_pro, w["photon_inner"]), (2.0, w["ergo"]), (isco, w["isco"]), (r_ret, w["photon_outer"]),
           (max(1.6 * r_ret, 1.3 * isco), w["far"])]
    pts.sort()
    out = []
    for r, wt in pts:
        if out and r - out[-1][0] < 1e-9:
            out[-1] = (r, min(wt, out[-1][1]))
        else:
            out.append((r, wt))
    return out


class Pacing:
    """The map between film time and proper time for the worldline wl (trajectory.Worldline), spin a.

    mode: "ramps" (above) or "uniform" (w = 1); seconds: the length of the film (time of the last frame).
    far_slope (ramps only): beyond the outermost knot r_far the weight grows as (r / r_far)^far_slope, so a
    fall from far away goes quickly through the approach (0: w = 1 out there, as before; 2: from r0 = 20 M,
    a = 0.9, the camera reaches 8 M at 31 s of 90 s, against 67 s with 0).
    Attributes: taus, radius, weight (arrays on a fine grid of proper time), film_t (film time of each),
    cruise (= base, the pace where w = 1, in M per second), seconds."""

    def __init__(self, wl, a, mode="ramps", seconds=90.0, n=20000, isco=None, far_slope=0.0):
        if mode not in ("ramps", "uniform"):
            raise ValueError("mode must be 'ramps' or 'uniform'")
        self.a, self.mode, self.seconds, self.tau_end = a, mode, float(seconds), wl.tau_end
        self.taus = np.linspace(0.0, wl.tau_end, n)
        self.radius = np.array([wl.radius(t) for t in self.taus])
        if mode == "uniform":
            self.weight = np.ones(n)
        else:
            knots = np.array(ramp_knots(a, isco))
            self.weight = np.exp(np.interp(self.radius, knots[:, 0], np.log(knots[:, 1])))
            if far_slope:
                self.weight *= np.maximum(self.radius / knots[-1, 0], 1.0) ** far_slope
        inv = 1.0 / self.weight
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(self.taus))])
        self.cruise = cum[-1] / self.seconds
        self.film_t = cum / self.cruise

    def tau_at(self, t):
        """Proper time at film time t (seconds; arrays allowed)."""
        return np.interp(t, self.film_t, self.taus)

    def film_time_at(self, tau):
        """Film time at proper time tau."""
        return np.interp(tau, self.taus, self.film_t)

    def pace_at(self, t):
        """Pace (M of proper time per second of film) at film time t."""
        return self.cruise * np.interp(t, self.film_t, self.weight)

    def curve(self, n=240):
        """(film time, pace) on n points: the whole plan, for the plot on the screen."""
        t = np.linspace(0.0, self.seconds, n)
        return t, self.pace_at(t)

    def describe(self, events):
        """Text lines: cruise pace, slowest pace, and the film time of each event."""
        slow = self.cruise * self.weight.min()
        lines = [f"pacing '{self.mode}': {self.seconds:g} s of film for {self.tau_end:.3f} M of proper time; cruise "
                 f"{self.cruise:.3f} M/s, slowest {slow:.3f} M/s (x{self.weight.min():.2f})"]
        prev = None
        for e in events:
            t = float(self.film_time_at(e["tau"]))
            lines.append(f"   {e['key']:11s} tau = {e['tau']:7.3f}  r = {e['r']:6.3f}  film {t:6.2f} s"
                         + ("" if prev is None else f"   (+{t - prev:4.1f} s)"))
            prev = t
        return lines
