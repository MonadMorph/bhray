"""Image orders of the thin disk, Schwarzschild, camera at rest on the axis at r = 100 M (everything is round).

  1. the shadow edge: the last ray that falls in is at sin(alpha) = 3 sqrt(3) sqrt(1 - 2/r) / r (critical impact
     parameter 3 sqrt(3) M, seen by a static observer);
  2. the orders grow toward the edge, and the width ratio of successive rings approaches e^pi (the Lyapunov
     exponent of the photon sphere is pi: Johnson et al. 2020, doi 10.1126/sciadv.aaz1310): n = 2 / n = 3 within 5 %;
  3. the count does not depend on the chunk size.
"""

import dataclasses

import numpy as np
import pytest

from bhray import camera, cpu, kerr, rings

R = 100.0


def cut(n_rays, lo_deg, hi_deg):
    """A one-row camera on the axis whose pixels look at angles lo..hi (degrees) from the direction to the hole."""
    center = 0.5 * (lo_deg + hi_deg)
    half = np.radians(0.5 * (hi_deg - lo_deg))
    cam = camera.static_camera(R, 0.0, 0.0, n_rays, 1, 2 * np.degrees(half), up=(1.0, 0.0, 0.0))
    psi = np.radians(center)
    E = cam.tetrad.copy()
    E[1], E[2] = np.cos(psi) * cam.tetrad[1] + np.sin(psi) * cam.tetrad[2], -np.sin(psi) * cam.tetrad[1] + np.cos(psi) * cam.tetrad[2]
    cam = dataclasses.replace(cam, tetrad=E, e_low=E @ kerr.metric(cam.pos, 0.0))
    u = (2.0 * (np.arange(n_rays) + 0.5) / n_rays - 1.0) * np.tan(half)
    states, pts = cpu.camera_rays(cam)
    return np.degrees(psi + np.arctan(u)), states.reshape(-1, 7), pts.reshape(-1)


@pytest.fixture(scope="module")
def edge_cut():
    ang, states, pts = cut(4000, 2.940, 2.975)
    params = cpu.trace_params(0.0, r_out=30.0, eps=0.005)
    rec, order = rings.trace_with_order(states, pts, params)
    return ang, rec, order, states, pts, params


def test_shadow_edge_is_at_the_critical_impact_parameter(edge_cut):
    ang, rec, order, *_ = edge_cut
    want = np.degrees(np.arcsin(3 * np.sqrt(3) * np.sqrt(1 - 2 / R) / R))
    hole = np.flatnonzero(rec["status"] == cpu.HORIZON)
    assert (rec["status"][:hole[-1] + 1] == cpu.HORIZON).all()          # one edge: everything inside falls in
    assert abs(ang[hole[-1]] - want) < 2 * (ang[1] - ang[0])


def test_orders_grow_toward_the_edge_and_shrink_by_e_to_the_pi(edge_cut):
    ang, rec, order, *_ = edge_cut
    disk = rec["status"] == cpu.DISK
    o = order[disk]
    assert o.max() >= 4 and np.all(np.diff(o) <= 0)                     # outward from the edge the order never grows
    step = ang[1] - ang[0]
    w = {k: (disk & (order == k)).sum() * step for k in (2, 3)}
    assert w[3] > 20 * step                                             # n = 3 resolved (more than 20 rays)
    assert w[2] / w[3] == pytest.approx(np.exp(np.pi), rel=0.05)


def test_the_order_does_not_depend_on_the_chunk_size(edge_cut, monkeypatch):
    ang, rec, order, states, pts, params = edge_cut
    sel = slice(0, 4000, 7)
    monkeypatch.setattr(rings, "CHUNK", 3)
    rec3, order3 = rings.trace_with_order(states[sel], pts[sel], params)
    assert (order3 == order[sel]).all() and (rec3["status"] == rec["status"][sel]).all()
    with pytest.raises(ValueError):
        rings.trace_with_order(states[:2], pts[:2], cpu.trace_params(0.0, disk_mode="slab"))
