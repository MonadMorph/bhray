"""Tests of the slab disk (disk_mode 1), on the CPU library (the GPU is compared in test_gpu.py).

  1. the tables the kernels interpolate (blackbody XYZ, gas temperature) against direct evaluation;
  2. the absorption coefficient integrates to the vertical optical depth;
  3. the gas redshift g = 1 / (p . u) against an independent NumPy computation with the metric;
  4. the transfer through a plane layer far from the hole against the analytic solution
         trans = exp(-tau / cos i),   light = B(T) (1 - trans)
     (rays in the x-z plane meet gas moving along y: no first-order Doppler shift);
  5. the opaque, thin limit against the opaque sheet (disk_mode 0): the same image.
"""

import numpy as np
import pytest
from scipy import integrate

from bhray import camera, color, cpu, disk_model, kerr


@pytest.fixture(autouse=True)
def tables():
    """The CPU library keeps the tables in a global: set a sane default before every test."""
    unit = disk_model.temperature_unit_for_peak(4500.0, 0.9)
    cpu.set_slab_tables(disk_model.kernel_temperature_table(0.9, unit, kerr.r_isco(0.9), 40.0), color.kernel_xyz_table())


def slab_params(a=0.9, **kw):
    kw.setdefault("r_out", 40.0)
    return cpu.trace_params(a, disk_mode="slab", **kw)


def test_blackbody_table_matches_direct_integration():
    # Linear interpolation in log T of a steeply falling exponential: the relative error grows toward cold
    # temperatures (0.45 % at 500 K, where the light is 1e-5 of the peak), and is 0.2 % above 2000 K.
    for T in (500.0, 1.0e3, 3.0e3, 6500.0, 1.0e5, 1.0e7, 5.0e8):
        assert cpu.blackbody_xyz(T) == pytest.approx(color.blackbody_xyz(T), rel=1e-2 if T < 2000 else 2e-3)
    assert (cpu.blackbody_xyz(300.0) == 0).all() and (cpu.blackbody_xyz(0.0) == 0).all()


def test_temperature_table_matches_the_model():
    a, r_in, r_out = 0.9, kerr.r_isco(0.9), 40.0
    unit = disk_model.temperature_unit_for_peak(4500.0, a)
    cpu.set_slab_tables(disk_model.kernel_temperature_table(a, unit, r_in, r_out), color.kernel_xyz_table())
    p = slab_params(a)
    r = r_in * np.array([1.05, 1.3, 2.0, 4.0, 9.0])
    got = np.array([cpu.slab_temperature(p, x) for x in r])
    assert got == pytest.approx(disk_model.temperature(r, a, unit), rel=2e-3)
    assert cpu.slab_temperature(p, r_in) == 0.0 and cpu.slab_temperature(p, 0.5 * r_in) == 0.0
    assert max(got) <= 4500.0 * (1 + 1e-3)


def test_trace_params_limits_the_step_in_a_thin_layer():
    # the exact optical depth per step (slab_exact, the default) needs no cap
    assert slab_params(slab_h=0.01).eps == 0.01
    assert slab_params(slab_h=0.05, slab_exact=False).eps == pytest.approx(0.01)
    assert slab_params(slab_h=0.01, slab_exact=False).eps == pytest.approx(0.0025)
    assert cpu.trace_params(0.9).eps == 0.01


@pytest.mark.parametrize("r", [3.0, 5.0, 10.0, 20.0])
def test_absorption_integrates_to_the_vertical_optical_depth(r):
    p = slab_params(slab_h=0.05, slab_tau=100.0, slab_slope=1.5, slab_taper=15.0, slab_inner=0.2)
    r_in = p.disk_r_in
    # independent formula for the optical depth
    s = np.clip((r - r_in) / (0.2 * r_in), 0, 1)
    tau = 100.0 * (r / r_in) ** -1.5 * np.exp(-((r / 15.0) ** 4)) * s * s * (3 - 2 * s)
    assert cpu.slab_tau(p, r) == pytest.approx(tau, rel=1e-9)
    H = 0.05 * r
    z = np.linspace(-6.5 * H, 6.5 * H, 4001)
    total = integrate.trapezoid([cpu.slab_alpha(p, r, zz) for zz in z], z)
    assert total == pytest.approx(tau, rel=2e-4)           # (the layer is cut at 6 H: erf(6/sqrt 2) = 1 - 2e-9)
    assert cpu.slab_alpha(p, r, 7 * H) == 0.0              # nothing beyond 6 H
    assert cpu.slab_alpha(p, 0.9 * r_in, 0.0) == 0.0 and cpu.slab_alpha(p, 41.0, 0.0) == 0.0


@pytest.mark.parametrize("sense", [1.0, -1.0])
def test_gas_g_against_an_independent_computation(sense):
    """sense +1: prograde gas, Omega = 1/(r^{3/2} + a); -1: retrograde, Omega = -1/(r^{3/2} - a). (Where the gas
    cannot move that way, e.g. retrograde inside 4 M, the kernel returns 0: not sampled here.)"""
    rng = np.random.default_rng(3)
    for a in (0.0, 0.6, 0.99):
        for _ in range(40):
            # retrograde circular motion needs r beyond the retrograde photon orbit (up to 4 M): start at 4.5 M
            r = rng.uniform(3.0 if sense > 0 else 4.5, 30.0)
            th = np.arccos(rng.uniform(-0.2, 0.2))
            phi = rng.uniform(-np.pi, np.pi)
            rho = np.sqrt(r * r + a * a) * np.sin(th)
            pos = np.array([rho * np.cos(phi), rho * np.sin(phi), r * np.cos(th)])
            p = rng.normal(size=3)
            r_true = kerr.ks_radius(pos, a)
            pt = rng.uniform(0.8, 1.2)
            # u = u^t (1, -Omega y, Omega x, 0), normalized with the metric
            omega = sense / (r_true**1.5 + sense * a)
            v = np.array([1.0, -omega * pos[1], omega * pos[0], 0.0])
            ut = 1.0 / np.sqrt(-v @ kerr.metric(pos, a) @ v)
            p_low = np.array([pt, *p])
            want = 1.0 / (ut * (p_low @ v))
            got = cpu.gas_g(np.concatenate([[0.0], pos, p]), pt, a, sense)
            assert got == pytest.approx(want, rel=1e-10)
    # in the equatorial plane u^t is the closed form of the circular orbit (Bardeen, Press & Teukolsky 1972)
    a, r = 0.6, 7.0
    pos = np.array([r, 0.0, 0.0]) * np.array([np.sqrt(1 + (a / r) ** 2), 0, 1])[0]  # x = sqrt(r^2 + a^2) at phi = 0, z = 0
    pos = np.array([np.sqrt(r * r + a * a), 0.0, 0.0])
    p = np.array([0.3, -0.2, 0.0])
    sa = sense * a
    ut = (r**1.5 + sa) / np.sqrt(r**1.5 * (r**1.5 - 3 * np.sqrt(r) + 2 * sa))
    omega = sense / (r**1.5 + sa)
    L = pos[0] * p[1] - pos[1] * p[0]
    assert cpu.gas_g(np.concatenate([[0.0], pos, p]), 0.9, a, sense) == pytest.approx(1.0 / (ut * (0.9 + omega * L)), rel=1e-12)


# ---------------------------------------------------------------- transfer through a plane layer
T_FAR = 1.0e6  # hot: the visible light is on the Rayleigh-Jeans tail, so a 2 % change of g changes it by 2 %


def far_layer(tau0):
    """A plane-parallel layer at r = 2500...8000 M (curvature and rotation negligible: v = 0.02 c), uniform in r
    (no slope, no taper, hard inner edge) and of constant thickness H = 125 M (slab_flare = -1 cancels the
    factor r of H = slab_h r: a wedge would change the slant optical depth), at a temperature T_FAR; a
    camera at rest above it."""
    a = 0.0
    params = cpu.trace_params(a, r_in=2500.0, r_out=8000.0, r_escape=3.0e4, disk_mode="slab", slab_h=0.05,
                              slab_flare=-1.0, slab_tau=tau0, slab_slope=0.0, slab_taper=1.0e9, slab_inner=0.0, max_steps=200_000)
    cpu.set_slab_tables(np.full(disk_model.KERNEL_TEMP_N, T_FAR, np.float32), color.kernel_xyz_table())
    pos = np.array([3000.0, 0.0, 1500.0])
    cam = camera.make_camera(camera.static_velocity(pos, a), pos, a, 8, 8, 40.0, forward=(0, 0, -1), up=(1, 0, 0))
    return params, cam


@pytest.mark.parametrize("tau0", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("incl_deg", [0.0, 30.0, 60.0])
def test_transfer_through_a_layer_matches_the_analytic_solution(tau0, incl_deg):
    params, cam = far_layer(tau0)
    i = np.radians(incl_deg)
    rec = cpu.trace_directions(cam, [[np.cos(i), 0.0, np.sin(i)]], params)[0]   # (forward, right, up): tilted toward +x
    expected_trans = np.exp(-tau0 / np.cos(i))
    assert rec["trans"] == pytest.approx(expected_trans, rel=1.2e-2)
    Y = cpu.blackbody_xyz(T_FAR)[1]
    assert rec["acc_y"] == pytest.approx(Y * (1 - expected_trans), rel=1.5e-2)
    # the color of the light is that of the blackbody (the g shift is far below 1 %)
    xyz = np.array([rec["acc_x"], rec["acc_y"], rec["acc_z"]])
    assert xyz / xyz[1] == pytest.approx(cpu.blackbody_xyz(T_FAR) / Y, rel=1e-2)
    assert rec["status"] in (cpu.ESCAPED, cpu.DISK)


def test_a_very_opaque_layer_absorbs_the_ray_and_shows_its_own_light():
    params, cam = far_layer(500.0)
    rec = cpu.trace_directions(cam, [[1.0, 0.0, 0.0]], params)[0]
    assert rec["status"] == cpu.DISK and rec["trans"] < 2e-4
    assert rec["acc_y"] == pytest.approx(cpu.blackbody_xyz(T_FAR)[1], rel=1e-2)   # B(T), g = 1: the first gas met


# ---------------------------------------------------------------- the opaque limit is the sheet
def test_opaque_thin_limit_reproduces_the_sheet():
    """Seen nearly face-on (rays hit the disk almost vertically), a very opaque thin layer is the sheet: its
    light is that of the blackbody at g T of the first gas met. (Seen obliquely the photosphere, ~3.5 H above
    the midplane, is met at a slightly larger radius: with the temperature falling as r^(-3/4) and the
    4500 K spectrum on its Wien tail, 2 % in radius is 20 % in luminance, so the limit is not sharp there.)"""
    a, r_out = 0.9, 15.0
    unit = disk_model.temperature_unit_for_peak(4500.0, a)
    r_in = kerr.r_isco(a)
    cpu.set_slab_tables(disk_model.kernel_temperature_table(a, unit, r_in, r_out), color.kernel_xyz_table())
    cam = camera.static_camera(40.0, 15.0, a, 64, 36, 60.0)
    sheet = cpu.trace_image(cam, cpu.trace_params(a, r_out=r_out))
    slab = cpu.trace_image(cam, cpu.trace_params(a, r_out=r_out, disk_mode="slab", slab_h=0.004, slab_tau=1.0e4,
                                                  slab_slope=0.0, slab_taper=1.0e9, slab_inner=0.0))
    lit_sheet, lit_slab = sheet["status"] == cpu.DISK, slab["status"] == cpu.DISK
    both = lit_sheet & lit_slab
    assert lit_sheet.sum() > 800
    assert (lit_sheet == lit_slab).mean() > 0.97          # the same pixels are on the disk (edges move by ~H)
    table = color.blackbody_table()
    want = table.xyz(sheet["disk_g"][both] * disk_model.temperature(sheet["disk_r"][both], a, unit))[:, 1]
    got = slab["acc_y"][both]
    rel = np.abs(got / want - 1)
    assert np.median(rel) < 0.02 and np.quantile(rel, 0.9) < 0.08
    # nothing gets through where the ray ended in the layer, and the sky is seen elsewhere
    assert (slab["trans"][lit_slab] < 2e-4).all()
    assert (slab["trans"][slab["status"] == cpu.ESCAPED] > 0.999).mean() > 0.99


# The emission sub-samples along a step through streaked gas (slab_sample)
def test_sub_samples_of_the_emission_remove_the_aliasing_of_the_streaks():
    """A grazing view of the streaked thin disk: at eps 0.02 one sample per step aliases the pattern; with the
    emission sampled every 0.005 r the light is close to that of a fine step (eps 0.004), at a fraction of its steps.
    Without streaks slab_sample changes nothing."""
    a = 0.9
    cam = camera.static_camera(30.0, 86.0, a, 48, 27, 30.0)
    kw = dict(r_out=40.0, slab_h=0.02, streaks=0.8, max_steps=200_000)
    fine = cpu.trace_image(cam, slab_params(eps=0.004, **kw))
    one = cpu.trace_image(cam, slab_params(eps=0.02, slab_sample=0.0, **kw))
    sub = cpu.trace_image(cam, slab_params(eps=0.02, slab_sample=0.005, **kw))
    lit = fine["acc_y"] > 1e-3 * fine["acc_y"].max()
    assert lit.sum() > 100
    err_one = np.abs(one["acc_y"] - fine["acc_y"])[lit] / fine["acc_y"][lit]
    err_sub = np.abs(sub["acc_y"] - fine["acc_y"])[lit] / fine["acc_y"][lit]
    assert np.quantile(err_sub, 0.95) < 0.5 * np.quantile(err_one, 0.95)
    assert sub["steps"].mean() < 0.3 * fine["steps"].mean()
    smooth = dict(kw, streaks=0.0)
    assert np.array_equal(cpu.trace_image(cam, slab_params(eps=0.02, slab_sample=0.0, **smooth)),
                          cpu.trace_image(cam, slab_params(eps=0.02, slab_sample=0.005, **smooth)))
