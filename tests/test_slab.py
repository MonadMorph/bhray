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


# ---------------------------------------------------------------- the disk's inner edge
@pytest.mark.parametrize("rotation", ["prograde", "retrograde"])
@pytest.mark.parametrize("a", [0.0, 0.6, 0.9])
def test_plunging_gas_follows_the_isco_geodesic(a, rotation):
    """Inside the ISCO the gas moves on the equatorial geodesic with the ISCO orbit's E and L (Cunningham 1975).
    disk_model.plunge_velocity, mapped to Cartesian Kerr-Schild (x + i y = (r + i a) e^{i phi} in the plane), is a
    unit timelike vector with -u_t = E and u_phi = L (from the metric, not the Boyer-Lindquist formulas it is
    built from), through the event horizon down to the gas's inner end between the horizons (both forms of the
    formulas: P > 0 and, prograde between the horizons, P < 0); the kernels' g of the plunging gas is 1 / (p . u)
    for it, and outside the ISCO the gas rotates as before."""
    params = slab_params(a, disk_rotation=rotation, plunge=0.08, isco_flux=0.3)
    E, L, r_in = params.plunge_e, params.plunge_l, params.disk_r_in
    assert r_in == pytest.approx(kerr.r_isco(disk_model.disk_spin(a, rotation)))
    r_minus = 1 - np.sqrt(1 - a * a)
    assert r_minus < params.plunge_r < 0.5 * kerr.r_horizon(a) + 0.5 * r_minus   # well inside the event horizon
    assert float(disk_model.plunge_velocity(params.plunge_r, a, E, L)[1]) <= 200.0 * (1 + 1e-6)
    rng = np.random.default_rng(8)
    P_min = np.inf
    for r in np.geomspace(params.plunge_r * 1.001, r_in * 0.999, 25):
        P_min = min(P_min, E * (r * r + a * a) - a * L)
        ur, ut, uph = disk_model.plunge_velocity(r, a, E, L)
        phi = rng.uniform(-np.pi, np.pi)
        x, y = np.real((r + 1j * a) * np.exp(1j * phi)), np.imag((r + 1j * a) * np.exp(1j * phi))
        pos = np.array([x, y, 0.0])
        S = r * r + a * a
        u = np.array([ut, (r * x + a * y) / S * ur - y * uph, (r * y - a * x) / S * ur + x * uph, 0.0])
        g = kerr.metric(pos, a)
        assert u @ g @ u == pytest.approx(-1.0, abs=1e-9)
        assert -(g @ u)[0] == pytest.approx(E, rel=1e-10)
        assert u @ g @ np.array([0.0, -y, x, 0.0]) == pytest.approx(L, rel=1e-10, abs=1e-12)
        assert ur < 0
        p = 0.1 * rng.normal(size=3)
        pt = rng.uniform(0.8, 1.2)
        want = np.array([pt, *p]) @ u
        if want <= 0:                             # deep inside the gas moves nearly at c: keep p . u > 0
            p = -p
            want = np.array([pt, *p]) @ u
        assert want > 0
        got = cpu.slab_gas_g(np.concatenate([[0.0], pos, p]), params, pt)
        assert got == pytest.approx(1.0 / want, rel=1e-9)
        assert cpu.slab_gas_g(np.concatenate([[0.0], pos, p]), params, -pt) == 0.0   # p . u < 0: no light
    assert (P_min < 0) == (rotation == "prograde" and a > 0)   # both forms were tested
    r = 1.5 * r_in
    pos = np.array([np.sqrt(r * r + a * a), 0.0, 0.0])
    state = np.concatenate([[0.0], pos, [0.3, -0.2, 0.1]])
    assert cpu.slab_gas_g(state, params, 0.9) == cpu.gas_g(state, 0.9, a, params.disk_sense)


@pytest.mark.parametrize("a", [0.0, 0.9, -0.9])
def test_isco_torque_sets_the_flux_at_the_isco(a):
    """isco_flux f: F(r_isco) = f times the zero-torque peak flux; the flux is raised everywhere; t_peak stays the
    hottest gas; f = 0 is Novikov-Thorne (zero at the ISCO)."""
    r_ms = kerr.r_isco(a)
    peak = disk_model.peak_flux(a)
    assert disk_model.flux(np.array([r_ms]), a)[0] == pytest.approx(0.0, abs=1e-12 * peak)
    for f in (0.1, 0.3, 1.0):
        assert disk_model.flux(np.array([r_ms]), a, f)[0] == pytest.approx(f * peak, rel=1e-9)
        r = r_ms * np.geomspace(1.001, 50.0, 200)
        assert np.all(disk_model.flux(r, a, f) > disk_model.flux(r, a))
        unit = disk_model.temperature_unit_for_peak(3500.0, a, f)
        assert disk_model.peak_temperature(a, unit, f) == pytest.approx(3500.0)
        assert disk_model.temperature(r, a, unit, f).max() <= 3500.0 * (1 + 1e-9)


def test_plunging_region_joins_the_disk_at_the_isco():
    """With the plunging region the gas's temperature, optical depth and streak pattern are continuous across the
    ISCO; the density thins toward the horizon and is 0 there; the gas inside crossed the ISCO earlier (delay > 0)
    and turned with the hole (prograde)."""
    a = 0.9
    params = slab_params(a, plunge=0.08, plunge_beta=1.5, isco_flux=0.3, streaks=1.2, slab_inner=0.0)
    unit = disk_model.temperature_unit_for_peak(3500.0, a, 0.3)
    cpu.set_tables_for(params, unit)
    r_in, r_h = params.disk_r_in, params.plunge_r
    lo, hi = r_in * (1 - 1e-5), r_in * (1 + 1e-5)
    assert cpu.slab_temperature(params, lo) == pytest.approx(cpu.slab_temperature(params, hi), rel=1e-3)
    assert cpu.slab_temperature(params, hi) == pytest.approx(disk_model.temperature(r_in, a, unit, 0.3), rel=2e-3)
    assert cpu.slab_tau(params, lo) == pytest.approx(cpu.slab_tau(params, hi), rel=1e-3)
    for t, phi in [(0.0, 0.3), (123.0, 2.0), (-40.0, -1.1)]:
        def lf(r):
            return cpu.streak_log_flux(params, t, r * np.cos(phi), r * np.sin(phi), r)
        assert lf(lo) == pytest.approx(lf(hi), abs=1e-3)
    r = np.geomspace(r_h * 1.0001, r_in * 0.999, 40)
    tau = np.array([cpu.slab_tau(params, x) for x in r])
    assert np.all(tau >= 0) and tau[0] < 1e-3 * tau[-1]
    assert cpu.slab_tau(params, r_h * 0.99) == 0.0
    assert np.array([cpu.slab_temperature(params, x) for x in r]) == pytest.approx(
        cpu.slab_temperature(params, hi) * (r / r_in) ** 1.5, rel=5e-3)
    table = disk_model.plunge_table(a, params.plunge_e, params.plunge_l, r_h, r_in, 0.08, 1.5, 1000.0)
    assert table[-1, 1] == pytest.approx(1.0) and table[-1, 2] == 0.0 and table[-1, 3] == 0.0
    assert np.all(np.diff(table[:, 2]) <= 0) and np.all(np.diff(table[:, 3]) <= 0) and table[0, 3] > 0
    # the density from the disk's inflow speed u_i at the ISCO (continuity): (r_in / r) u_i / sqrt(u_i^2 + u^r^2)
    thin = disk_model.plunge_table(a, params.plunge_e, params.plunge_l, r_h, r_in, 0.08, 1.5, 1000.0, inflow=0.002)
    rt = r_h * (r_in / r_h) ** np.linspace(0, 1, disk_model.PLUNGE_N)
    ur = disk_model.plunge_velocity(rt, a, params.plunge_e, params.plunge_l)[0]
    far = rt > 1.1 * r_h                                     # away from the fade at the inner end
    assert thin[far, 1] == pytest.approx((r_in / rt[far]) * 0.002 / np.sqrt(0.002**2 + ur[far] ** 2), rel=1e-5)
    assert np.array_equal(thin[:, 2:], table[:, 2:])         # the streaks' flow is the same
    assert thin[-1, 1] == pytest.approx(1.0) and np.all(thin[1:-1, 1] < table[1:-1, 1])   # (both 0 at the inner end)


@pytest.mark.parametrize("beta", [6.0, 1.5])
def test_early_stop_with_plunging_gas_changes_nothing(beta):
    """With the plunging region the early stop (r_fall) only ends rays where the gas is colder than 200 K (beta 6:
    below about 1.6 M for a = 0.9; beta 1.5: nowhere outside r_+): the image is the one without the stop."""
    a = 0.9
    unit = disk_model.temperature_unit_for_peak(3500.0, a, 0.3)
    cam = camera.static_camera(4.0, 80.0, a, 48, 27, 60.0)
    kw = dict(plunge=0.08, plunge_beta=beta, isco_flux=0.3, slab_h=0.01)
    off, gated = slab_params(a, r_fall=0.0, **kw), slab_params(a, r_fall=kerr.r_photon_prograde(a), **kw)
    cpu.set_tables_for(off, unit)
    img_off, img_gated = cpu.trace_image(cam, off), cpu.trace_image(cam, gated)
    for k in ("acc_x", "acc_y", "acc_z"):
        assert np.allclose(img_gated[k], img_off[k], rtol=1e-9, atol=1e-12 * img_off["acc_y"].max())
    stopped_early = np.mean(img_gated["steps"] < img_off["steps"])
    assert (stopped_early > 0.01) == (beta == 6.0)


def test_streaks_of_the_plunging_gas_are_fainter():
    """plunge_streaks q: inside 0.75 r_in the streak sigma of the plunging gas is q times the disk's (for the same
    pattern value f), at the ISCO it is the disk's (continuous), in between a smoothstep."""
    a = 0.9
    unit = disk_model.temperature_unit_for_peak(3500.0, a, 0.3)
    full = slab_params(a, plunge=0.08, isco_flux=0.3, streaks=1.2)
    faint = slab_params(a, plunge=0.08, isco_flux=0.3, streaks=1.2, plunge_streaks=0.25)
    cpu.set_tables_for(full, unit)
    r_in = full.disk_r_in
    for r, factor in [(0.6 * r_in, 0.25), (0.7 * r_in, 0.25), (0.875 * r_in, 0.625), (r_in * (1 - 1e-9), 1.0)]:
        for t, phi in [(0.0, 0.3), (77.0, -2.0)]:
            x, y = r * np.cos(phi), r * np.sin(phi)
            f = (cpu.streak_log_flux(full, t, x, y, r) + 0.5 * 1.2**2) / 1.2
            amp = 1.2 * factor
            assert cpu.streak_log_flux(faint, t, x, y, r) == pytest.approx(amp * f - 0.5 * amp * amp, rel=1e-6, abs=1e-6)


def test_streak_contrast_grows_outward():
    """streak_grow: the log flux of the streaks is amp f - amp^2 / 2 with amp = streaks (1 + grow (r / taper)^2),
    for the same pattern value f."""
    p0 = slab_params(streaks=1.2, slab_taper=20.0)
    p1 = slab_params(streaks=1.2, slab_taper=20.0, streak_grow=0.5)
    rng = np.random.default_rng(2)
    for _ in range(30):
        r, phi, t = rng.uniform(3.0, 35.0), rng.uniform(-np.pi, np.pi), rng.uniform(0, 500.0)
        x, y = r * np.cos(phi), r * np.sin(phi)
        f = (cpu.streak_log_flux(p0, t, x, y, r) + 0.5 * 1.2**2) / 1.2
        amp = 1.2 * (1 + 0.5 * (r / 20.0) ** 2)
        assert cpu.streak_log_flux(p1, t, x, y, r) == pytest.approx(amp * f - 0.5 * amp * amp, rel=1e-9, abs=1e-9)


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


def test_streaks_change_the_brightness_not_the_colour():
    """The streak pattern scales the light of the gas, not its temperature: with streaks the chromaticity of each
    pixel is that of the smooth disk (the blackbody at g T), while the brightness varies by large factors."""
    a = 0.9
    cam = camera.static_camera(30.0, 80.0, a, 64, 36, 35.0)
    kw = dict(r_out=40.0, slab_h=0.01)
    smooth = cpu.trace_image(cam, slab_params(streaks=0.0, **kw))
    streaky = cpu.trace_image(cam, slab_params(streaks=1.6, **kw))
    lit = (smooth["acc_y"] > 1e-3 * smooth["acc_y"].max()) & (streaky["acc_y"] > 1e-3 * streaky["acc_y"].max())
    assert lit.sum() > 300

    def xy(rec):
        s = rec["acc_x"] + rec["acc_y"] + rec["acc_z"]
        return rec["acc_x"][lit] / s[lit], rec["acc_y"][lit] / s[lit]

    for c_smooth, c_streaky in zip(xy(smooth), xy(streaky)):
        assert np.quantile(np.abs(c_streaky - c_smooth), 0.95) < 0.005
    assert np.std(np.log(streaky["acc_y"][lit] / smooth["acc_y"][lit])) > 0.5


# The streak looks (streaks.STYLES)
def test_streak_styles_are_normalized_tables():
    """Every look is a zero-mean, unit-variance table of the kernel's shape (the lognormal flux factor keeps the
    mean flux only then); "fine" is the default pattern; "knots" has less small-scale power (thicker features)."""
    from bhray import streaks

    assert np.array_equal(streaks.style_table("fine"), streaks.pattern_table())     # the default look is unchanged
    for style in streaks.STYLES:
        tab = streaks.style_table(style)
        assert tab.shape == (streaks.NU, streaks.NPSI) and tab.dtype == np.float32
        assert abs(tab.mean()) < 1e-5 and tab.std() == pytest.approx(1.0, abs=1e-5)

    def fine_power(tab):      # fraction of the variance in the upper half of the azimuthal modes resolved by the table
        p = np.abs(np.fft.rfft(tab, axis=1)) ** 2
        return p[:, p.shape[1] // 8:].sum() / p[:, 1:].sum()

    assert fine_power(streaks.style_table("knots")) < 0.1 * fine_power(streaks.style_table("fine"))
    with pytest.raises(ValueError):
        streaks.style_table("nope")
