"""The retrograde disk, checked against a symmetry instead of formulas.

Kerr-Schild Cartesian coordinates: x + i y = (r + i a) sin(theta) e^{i phi}, z = r cos(theta). The reflection
y -> -y (phi -> -phi) maps the metric of spin a onto the metric of spin -a, and it reverses the sense of every
orbit. So the scene "spin a, gas orbiting against the spin" is the mirror image of "spin -a, gas orbiting with
that spin".
A camera at phi = 0 (in the plane y = 0) is mapped to itself with its right axis reversed, so

    image(a, retrograde)  ==  image(-a, prograde)  flipped left to right,

pixel by pixel: the same ray outcome, the same disk radius and the same redshift. Nothing in this test uses the
retrograde formulas (Omega, u^t, ISCO), so it checks them independently. (The kernels allow a negative spin:
every formula holds for either sign.)
"""

import numpy as np
import pytest

from bhray import camera, color, cpu, disk_model, kerr

A = 0.9


def mirrored_pair(disk_mode, incl=80.0, r=25.0, size=(96, 54), fov=50.0, **kw):
    out = []
    for a, rotation in ((A, "retrograde"), (-A, "prograde")):
        cam = camera.static_camera(r, incl, a, size[0], size[1], fov)
        params = cpu.trace_params(a, r_out=20.0, disk_mode=disk_mode, disk_rotation=rotation, **kw)
        out.append((params, cpu.trace_image(cam, params)))
    return out


def test_the_retrograde_disk_is_the_mirror_image_of_the_prograde_disk_of_the_opposite_spin():
    (p_retro, retro), (p_pro, pro) = mirrored_pair("sheet")
    assert p_retro.disk_r_in == pytest.approx(kerr.r_isco(A, prograde=False))
    assert p_pro.disk_r_in == pytest.approx(p_retro.disk_r_in)         # r_isco(-a) is the retrograde ISCO of |a|
    flipped = pro[:, ::-1]
    same = retro["status"] == flipped["status"]
    assert same.mean() > 0.998                                            # a ray grazing an edge may change outcome
    disk = same & (retro["status"] == cpu.DISK)
    assert disk.sum() > 600
    np.testing.assert_allclose(retro["disk_r"][disk], flipped["disk_r"][disk], rtol=1e-7)
    np.testing.assert_allclose(retro["disk_g"][disk], flipped["disk_g"][disk], rtol=1e-7)
    # and it is not the prograde disk of the same spin: the Doppler-bright side changes
    pro_same_spin = cpu.trace_image(camera.static_camera(25.0, 80.0, A, 96, 54, 50.0), cpu.trace_params(A, r_out=20.0))
    left = slice(0, 48)
    g_retro = retro["disk_g"][:, left][retro["status"][:, left] == cpu.DISK].mean()
    g_pro = pro_same_spin["disk_g"][:, left][pro_same_spin["status"][:, left] == cpu.DISK].mean()
    assert (g_retro - 1) * (g_pro - 1) < 0                                  # one side approaches in one, recedes in the other


def test_the_retrograde_slab_is_the_mirror_image_too():
    unit = disk_model.temperature_unit_for_peak(4500.0, A)
    d_spin = disk_model.disk_spin(A, "retrograde")
    assert d_spin == -A                                                   # the same table serves both scenes
    r_in = kerr.r_isco(d_spin)
    cpu.set_slab_tables(disk_model.kernel_temperature_table(d_spin, unit, r_in, 20.0), color.kernel_xyz_table())
    (_, retro), (_, pro) = mirrored_pair("slab", size=(64, 36))
    flipped = pro[:, ::-1]
    assert (retro["status"] == flipped["status"]).mean() > 0.995
    lit = (retro["acc_y"] > 0) & (flipped["acc_y"] > 0)
    assert lit.sum() > 200
    np.testing.assert_allclose(retro["acc_y"][lit], flipped["acc_y"][lit], rtol=1e-6)
    np.testing.assert_allclose(retro["trans"][lit], flipped["trans"][lit], rtol=1e-6, atol=1e-9)


def test_a_retrograde_disk_is_cooler_for_the_same_accretion_rate():
    """Same mass and accretion rate (the same temperature unit): the retrograde disk of a = 0.9 starts at 8.72 M
    and its hottest gas is cooler than the prograde disk's."""
    unit = disk_model.temperature_unit(4.0e6, 0.1)
    t_pro = disk_model.peak_temperature(A, unit)
    t_retro = disk_model.peak_temperature(-A, unit)
    assert t_retro < 0.6 * t_pro
