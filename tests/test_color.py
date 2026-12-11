"""Tests of color.py (blackbody -> XYZ -> sRGB) and shade.physical_image.

Reference values: the CIE 1931 colour-matching functions at 450, 555 and 600 nm
and the chromaticity (x, y) of the Planckian locus (Wyszecki & Stiles, Color
Science), as tabulated in standard references. The matching functions are an
analytic fit (see color.py), so the tolerances say how good it is.
"""

import numpy as np
import pytest

from bhray import color, cpu, shade

CIE_1931 = {450: (0.3362, 0.0380, 1.7721), 555: (0.5121, 1.0000, 0.0057), 600: (1.0622, 0.6310, 0.0008)}
PLANCKIAN_XY = {3000: (0.4369, 0.4041), 4000: (0.3805, 0.3768), 5000: (0.3451, 0.3516),
                6500: (0.3135, 0.3237), 10000: (0.2807, 0.2884)}


@pytest.mark.parametrize("lam", CIE_1931)
def test_color_matching_functions_close_to_cie(lam):
    assert np.allclose(color.cmf(lam), CIE_1931[lam], atol=0.01)


@pytest.mark.parametrize("T", PLANCKIAN_XY)
def test_blackbody_chromaticity_on_the_planckian_locus(T):
    X, Y, Z = color.blackbody_xyz(T)
    x, y = X / (X + Y + Z), Y / (X + Y + Z)
    assert (x, y) == pytest.approx(PLANCKIAN_XY[T], abs=1.5e-3)


def test_blackbody_gets_bluer_with_temperature():
    """x (the red-ness) falls as T rises: 3000 K is orange, 10000 K bluish white."""
    xs = []
    for T in (2000, 3000, 5000, 10000, 100000):
        X, Y, Z = color.blackbody_xyz(T)
        xs.append(X / (X + Y + Z))
    assert np.all(np.diff(xs) < 0)


def test_table_matches_direct_integration():
    table = color.blackbody_table()
    T = np.array([300.0, 1234.5, 3000.0, 6500.0, 5.0e4, 3.3e6, 2.0e8])
    direct = color.blackbody_xyz(T)
    assert np.allclose(table.xyz(T), direct, rtol=2e-4, atol=0)
    assert np.all(table.xyz(np.array([0.0, 50.0, 150.0])) == 0)  # below T_MIN: black


def test_luminance_increases_with_temperature():
    T = np.geomspace(300, 1e8, 200)
    Y = color.blackbody_table().xyz(T)[:, 1]
    assert np.all(np.diff(Y) > 0)


def test_hot_blackbody_visible_brightness_scales_like_T_not_T4():
    """Rayleigh-Jeans: far on the Wien side of the visible band's peak, the visible
    radiance grows only like T, not like the bolometric T^4. (This is why the
    Doppler beaming of a hot disk in visible light is much weaker than g^4.)"""
    Y1, Y2 = color.blackbody_xyz(np.array([1e6, 2e6]))[:, 1]
    assert Y2 / Y1 == pytest.approx(2.0, rel=0.01)


def test_srgb_encode_and_white():
    assert color.srgb_encode(np.array([0.0, 1.0])) == pytest.approx([0.0, 1.0])
    assert color.srgb_encode(0.2140) == pytest.approx(0.5, abs=1e-3)  # 0.214 linear ~ mid grey
    # D65 white (x, y) = (0.3127, 0.3290), Y = 1 -> linear sRGB (1, 1, 1)
    xyz = np.array([0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290])
    assert xyz @ color.XYZ_TO_SRGB.T == pytest.approx([1, 1, 1], abs=2e-3)


def test_tone_map_is_monotonic_and_bounded():
    T = np.geomspace(1e3, 1e7, 300)
    xyz = color.blackbody_table().xyz(T)
    out = color.tone_map(xyz, y_ref=xyz[150, 1])
    assert np.all((out >= 0) & (out <= 1))
    assert np.all(np.diff(out.sum(axis=1)) >= -1e-12)  # brighter source never darker
    # exposure +1 stop makes it brighter
    assert color.tone_map(xyz[150], xyz[150, 1], exposure=1.0).sum() > color.tone_map(xyz[150], xyz[150, 1]).sum()


def disk_record(r, g, status=cpu.DISK):
    rec = np.zeros((1, np.size(r)), dtype=cpu.RAY_RESULT_DTYPE)
    rec["status"] = status
    rec["disk_r"], rec["disk_g"] = r, g
    return rec


def test_physical_image_uses_observed_temperature():
    """Same radius, larger g (blueshifted) -> hotter and brighter; the color depends on g T only."""
    unit = 1.0e4 / 0.3  # any scale
    rec = disk_record(np.array([8.0, 8.0]), np.array([0.7, 1.4]))  # r = 6 is the ISCO for a = 0: F = 0 there
    img = shade.physical_image(rec, 0.0, unit, y_ref=1.0).astype(int)
    assert img[0, 1].sum() > img[0, 0].sum()
    # two different radii with the same g T give the same color
    from bhray import disk_model
    r1, r2 = 8.0, 16.0
    t1, t2 = disk_model.temperature(r1, 0.0, unit), disk_model.temperature(r2, 0.0, unit)
    rec = disk_record(np.array([r1, r2]), np.array([1.0, t1 / t2]))
    img = shade.physical_image(rec, 0.0, unit, y_ref=1.0).astype(int)
    assert np.abs(img[0, 0] - img[0, 1]).max() <= 1


def test_physical_image_keeps_non_disk_pixels():
    rec = disk_record(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    rec["status"] = [cpu.HORIZON, cpu.ESCAPED, cpu.BAD]
    rec["sky_theta"], rec["sky_phi"] = 1.0, 0.5
    img = shade.physical_image(rec, 0.0, 1e4, sky_level=0.5)
    dbg = shade.debug_image(rec, 0.0)
    assert (img[0, 0] == 0).all()                                   # horizon black
    assert (img[0, 2] == [255, 0, 255]).all()                       # failure magenta
    assert np.abs(img[0, 1].astype(int) - dbg[0, 1] * 0.5).max() <= 1  # sky dimmed
