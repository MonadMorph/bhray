"""Tests of stars.py: determinism, the Milky-Way-like band, the bilinear lookup
(exact at texel centers, exact midpoints, wrap-around at phi = +-pi, poles) and the Doppler-shifted
colors (sky_rgb)."""

import numpy as np
import pytest

from bhray import color, stars

W = 512  # a small texture for the tests (a texel is 0.7 degrees)


@pytest.fixture(scope="module")
def tex():
    return stars.make_star_texture(W, n_stars=4000, seed=3)


def texel_center(v, u, shape):
    H, Wd = shape[:2]
    return (v + 0.5) * np.pi / H, (u + 0.5) * 2 * np.pi / Wd - np.pi


def test_shape_dtype_and_finite(tex):
    assert tex.shape == (W // 2, W, 2) and tex.dtype == np.float16
    t = tex.astype(np.float32)
    assert np.isfinite(t).all() and (t >= 0).all()


def test_deterministic_and_seeded(tex):
    assert np.array_equal(tex, stars.make_star_texture(W, n_stars=4000, seed=3))
    assert not np.array_equal(tex, stars.make_star_texture(W, n_stars=4000, seed=4))


def test_stars_are_there_and_colored(tex):
    t = tex.astype(np.float32)
    lum = t[..., 0]
    # the brightest of 4000 stars has magnitude ~2 (flux ~0.17, peak luminance ~0.3 before the texel
    # sampling); the diffuse glow is 0.02, so a clear gap shows the stars are there
    assert lum.max() > 0.15
    assert (lum > 0.05).mean() < 0.05            # but most of the sky is dark
    # temperatures differ from star to star (log-normal around 6000 K): channel 1 / channel 0 = log10 T
    bright = t[lum > 0.1]
    logT = bright[:, 1] / bright[:, 0]
    assert logT.min() < np.log10(4500) and logT.max() > np.log10(8000)
    assert logT.min() > np.log10(2500) and logT.max() < np.log10(25000)


def test_band_is_denser_than_the_rest(tex):
    """Brightness (stars + diffuse glow) near the galactic plane is well above the rest."""
    H, Wd = tex.shape[:2]
    theta, phi = np.meshgrid((np.arange(H) + 0.5) * np.pi / H, (np.arange(Wd) + 0.5) * 2 * np.pi / Wd - np.pi, indexing="ij")
    direction = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    b = np.degrees(np.arcsin(np.clip(direction @ stars._GAL_NORMAL, -1, 1)))
    lum = tex.astype(np.float32)[..., 0]
    in_band = lum[np.abs(b) < 6].mean()
    out_band = lum[np.abs(b) > 40].mean()
    assert in_band > 2.5 * out_band


def test_lookup_exact_at_texel_centers(tex):
    rng = np.random.default_rng(0)
    v, u = rng.integers(1, tex.shape[0] - 1, 50), rng.integers(0, W, 50)
    theta, phi = texel_center(v, u, tex.shape)
    got = stars.lookup(tex, theta, phi)
    assert got.shape == (50, 2) and np.allclose(got, tex[v, u].astype(np.float32), atol=1e-6)


def test_lookup_midpoint_is_the_average(tex):
    v, u = np.array([100, 60]), np.array([200, 300])
    theta, phi = texel_center(v, u, tex.shape)
    dphi = 2 * np.pi / W
    half = stars.lookup(tex, theta, phi + dphi / 2)
    avg = 0.5 * (tex[v, u].astype(np.float32) + tex[v, u + 1].astype(np.float32))
    assert np.allclose(half, avg, atol=1e-5)


def test_lookup_wraps_around_in_azimuth(tex):
    theta = np.array([0.4, 1.3, 2.2])
    a = stars.lookup(tex, theta, np.full(3, np.pi - 1e-7))
    b = stars.lookup(tex, theta, np.full(3, -np.pi + 1e-7))
    assert np.allclose(a, b, atol=1e-4)
    # and the texture itself is seamless there: the last and first columns are neighbors
    c = stars.lookup(tex, theta, np.full(3, np.pi + 0.3 * 2 * np.pi / W))  # beyond +pi = just past the seam
    d = stars.lookup(tex, theta, np.full(3, -np.pi + 0.3 * 2 * np.pi / W))
    assert np.allclose(c, d, atol=1e-4)


def test_lookup_at_the_poles(tex):
    out = stars.lookup(tex, np.array([0.0, np.pi, 1e-9]), np.array([0.0, 1.0, -3.0]))
    assert np.isfinite(out).all() and out.shape == (3, 2)


def test_sky_rgb_doppler(tex):
    """g = 1: Y0 times the color of the star's temperature; g > 1: the same star is bluer and
    brighter (a blackbody at g T); g < 1: redder and dimmer. XYZ(gT) / Y(T) keeps the radiance."""
    from bhray import color

    H = tex.shape[0]
    t = tex.astype(np.float32)
    v, u = np.unravel_index(np.argmax(t[..., 0]), t.shape[:2])        # the brightest star
    theta, phi = texel_center(np.array([v]), np.array([u]), tex.shape)
    y0, y0logT = stars.lookup(tex, theta, phi)[0]
    T = 10 ** (y0logT / y0)
    rgb1 = stars.sky_rgb(tex, theta, phi, g=np.array([1.0]))[0]
    # luminance of the linear rgb = Y0
    assert 0.2126 * rgb1[0] + 0.7152 * rgb1[1] + 0.0722 * rgb1[2] == pytest.approx(y0, rel=2e-2)
    assert np.allclose(stars.sky_rgb(tex, theta, phi)[0], rgb1)       # g = None is g = 1
    blue, red = stars.sky_rgb(tex, theta, phi, g=np.array([2.0]))[0], stars.sky_rgb(tex, theta, phi, g=np.array([0.5]))[0]
    assert blue[2] / blue[0] > rgb1[2] / rgb1[0] > red[2] / red[0]    # bluer with g
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    assert lum(blue) > lum(rgb1) > lum(red)
    # the luminance follows the blackbody table: Y(gT) / Y(T)
    table = color.blackbody_table()
    want = float(table.xyz(np.array([2.0 * T]))[0, 1] / table.xyz(np.array([T]))[0, 1]) * lum(rgb1)
    assert lum(blue) == pytest.approx(want, rel=1e-2)


def test_sky_rgb_is_finite_on_noisy_tails():
    """Texels whose luminance is rounding noise (float16 subnormals) with a nonsense temperature must
    not give infinities (this once produced green squares through the glare filter)."""
    tiny = np.zeros((8, 16, 2), dtype=np.float16)
    tiny[..., 0] = 5.2e-8
    tiny[..., 1] = 1.19e-7              # -> log10 T = 2.3, i.e. 200 K: just below the color table
    theta, phi = np.full(40, 0.7), np.linspace(-3, 3, 40)
    for g in (None, np.linspace(0.3, 5.0, 40), np.full(40, 1.02), np.full(40, 300.0)):
        rgb = stars.sky_rgb(tiny, theta, phi, g)
        assert np.isfinite(rgb).all() and rgb.max() < 1e-3
