"""Tests of film.py: the shading agrees with the host pipeline (shade.physical_image),
supersampling and dither are unbiased, special pixels are handled, and the device-resident
ray record equals the host record."""

import numpy as np
import pytest

from bhray import camera, color, cpu, disk_model, gpu, shade, stars
from bhray.structs import BAD, DISK, ESCAPED, HORIZON, MAXSTEPS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu.available(), reason="needs CuPy and a CUDA GPU"),
]


@pytest.fixture(scope="module")
def film():
    import cupy as cp

    from bhray.film import Film

    tex = cp.asarray(stars.make_star_texture(512, n_stars=1500, seed=5))
    return Film(size=(64, 36), ssaa=2, star_texture=tex)


@pytest.fixture(scope="module")
def traced(film):
    scene = dict(a=0.9, r=40.0, incl=80.0, fov=50.0, phi=0.5, r_out=15.0)
    fields, _ = film.trace(scene)
    return scene, fields


def host(fields):
    return {k: v.get() for k, v in fields.items()}


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_fields_equal_the_host_record(precision):
    cam = camera.static_camera(40.0, 85.0, 0.9, 61, 37, 50.0)
    params = cpu.trace_params(0.9, r_out=15.0)
    tr = gpu.tracer(precision)
    rec, _ = tr.trace_image(cam, params, "tiled")
    fields, _ = tr.trace_fields(cam, params, "tiled")
    for name in rec.dtype.names:
        assert fields[name].shape == (37, 61)
        assert np.array_equal(fields[name].get(), rec[name].astype(fields[name].dtype)), name


def test_trace_shape_and_all_traced(film, traced):
    scene, fields = traced
    assert fields["status"].shape == (36 * 2, 64 * 2)
    assert not (fields["status"] == cpu.RUNNING).any()


def test_disk_shading_matches_the_host_pipeline(film, traced):
    """Same physics as shade.physical_image: for disk pixels the finished sRGB values agree
    to one 8-bit level (the host path rounds, the GPU path is float until the end)."""
    import cupy as cp

    scene, fields = traced
    a = scene["a"]
    unit = disk_model.temperature_unit_for_peak(4500.0, a)
    y_ref = 7.0e4
    lin = film.shade_linear(fields, a, unit, y_ref, exposure=0.5)
    gpu_srgb = color.srgb_encode(lin).get()
    rec = {k: v.get() for k, v in fields.items()}
    rec = np.rec.fromarrays([rec[n].astype(cpu.RAY_RESULT_DTYPE[n]) for n in cpu.RAY_RESULT_DTYPE.names],
                            dtype=cpu.RAY_RESULT_DTYPE)
    ref = shade.physical_image(rec, a, unit, exposure=0.5, sky_level=0.0, y_ref=y_ref).astype(float) / 255
    disk = rec["status"] == DISK
    assert disk.sum() > 100
    assert np.abs(gpu_srgb[disk] - ref[disk]).max() < 1.0 / 255 + 1e-6


def test_special_pixels(film):
    import cupy as cp

    status = np.array([[DISK, ESCAPED, HORIZON, MAXSTEPS, BAD]], dtype=np.int32)
    n = status.shape[1]
    f = {"status": cp.asarray(status), "disk_r": cp.full((1, n), 6.0), "disk_g": cp.full((1, n), 1.0),
         "sky_theta": cp.full((1, n), 1.1), "sky_phi": cp.full((1, n), 0.3)}
    unit = disk_model.temperature_unit_for_peak(4500.0, 0.9)
    film.last_cam = None                                                 # no camera: the sky is shown unshifted (g = 1)
    lin = film.shade_linear(f, 0.9, unit, y_ref=1.0e3, sky_gain=2.0).get()[0]
    assert lin[0].max() > 0                                              # disk: lit
    expect = stars.sky_rgb(film.tex, cp.asarray([1.1]), cp.asarray([0.3])).get()[0] * 2.0
    assert np.allclose(lin[1], expect, atol=1e-6)                       # sky: star texture times gain (no camera: g = 1)
    assert (lin[2] == 0).all()                                           # horizon: black
    assert np.allclose(lin[3], [1, 0, 1]) and np.allclose(lin[4], [1, 0, 1])  # failed rays: magenta


def test_downsample_averages_blocks(film):
    import cupy as cp

    img = cp.arange(4 * 6 * 3, dtype=cp.float32).reshape(4, 6, 3)
    got = film.downsample(img).get()
    want = img.get().reshape(2, 2, 3, 2, 3).mean(axis=(1, 3))
    assert got.shape == (2, 3, 3) and np.allclose(got, want)
    assert np.allclose(film.downsample(cp.full((8, 8, 3), 0.37, dtype=cp.float32)).get(), 0.37)


def test_glare_adds_the_weights_of_the_blurred_copies(film):
    import cupy as cp

    img = cp.zeros((200, 200, 3), dtype=cp.float32)
    assert float(film.add_glare(img).max()) == 0.0
    img[100, 100] = 1.0
    out = film.add_glare(img)
    total_weight = sum(w for w, _ in film.glare)
    assert float(out.sum()) == pytest.approx(float(img.sum()) * (1 + total_weight), rel=1e-3)
    assert float(out[100, 100, 0]) >= 1.0 and float(out[100, 101, 0]) > 0   # peak kept, a halo added


def test_to_uint8_is_dithered_and_unbiased(film):
    import cupy as cp

    lin = 0.2
    img = cp.full((36, 64, 3), lin, dtype=cp.float32)
    out = film.to_uint8(img)
    assert out.dtype == np.uint8 and out.shape == (36, 64, 3)
    assert np.unique(out).size >= 2                                      # dither: not one flat value
    assert out.mean() == pytest.approx(float(color.srgb_encode(np.float64(lin))) * 255, abs=0.15)
    assert film.to_uint8(cp.zeros((36, 64, 3), dtype=cp.float32)).max() <= 1  # black stays (almost) black


def test_frame_is_a_finished_image(film, traced):
    scene, fields = traced
    unit = disk_model.temperature_unit_for_peak(4500.0, scene["a"])
    y_ref = float(color.blackbody_table().xyz(np.array([4500.0]))[0, 1])
    fr = film.frame(fields, scene["a"], unit, y_ref)
    assert fr.shape == (36, 64, 3) and fr.dtype == np.uint8
    assert fr.max() > 100 and fr.mean() > 3                              # something bright and not all black
    brighter = film.frame(fields, scene["a"], unit, y_ref, exposure=1.0)
    assert brighter.astype(float).mean() > fr.astype(float).mean()


# ---------------------------------------------------------------- the smooth auto-exposure
def test_exposure_filter_follows_smoothly():
    from bhray.film import ExposureFilter

    flt = ExposureFilter(fps=30, tau_s=0.8)
    assert flt.update(100.0) == pytest.approx(100.0)                 # the first frame sets the exposure
    assert flt.sky_gain() == pytest.approx(1.0)
    ys = [flt.update(1000.0) for _ in range(30 * 4)]                 # the scene becomes 10x brighter
    assert np.all(np.diff(ys) > 0)                                   # monotone approach, no jumps
    assert ys[0] < 130.0                                             # one frame moves it by only ~4 %
    step = 1 - np.exp(-1 / (30 * 0.8))
    assert ys[0] == pytest.approx(100.0 * 10.0**step, rel=1e-9)      # exactly alpha of the way, in log
    assert ys[-1] == pytest.approx(1000.0 * 10.0 ** (-np.exp(-5.0)), rel=2e-3)   # after 5 time constants a fraction exp(-5) of the
    #                                                                         # gap in log y is left (1.5 % in y)
    assert flt.sky_gain() == pytest.approx(100.0 / ys[-1], rel=1e-9) # the stars scale with the exposure
    assert flt.update(None) == pytest.approx(ys[-1])                 # nothing lit: keep the last exposure
    with pytest.raises(ValueError):
        ExposureFilter(30).update(None)


def test_streak_style_reaches_the_tracer_of_each_frame():
    """Film(streak_style=...) sends its look to the tracer of a frame with streaks (only when it changes), and the
    knots give another image than the fine pattern."""
    from bhray import kerr, streaks
    from bhray.film import Film

    import cupy as cp

    cp_tex = cp.asarray(stars.make_star_texture(512, n_stars=1500, seed=5))
    a = 0.9
    unit = disk_model.temperature_unit_for_peak(4500.0, a)
    params = cpu.trace_params(a, disk_mode="slab", r_out=25.0, slab_h=0.02, streaks=1.2, r_fall=kerr.r_photon_prograde(a))
    cam = camera.static_camera(40.0, 75.0, a, 128, 72, 40.0)
    images = {}
    for style in ("knots", "fine"):
        f = Film(size=(64, 36), ssaa=2, star_texture=cp_tex, streak_style=style)
        fields, _ = f.trace(cam, params, unit=unit)
        assert f.tracer.streak_style == style
        images[style] = f.shade_linear(fields, a, unit, 1.0, cam=cam, slab=True).get()
    assert np.abs(images["knots"] - images["fine"]).max() > 0.05
    tr = gpu.tracer()
    tr.set_streak_table(streaks.style_table("knots"))     # a custom table: no named style until one is set again
    assert tr.streak_style is None
    tr.set_streak_style("fine")
    assert tr.streak_style == "fine"


def test_white_balance_filter_follows_smoothly():
    from bhray.film import WhiteBalanceFilter

    flt = WhiteBalanceFilter(fps=30, tau_s=0.8)
    assert flt.update(None) is None                                   # nothing yet: no factor
    assert flt.update(2.0) == pytest.approx(2.0)
    step = 1 - np.exp(-1 / (30 * 0.8))
    assert flt.update(1.0) == pytest.approx(2.0 ** (1 - step))        # alpha of the way, in log
    assert flt.update(None) == pytest.approx(2.0 ** (1 - step))       # keep the last one
    assert isinstance(flt.update(None), float)


def test_vivid_look_reaches_the_frame():
    """Film(look="vivid") measures the white balance of a slab frame and its frames differ from the physical look's;
    the physical look has no white balance."""
    from bhray import kerr
    from bhray.film import Film

    import cupy as cp

    cp_tex = cp.asarray(stars.make_star_texture(512, n_stars=1500, seed=5))
    a = 0.9
    unit = disk_model.temperature_unit_for_peak(3500.0, a)
    params = cpu.trace_params(a, disk_mode="slab", r_out=25.0, slab_h=0.02, streaks=1.2, r_fall=kerr.r_photon_prograde(a))
    cam = camera.static_camera(40.0, 75.0, a, 128, 72, 40.0)
    out = {}
    for look in ("physical", "vivid"):
        f = Film(size=(64, 36), ssaa=2, star_texture=cp_tex, look=look)
        fields, _ = f.trace(cam, params, unit=unit)
        k = f.white_balance(fields)
        if look == "physical":
            assert k is None
        else:
            assert 1 / 8 <= k <= 8
        out[look] = f.shade_linear(fields, a, unit, f.auto_exposure_slab(fields), cam=cam, slab=True, balance=k).get()
    assert np.abs(out["vivid"] - out["physical"]).max() > 0.05


@pytest.mark.parametrize("look", ["vivid", "physical"])
def test_fused_look_kernel_matches_the_numpy_reference(look):
    """color.graded_tone_map_gpu (one CUDA kernel) gives the NumPy steps of graded_tone_map, to float32 rounding."""
    import cupy as cp

    rng = np.random.default_rng(4)
    xyz = color.blackbody_xyz(rng.uniform(1200.0, 30000.0, 5000)) * rng.lognormal(0.0, 2.0, 5000)[:, None]
    k = 1.3
    ref = color.graded_tone_map(xyz.astype(np.float32), 2.0, 0.5, color.LOOKS[look], k, encode=False)
    gpu_xyz = cp.asarray(xyz)
    got = color.graded_tone_map_gpu(gpu_xyz[:, 0], gpu_xyz[:, 1], gpu_xyz[:, 2], 2.0, 0.5, color.LOOKS[look], k).get()
    assert np.abs(got - ref).max() < 2e-5
