"""Tests of the GPU backend: every kernel, in both precisions, must reproduce the CPU image.

Skipped unless CuPy is installed and sees a CUDA device. Run on a GPU machine:

    uv run --extra gpu pytest -m gpu -v

GPU and CPU run the same per-ray code, but the compilers fuse multiply-adds
(FMA) differently (NVRTC fuses by default), so results differ in the last bits.
That is invisible except for rays that skim the photon orbit, where tiny
differences grow: a few pixels at the shadow edge may change outcome.

The FP32 kernels differ more from the FP64 CPU reference, by rounding errors of
1e-7 relative per operation. Measured on the scene below (161x91, a = 0.9,
camera at 40 M), over the pixels that agree in outcome:
    FP64: 100 % of pixels agree; differences of all fields 1e-12 or less
    FP32: 100 % of pixels agree; 99th percentile of the differences
          sky angles 3.5e-6 rad, disk radius 7e-5 M, disk g 4e-6
(a wider scan, 13 scenes with the camera at 3-90 M, fov up to 120 degrees, found at
most 1 outcome flip per 20000 pixels and no failed rays: see README). The limits
below are about ten times the FP32 measurements; the FP64 limits are the original
ones.
"""

import numpy as np
import pytest

from bhray import camera, color, cpu, disk_model, gpu, kerr
from bhray.structs import RAY_RESULT_DTYPE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu.available(), reason="needs CuPy and a CUDA GPU"),
]

PRECISIONS = ("fp64", "fp32")
# min_agree: fraction of pixels with the same outcome as the reference;
# the others: limits on the 99th percentile of |difference| over the pixels that agree.
TOL = {
    "fp64": dict(min_agree=0.995, kernels=0.999, angle=1e-8, disk_r=1e-8, disk_g=1e-8),
    "fp32": dict(min_agree=0.999, kernels=0.999, angle=1e-4, disk_r=1e-3, disk_g=1e-4),
}


@pytest.fixture(scope="module")
def scene():
    # Odd size on purpose: partial blocks and partial 8x4 tiles at the edges.
    a = 0.9
    cam = camera.static_camera(40.0, 85.0, a, 161, 91, 50.0)
    params = cpu.trace_params(a, r_out=15.0)
    return cam, params, cpu.trace_image(cam, params)


def angle_diff(x, y):
    return np.abs(np.angle(np.exp(1j * (x - y))))


def assert_close(rec, ref, min_agree, tol):
    assert np.all(rec["status"] != cpu.RUNNING), "some pixels were never traced"
    same = rec["status"] == ref["status"]
    assert same.mean() >= min_agree, f"outcome agrees on only {same.mean():.4%} of pixels"
    sky = same & (ref["status"] == cpu.ESCAPED)
    disk = same & (ref["status"] == cpu.DISK)
    diffs = {
        "sky_theta": (np.abs(rec["sky_theta"][sky] - ref["sky_theta"][sky]), tol["angle"]),
        "sky_phi": (angle_diff(rec["sky_phi"][sky], ref["sky_phi"][sky]), tol["angle"]),
        "disk_r": (np.abs(rec["disk_r"][disk] - ref["disk_r"][disk]), tol["disk_r"]),
        "disk_g": (np.abs(rec["disk_g"][disk] - ref["disk_g"][disk]), tol["disk_g"]),
    }
    for name, (d, limit) in diffs.items():
        assert np.quantile(d, 0.99) < limit, f"{name}: 99th percentile difference {np.quantile(d, 0.99)}"


@pytest.mark.parametrize("precision", PRECISIONS)
def test_compiles_and_struct_layout_matches(precision):
    tr = gpu.tracer(precision)  # raises if NVRTC fails or a struct size differs
    assert tr.n_sm > 0
    assert tr.precision.name == precision


def test_fp32_kernels_really_are_fp32():
    """The FP32 build uses fewer registers (no double-precision temporaries) and
    its struct is half the size; both are visible on the compiled kernels."""
    f32, f64 = gpu.tracer("fp32"), gpu.tracer("fp64")
    assert f32.precision.record.itemsize < f64.precision.record.itemsize
    for name in ("trace_naive", "trace_persistent", "wavefront_advance"):
        assert f32.fn[name].num_regs < 0.7 * f64.fn[name].num_regs


@pytest.mark.parametrize("precision", PRECISIONS)
def test_record_is_double_whatever_the_kernels_use(scene, precision):
    cam, params, _ = scene
    rec = gpu.trace_image(cam, params, "naive", precision=precision)
    assert rec.dtype == RAY_RESULT_DTYPE
    assert rec.shape == (cam.height, cam.width)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("kernel", gpu.KERNELS)
def test_kernel_matches_cpu(scene, kernel, precision):
    cam, params, ref = scene
    rec = gpu.trace_image(cam, params, kernel, precision=precision)
    assert_close(rec, ref, TOL[precision]["min_agree"], TOL[precision])


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("kernel", gpu.KERNELS[1:])
def test_kernels_match_naive(scene, kernel, precision):
    """Same per-ray code on the same GPU: only the scheduling differs."""
    cam, params, _ = scene
    ref = gpu.trace_image(cam, params, "naive", precision=precision)
    rec = gpu.trace_image(cam, params, kernel, precision=precision)
    assert_close(rec, ref, TOL[precision]["kernels"], TOL[precision])


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("options", [
    {"kernel": "persistent", "steps_per_round": 1, "blocks_per_sm": 1},
    {"kernel": "persistent", "steps_per_round": 1000, "block": 64},
    {"kernel": "wavefront", "wavefront_steps": 7},
])
def test_round_options(scene, options, precision):
    cam, params, ref = scene
    rec = gpu.trace_image(cam, params, precision=precision, **options)
    assert_close(rec, ref, TOL[precision]["min_agree"], TOL[precision])


@pytest.mark.parametrize("size", [(1, 1), (7, 5), (33, 1), (1, 65)])
def test_tiny_images_fp32(size):
    """Scheduling edge cases (fewer pixels than a warp, single rows and columns)."""
    cam = camera.static_camera(40.0, 85.0, 0.9, size[0], size[1], 50.0)
    params = cpu.trace_params(0.9, r_out=15.0)
    ref = cpu.trace_image(cam, params)
    for kernel in gpu.KERNELS:
        rec = gpu.trace_image(cam, params, kernel, precision="fp32")
        assert np.all(rec["status"] != cpu.RUNNING)
        assert (rec["status"] == ref["status"]).mean() >= 0.99


# ---------------------------------------------------------------- the semi-transparent disk (disk_mode 1)
SLAB_TOL = {  # (outcome agreement, |trans| difference at the 99th percentile, relative acc_y difference at the 99th)
    "fp64": (0.995, 1e-6, 1e-6),
    "fp32": (0.99, 3e-3, 1e-2),
}


@pytest.fixture(scope="module")
def slab_scene():
    a = 0.9
    unit = disk_model.temperature_unit_for_peak(4500.0, a)
    r_in, r_out = kerr.r_isco(a), 20.0
    table = disk_model.kernel_temperature_table(a, unit, r_in, r_out)
    cpu.set_slab_tables(table, color.kernel_xyz_table())
    cam = camera.static_camera(40.0, 82.0, a, 121, 69, 46.0)
    params = cpu.trace_params(a, r_out=r_out, disk_mode="slab")
    return cam, params, table, cpu.trace_image(cam, params)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("kernel", gpu.KERNELS)
def test_slab_kernels_match_the_cpu(slab_scene, kernel, precision):
    cam, params, table, ref = slab_scene
    tr = gpu.tracer(precision)
    tr.set_slab_tables(table)
    rec, _ = tr.trace_image(cam, params, kernel)
    agree, tol_trans, tol_acc = SLAB_TOL[precision]
    assert np.all(rec["status"] != cpu.RUNNING)
    same = rec["status"] == ref["status"]
    assert same.mean() >= agree, f"outcome agrees on only {same.mean():.4%} of pixels"
    assert np.quantile(np.abs(rec["trans"][same] - ref["trans"][same]), 0.99) < tol_trans
    lit = same & (ref["acc_y"] > 0)
    assert lit.sum() > 1000
    assert np.quantile(np.abs(rec["acc_y"][lit] / ref["acc_y"][lit] - 1), 0.99) < tol_acc
    assert (rec["trans"] <= 1.0 + 1e-6).all() and (rec["trans"] >= 0).all()


# The retrograde disk (disk_sense = -1) on the GPU against the CPU, both disk models.
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("mode", ["sheet", "slab"])
def test_retrograde_disk_matches_the_cpu(mode, precision):
    a = 0.9
    params = cpu.trace_params(a, r_out=20.0, disk_mode=mode, disk_rotation="retrograde")
    assert params.disk_sense == -1.0
    cam = camera.static_camera(40.0, 82.0, a, 121, 69, 46.0)
    tr = gpu.tracer(precision)
    if mode == "slab":
        unit = disk_model.temperature_unit_for_peak(4500.0, a)
        table = disk_model.kernel_temperature_table(-a, unit, params.disk_r_in, params.disk_r_out)
        cpu.set_slab_tables(table, color.kernel_xyz_table())
        tr.set_slab_tables(table)
    ref = cpu.trace_image(cam, params)
    rec, _ = tr.trace_image(cam, params, "tiled")
    if mode == "sheet":
        assert (ref["status"] == cpu.DISK).sum() > 1000
        assert_close(rec, ref, TOL[precision]["min_agree"], TOL[precision])
    else:
        agree, tol_trans, tol_acc = SLAB_TOL[precision]
        same = rec["status"] == ref["status"]
        assert same.mean() >= agree
        lit = same & (ref["acc_y"] > 0)
        assert lit.sum() > 1000
        assert np.quantile(np.abs(rec["acc_y"][lit] / ref["acc_y"][lit] - 1), 0.99) < tol_acc


# The mirror universe on the GPU, and its marker
@pytest.fixture(scope="module")
def mirror_scene():
    from bhray import trajectory
    a = 0.9
    wl = trajectory.Worldline(a, 8.0, 80.0, orientation="gyro", p_max=1e3)
    cr = wl.crossing_times()
    cam = wl.frame(cr["r_plus"] + 0.85 * (cr["r_minus"] - cr["r_plus"]), 96, 54, 110.0)
    params = cpu.trace_params(a, r_out=15.0, horizon_margin=-1.0, p_max=1e4, max_steps=30000,
                              r_fall=kerr.r_photon_prograde(a), launch_check=True, mirror=True)
    return cam, params, cpu.trace_image(cam, params)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("kernel", gpu.KERNELS)
def test_mirror_kernels_match_the_cpu(mirror_scene, kernel, precision):
    cam, params, ref = mirror_scene
    assert ref["mirrored"].mean() > 0.2
    rec, _ = gpu.tracer(precision).trace_image(cam, params, kernel=kernel)
    assert np.array_equal(rec["mirrored"], ref["mirrored"])
    same = rec["status"] == ref["status"]
    assert same.mean() > (0.999 if precision == "fp64" else 0.99)


def test_the_marker_lies_on_the_edge_of_the_mirrored_rays(mirror_scene):
    from bhray.film import Film
    cam, params, _ = mirror_scene
    film = Film(size=(48, 27), ssaa=2, star_width=1024)
    fields, _ = film.trace(cam, params, precision="fp64")
    m = film.cp.asnumpy(fields["mirrored"]).astype(bool)
    alpha = film.cp.asnumpy(film.mirror_seam(cam, 0.9, m.shape, width=40.0, glow=8.0))   # 4 samples wide here
    edge = np.zeros_like(m)
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    edge[:-1, :] |= m[:-1, :] != m[1:, :]
    assert edge.sum() > 20 and (alpha[edge] > 0.5).all()
    from scipy import ndimage
    far = ~ndimage.binary_dilation(m, iterations=6)          # the normal side, at least 6 samples from any mirrored ray
    assert far.any() and (alpha[far] == 0).all()
    assert alpha[m & ~ndimage.binary_dilation(~m, iterations=6)].mean() > 0.0   # the glow is on the mirror side
