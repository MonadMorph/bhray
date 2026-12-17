"""Tests of the FP32/FP64 plumbing that do not need a GPU: the sizes of the
mirrored structs (computed by hand from csrc/camera.h and csrc/geodesic.h) and
how the precision is chosen."""

import ctypes as C

import numpy as np
import pytest

from bhray import camera, cpu, gpu, structs


def test_struct_sizes_by_hand():
    """Camera: 16 reals e_low + t + 3 pos + tan_half_fov = 21 reals, plus 2 ints.
    TraceParams: 30 reals (a, r_stop, r_escape, eps, disk_r_in, disk_r_out, p_max, 6 for the slab, disk_sense, r_fall,
    5 for the streaks, slab_sample, streak_grow, 8 for the plunging region and the ISCO torque) + 7 ints (max_steps,
    disk_on, disk_mode, fall_status, launch_check, mirror, slab_exact).
    RayResult: 3 ints + 11 reals (7 of the ray's end + XYZ accumulators + transmittance)."""
    assert C.sizeof(structs.CameraC) == 21 * 8 + 2 * 4 == 176  # exactly: the 8 bytes of ints end on an 8-byte boundary
    assert C.sizeof(structs.CameraF) == 21 * 4 + 2 * 4 == 92
    assert C.sizeof(structs.TraceParamsC) == 30 * 8 + 7 * 4 + 4 == 272   # padded to a multiple of 8
    assert C.sizeof(structs.TraceParamsF) == 30 * 4 + 7 * 4 == 148
    assert structs.RAY_RESULT_DTYPE.itemsize == 3 * 4 + 4 + 11 * 8 == 104   # 4 bytes of padding before the reals
    assert structs.RAY_RESULT_DTYPE_F32.itemsize == 3 * 4 + 11 * 4 == 56


def test_fp64_layout_is_what_the_cpu_library_uses():
    """The FP64 mirrors are the ones cpu.py checks against the compiled library (unchanged)."""
    assert cpu.num_threads() >= 1  # loads the library: its own asserts compare the struct sizes


def test_registry_is_consistent():
    assert set(structs.PRECISIONS) == {"fp32", "fp64"}
    for name, prec in structs.PRECISIONS.items():
        assert prec.name == name
        assert prec.record.names == structs.RAY_RESULT_DTYPE.names  # same fields, same order
        assert np.dtype(prec.real).itemsize == (4 if name == "fp32" else 8)
    assert "-DBH_FP32" in structs.PRECISIONS["fp32"].nvrtc_options
    assert "-DBH_FP32" not in structs.PRECISIONS["fp64"].nvrtc_options


def test_params_conversion():
    p64 = cpu.trace_params(0.9, r_out=15.0, eps=0.0125)
    p32 = structs.params_struct(p64, "fp32")
    assert isinstance(p32, structs.TraceParamsF)
    assert structs.params_struct(p64, "fp64") is p64
    for name, _ in structs.TraceParamsC._fields_:
        v64, v32 = getattr(p64, name), getattr(p32, name)
        assert v32 == pytest.approx(v64, rel=1e-7)  # rounded to float32, nothing else changed
    assert p32.max_steps == p64.max_steps and p32.disk_on == p64.disk_on


def test_camera_conversion():
    cam = camera.static_camera(40.0, 85.0, 0.9, 161, 91, 50.0)
    c64, c32 = structs.camera_struct(cam), structs.camera_struct(cam, "fp32")
    assert isinstance(c64, structs.CameraC) and isinstance(c32, structs.CameraF)
    for i in range(4):
        for j in range(4):
            assert c32.e_low[i][j] == pytest.approx(c64.e_low[i][j], rel=1e-6, abs=1e-12)
    assert (c32.width, c32.height) == (161, 91)
    assert c32.tan_half_fov == pytest.approx(c64.tan_half_fov, rel=1e-7)
    assert c32.pos.x == pytest.approx(c64.pos.x, rel=1e-7)


def test_resolve_precision(monkeypatch):
    monkeypatch.delenv("BHRAY_PRECISION", raising=False)
    assert gpu.resolve_precision() == gpu.DEFAULT_PRECISION == "fp32"
    assert gpu.resolve_precision("fp64") == "fp64"
    assert gpu.resolve_precision("FP32") == "fp32"
    monkeypatch.setenv("BHRAY_PRECISION", "fp64")
    assert gpu.resolve_precision() == "fp64"
    assert gpu.resolve_precision("fp32") == "fp32"  # an explicit argument beats the environment
    with pytest.raises(ValueError):
        gpu.resolve_precision("fp16")
    monkeypatch.setenv("BHRAY_PRECISION", "half")
    with pytest.raises(ValueError):
        gpu.resolve_precision()
