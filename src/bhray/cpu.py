"""CPU backend: ctypes bindings to build/libbhray_cpu_fp64.so.

The struct mirrors live in structs.py (shared with the GPU backend) and are
re-exported here, so callers can write cpu.ESCAPED, cpu.trace_params, etc.
Only double precision is wired up so far.
"""

import ctypes as C
from functools import cache

import numpy as np

from . import build, streaks
from .structs import (  # noqa: F401  (re-exported)
    BAD,
    BEYOND,
    DISK,
    ESCAPED,
    HORIZON,
    MAXSTEPS,
    RAY_RESULT_DTYPE,
    RUNNING,
    STATUS_NAMES,
    CameraC,
    TraceParamsC,
    camera_struct,
    trace_params,
)

_dptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_fptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_rptr = np.ctypeslib.ndpointer(dtype=RAY_RESULT_DTYPE, flags="C_CONTIGUOUS")


@cache
def _lib():
    lib = C.CDLL(str(build.build_cpu("fp64")))
    cam_p, tp_p = C.POINTER(CameraC), C.POINTER(TraceParamsC)
    sig = {
        "bh_sizeof_real": ([], C.c_int),
        "bh_sizeof_camera": ([], C.c_int),
        "bh_sizeof_trace_params": ([], C.c_int),
        "bh_sizeof_ray_result": ([], C.c_int),
        "bh_num_threads": ([], C.c_int),
        "bh_slab_table_sizes": ([_iptr], None),
        "bh_set_slab_tables": ([_fptr, _fptr], None),
        "bh_blackbody_xyz": ([C.c_double, _dptr], None),
        "bh_streak_table_sizes": ([_iptr], None),
        "bh_set_streak_table": ([_fptr], None),
        "bh_plunge_table_size": ([], C.c_int),
        "bh_set_plunge_table": ([_fptr], None),
        "bh_slab_gas_g": ([_dptr, tp_p, C.c_double], C.c_double),
        "bh_streak_log_flux": ([tp_p] + [C.c_double] * 4, C.c_double),
        "bh_slab_temperature": ([tp_p, C.c_double], C.c_double),
        "bh_slab_alpha": ([tp_p, C.c_double, C.c_double], C.c_double),
        "bh_slab_tau": ([tp_p, C.c_double], C.c_double),
        "bh_gas_g": ([_dptr, C.c_double, C.c_double, C.c_double], C.c_double),
        "bh_radius": ([C.c_double] * 4, C.c_double),
        "bh_hamiltonian": ([_dptr, C.c_double, C.c_double], C.c_double),
        "bh_rhs": ([_dptr, C.c_double, C.c_double, _dptr], None),
        "bh_mirror_ray": ([_dptr, _dptr, C.c_double], C.c_int),
        "bh_camera_rays": ([cam_p, _dptr, _dptr], None),
        "bh_trace_image": ([cam_p, tp_p, _rptr], None),
        "bh_trace_image_rounds": ([cam_p, tp_p, _rptr, C.c_int], None),
        "bh_trace_directions": ([cam_p, C.c_int, _dptr, tp_p, _rptr], None),
        "bh_trace_states": ([C.c_int, _dptr, _dptr, tp_p, _rptr, _dptr], None),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res

    # The struct mirrors must have exactly the C layout.
    assert lib.bh_sizeof_real() == 8
    assert lib.bh_sizeof_camera() == C.sizeof(CameraC)
    assert lib.bh_sizeof_trace_params() == C.sizeof(TraceParamsC)
    assert lib.bh_sizeof_ray_result() == RAY_RESULT_DTYPE.itemsize
    sizes = np.zeros(2, dtype=np.int32)
    lib.bh_streak_table_sizes(sizes)
    assert tuple(sizes) == (streaks.NU, streaks.NPSI), sizes
    lib.bh_set_streak_table(np.ascontiguousarray(streaks.pattern_table().ravel(), dtype=np.float32))  # default pattern
    return lib


def set_streak_table(table):
    """Give the library a streak pattern (streaks.pattern_table; the default one is set when it loads)."""
    tab = np.ascontiguousarray(table, dtype=np.float32)
    assert tab.shape == (streaks.NU, streaks.NPSI), tab.shape
    _lib().bh_set_streak_table(tab.ravel())


def streak_log_flux(params, t, x, y, r):
    """The kernels' log flux factor of the streaks (csrc/slab.cpp) at one point."""
    return _lib().bh_streak_log_flux(C.byref(params), t, x, y, r)


def set_slab_tables(temperature_table, xyz_table):
    """Give the library the slab's tables: the gas temperature (disk_model.kernel_temperature_table)
    and the blackbody colors (color.kernel_xyz_table). Call before tracing with disk_mode "slab"."""
    sizes = np.zeros(2, dtype=np.int32)
    _lib().bh_slab_table_sizes(sizes)
    t = np.ascontiguousarray(temperature_table, dtype=np.float32)
    x = np.ascontiguousarray(xyz_table, dtype=np.float32)
    assert t.size == sizes[0] and x.size == 3 * sizes[1], (t.size, x.size, sizes)
    _lib().bh_set_slab_tables(t, x)


def set_plunge_table(table):
    """Give the library the plunging region's table (disk_model.plunge_table)."""
    t = np.ascontiguousarray(table, dtype=np.float32)
    assert t.shape == (_lib().bh_plunge_table_size(), 4), t.shape
    _lib().bh_set_plunge_table(t)


def set_tables_for(params, unit):
    """Set the slab's tables for params (disk_model.slab_tables) and the blackbody colours."""
    from . import color, disk_model

    temp, plunge = disk_model.slab_tables(params, unit)
    set_slab_tables(temp, color.kernel_xyz_table())
    if plunge is not None:
        set_plunge_table(plunge)


def slab_gas_g(state, params, pt):
    """g of the slab's gas at the state (plunging inside the ISCO with the plunging region, else rotating)."""
    return _lib().bh_slab_gas_g(np.ascontiguousarray(state, dtype=np.float64), C.byref(params), pt)


def blackbody_xyz(T):
    """The kernels' CIE XYZ of a blackbody at T kelvin (from the table)."""
    out = np.empty(3)
    _lib().bh_blackbody_xyz(float(T), out)
    return out


def slab_temperature(params, r):
    return _lib().bh_slab_temperature(C.byref(params), r)


def slab_alpha(params, r, z):
    return _lib().bh_slab_alpha(C.byref(params), r, z)


def slab_tau(params, r):
    return _lib().bh_slab_tau(C.byref(params), r)


def gas_g(state, pt, a, sense=1.0):
    """g = nu_camera / nu_emitted of the rotating gas at the state (t, x, y, z, p_x, p_y, p_z)."""
    return _lib().bh_gas_g(np.ascontiguousarray(state, dtype=np.float64), pt, a, sense)


def num_threads():
    return _lib().bh_num_threads()


def radius(x, y, z, a):
    return _lib().bh_radius(x, y, z, a)


def hamiltonian(state, pt, a):
    return _lib().bh_hamiltonian(np.ascontiguousarray(state, dtype=np.float64), pt, a)


def rhs(state, pt, a):
    out = np.empty(7)
    _lib().bh_rhs(np.ascontiguousarray(state, dtype=np.float64), pt, a, out)
    return out


def mirror_ray(state, pt, a):
    """The image of a ray under the mirror map (csrc/geodesic.cpp: mirror_ray; camera between the horizons):
    (state, p_t, mapped). The position and time are unchanged."""
    s = np.array(state, dtype=np.float64)
    p = np.array([pt], dtype=np.float64)
    ok = _lib().bh_mirror_ray(s, p, a)
    return s, float(p[0]), bool(ok)


def camera_rays(cam):
    """Initial state (H, W, 7) and p_t (H, W) of every pixel's ray."""
    states = np.empty((cam.height, cam.width, 7))
    pts = np.empty((cam.height, cam.width))
    _lib().bh_camera_rays(C.byref(camera_struct(cam)), states, pts)
    return states, pts


def trace_image(cam, params):
    """One ray per pixel; returns the per-pixel record, shape (H, W)."""
    out = np.zeros((cam.height, cam.width), dtype=RAY_RESULT_DTYPE)
    _lib().bh_trace_image(C.byref(camera_struct(cam)), C.byref(params), out)
    return out


def trace_image_rounds(cam, params, n_steps):
    """Same image, each ray advanced n_steps at a time (the per-ray path of the
    persistent and wavefront GPU kernels). Must equal trace_image."""
    out = np.zeros((cam.height, cam.width), dtype=RAY_RESULT_DTYPE)
    _lib().bh_trace_image_rounds(C.byref(camera_struct(cam)), C.byref(params), out, n_steps)
    return out


def trace_directions(cam, dirs, params):
    """Rays along camera-frame directions dirs (n, 3) = (forward, right, up)."""
    dirs = np.ascontiguousarray(dirs, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(dirs), dtype=RAY_RESULT_DTYPE)
    _lib().bh_trace_directions(C.byref(camera_struct(cam)), len(dirs), dirs, C.byref(params), out)
    return out


def trace_states(states, pts, params):
    """Rays from initial states (n, 7) with constants p_t (n,).
    Returns (records, final states)."""
    states = np.ascontiguousarray(states, dtype=np.float64).reshape(-1, 7)
    pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1)
    out = np.zeros(len(states), dtype=RAY_RESULT_DTYPE)
    end = np.empty_like(states)
    _lib().bh_trace_states(len(states), states, pts, C.byref(params), out, end)
    return out, end
