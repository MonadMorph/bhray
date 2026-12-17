"""Python mirrors of the C structs in csrc/ (shared by cpu.py and gpu.py).

The ctypes structures mirror csrc/camera.h and csrc/geodesic.h field by field,
and the record dtypes mirror the per-pixel record. Each backend checks the
sizes against its compiler's (sizeof on the CPU, a small kernel on the GPU).

Precision. csrc/ is written against `real`, which is double unless the code is
compiled with -DBH_FP32. The layout of Camera, TraceParams and RayResult
therefore depends on the precision, so there is one set of mirrors per
precision, collected in PRECISIONS:

    "fp64"  Vec3C, CameraC, TraceParamsC, RAY_RESULT_DTYPE      (CPU and GPU)
    "fp32"  Vec3F, CameraF, TraceParamsF, RAY_RESULT_DTYPE_F32  (GPU only)

Everything on the host (cameras, trace parameters, shading, tests) works in
double precision. The GPU backend converts the camera and parameters down
when it sets the constant memory, and converts the records back up to
RAY_RESULT_DTYPE after the kernels have run, so nothing downstream depends on
which precision the kernels used.
"""

import ctypes as C
from typing import NamedTuple

import numpy as np

from . import disk_model, kerr

# Ray status codes (RayStatus in csrc/common.h).
RUNNING, ESCAPED, HORIZON, DISK, MAXSTEPS, BAD, BEYOND = 0, 1, 2, 3, 4, 5, 6
STATUS_NAMES = {ESCAPED: "escaped", HORIZON: "horizon", DISK: "disk", MAXSTEPS: "maxsteps", BAD: "bad",
                BEYOND: "beyond"}


def _record_dtype(real):
    """The per-pixel record (RayResult in csrc/geodesic.h) with floating type `real`."""
    return np.dtype(
        [
            ("status", np.int32),
            ("steps", np.int32),
            ("mirrored", np.int32),
            ("sky_theta", real),
            ("sky_phi", real),
            ("disk_r", real),
            ("disk_phi", real),
            ("disk_g", real),
            ("t_end", real),
            ("h_err", real),
            ("acc_x", real),
            ("acc_y", real),
            ("acc_z", real),
            ("trans", real),
        ],
        align=True,
    )


RAY_RESULT_DTYPE = _record_dtype(np.float64)
RAY_RESULT_DTYPE_F32 = _record_dtype(np.float32)


def _mirrors(c_real):
    """ctypes mirrors of vec3, Camera (csrc/camera.h) and TraceParams
    (csrc/geodesic.h) for the floating type c_real, field by field."""

    class Vec3(C.Structure):
        _fields_ = [("x", c_real), ("y", c_real), ("z", c_real)]

    class Camera(C.Structure):
        _fields_ = [
            ("e_low", (c_real * 4) * 4),
            ("t", c_real),
            ("pos", Vec3),
            ("tan_half_fov", c_real),
            ("width", C.c_int),
            ("height", C.c_int),
        ]

    class TraceParams(C.Structure):
        _fields_ = [
            ("a", c_real),
            ("r_stop", c_real),
            ("r_escape", c_real),
            ("eps", c_real),
            ("disk_r_in", c_real),
            ("disk_r_out", c_real),
            ("p_max", c_real),
            ("slab_h", c_real),
            ("slab_flare", c_real),
            ("slab_tau", c_real),
            ("slab_slope", c_real),
            ("slab_taper", c_real),
            ("slab_inner", c_real),
            ("disk_sense", c_real),
            ("r_fall", c_real),
            ("streak_amp", c_real),
            ("streak_density", c_real),
            ("streak_period", c_real),
            ("streak_lnr", c_real),
            ("streak_t0", c_real),
            ("slab_sample", c_real),
            ("streak_grow", c_real),
            ("plunge_r", c_real),
            ("plunge_e", c_real),
            ("plunge_l", c_real),
            ("plunge_streaks", c_real),
            ("isco_flux", c_real),
            ("plunge_u0", c_real),
            ("plunge_inflow", c_real),
            ("plunge_beta", c_real),
            ("max_steps", C.c_int),
            ("disk_on", C.c_int),
            ("disk_mode", C.c_int),
            ("fall_status", C.c_int),
            ("launch_check", C.c_int),
            ("mirror", C.c_int),
            ("slab_exact", C.c_int),
        ]

    return Vec3, Camera, TraceParams


Vec3C, CameraC, TraceParamsC = _mirrors(C.c_double)
Vec3F, CameraF, TraceParamsF = _mirrors(C.c_float)


class Precision(NamedTuple):
    """Everything that depends on the floating type of the kernels."""

    name: str
    real: type                # NumPy type of `real`
    vec3: type                # ctypes mirrors
    camera: type
    params: type
    record: np.dtype          # per-pixel record as the kernels write it
    nvrtc_options: tuple      # extra compiler options for the CUDA source


PRECISIONS = {
    # a register cap per precision, the best of the 2026-11-29 sweep (scripts/sweep_regs.sh)
    # (FP64 168 -> 1.10x, FP32 80 -> 1.07x; outcomes and H unchanged). BHRAY_NVRTC_OPTIONS with its own
    # --maxrregcount replaces it (gpu.py; 255 = no cap).
    "fp64": Precision("fp64", np.float64, Vec3C, CameraC, TraceParamsC, RAY_RESULT_DTYPE, ("--maxrregcount=168",)),
    "fp32": Precision("fp32", np.float32, Vec3F, CameraF, TraceParamsF, RAY_RESULT_DTYPE_F32,
                      ("-DBH_FP32", "--maxrregcount=80")),
}


def trace_params(a, disk=True, r_in=None, r_out=20.0, eps=0.01, r_escape=1000.0,
                 max_steps=100_000, horizon_margin=0.01, p_max=1e30, disk_mode="sheet",
                 slab_h=0.05, slab_flare=0.0, slab_tau=100.0, slab_slope=1.5, slab_taper=15.0,
                 slab_inner=0.2, slab_exact=True, disk_rotation="prograde", r_fall=0.0, launch_check=False, mirror=False,
                 streaks=0.0, streak_density=0.5, streak_period=100.0, streak_lnr=1.0, streak_t0=0.0,
                 slab_sample=0.005, streak_grow=0.0, isco_flux=0.0, plunge=0.0, plunge_beta=1.0, plunge_streaks=1.0,
                 plunge_inflow=None):
    """Settings for tracing, in double precision. disk_rotation: "prograde" (the gas orbits
    with the spin) or "retrograde" (against it). r_in defaults to the ISCO of that sense; rays stop at r < r_+ (1 + horizon_margin) (horizon_margin = -1: never, for a
    camera inside the horizon); p_max: rays whose momentum exceeds it end as BEYOND.

    disk_mode "sheet": the opaque disk of zero thickness (the first crossing of the plane
    z = 0 between r_in and r_out ends the ray). "slab": a semi-transparent layer (csrc/slab.h)
    of thickness H = slab_h r (r/r_in)^slab_flare, vertical optical depth
    slab_tau (r/r_in)^(-slab_slope) exp(-(r/slab_taper)^4) at radius r, gas only between r_in
    and r_out; it needs the tables set (cpu.set_slab_tables / the GPU tracer). slab_exact (default): each step adds the exact optical depth of the Gaussian layer along its chord (an erf), so the step
    size does not depend on the thickness. slab_exact=False: the old midpoint rule, which limits the step to a
    quarter of the thickness: eps <= slab_h / 4 (for comparisons).

    Exact early stops (off by default): r_fall > 0 ends the rays outside r_+ that move inward
    below r_fall (at most the prograde photon orbit kerr.r_photon_prograde(a)), as HORIZON for a camera
    outside the horizon and as BEYOND for one inside (horizon_margin = -1); with the plunging region only where
    its gas is colder than 200 K (it cools inward, so the rest of the ray could not see visible light even
    blueshifted 2x; with plunge_beta <= 0 the stop is off). launch_check (a camera between
    the horizons only) ends the rays with P(r_+) < 0 at launch as BEYOND; with mirror (and launch_check) they go
    on instead into the mirror universe, an identical copy of our exterior (geodesic.cpp: mirror_ray),
    and their records have mirrored = 1.

    Streaks (slab only, decorative, off by default; csrc/slab.h): streaks > 0 is the sigma of the log flux of a
    pattern carried by the gas at its circular-orbit Omega(r) and evaluated at each sample's emission time; the
    emitted light scales as the flux (the colour stays that of T(r); the mean flux is unchanged) and the density
    as flux^streak_density. Each of
    the two pattern layers lives streak_period M; streak_lnr is the radial period of the pattern table (ln r);
    streak_t0 is added to every sample's time (the frame time of a static camera). The table: streaks.py.
    slab_sample (streaks only): a step through the gas is split into sub-chords at most slab_sample r long, each
    sampling the pattern (no more RK4 work); without it a coarse step aliases the pattern into ripples.
    streak_grow: the streak sigma grows outward as sigma (1 + streak_grow (r / slab_taper)^2), so that the outer
    disk breaks up into knots before it ends.

    The inner edge (slab only; disk_model.slab_tables builds the tables): isco_flux > 0 puts a torque at the
    ISCO (Agol & Krolik 2000): the flux there is isco_flux times the zero-torque peak flux instead of 0.
    plunge > 0 fills the plunging region: gas inside r_in (the ISCO) falls on the geodesic with the ISCO orbit's
    E and L (Cunningham 1975), through the event horizon to just above the inner one (disk_model.plunge_inner_radius:
    a camera inside the horizon sees the gas on below it), starting with the inward speed |u^r| = plunge; its
    density follows from continuity, from the disk's inflow speed plunge_inflow at the ISCO (default: plunge; small:
    it thins out fast, as the disk drifts in far slower than the gas falls), its temperature is
    T(r_in) (r / r_in)^plunge_beta (it glows only with isco_flux > 0), and the streaks flow in with it (spirals),
    their sigma going from the disk's at the ISCO to plunge_streaks times it by 0.75 r_in. Needs r_in at the ISCO.
    Its velocity, and so its g, is the geodesic's alone (neither speed enters it)."""
    modes = {"sheet": 0, "slab": 1}
    if disk_rotation not in ("prograde", "retrograde"):
        raise ValueError("disk_rotation must be 'prograde' or 'retrograde'")
    sense = 1.0 if disk_rotation == "prograde" else -1.0
    r_in = kerr.r_isco(a, prograde=sense > 0) if r_in is None else r_in
    plunge_r = plunge_e = plunge_l = 0.0
    if plunge > 0 and disk_mode == "slab":
        if abs(r_in - kerr.r_isco(a, prograde=sense > 0)) > 1e-9 * r_in:
            raise ValueError("the plunging region needs the disk to start at the ISCO (r_in=None)")
        plunge_e, plunge_l, _ = kerr.circular_orbit(r_in, sense * a)
        plunge_e, plunge_l = float(plunge_e), float(sense * plunge_l)      # L in the hole's azimuth
        plunge_r = disk_model.plunge_inner_radius(a, plunge_e, plunge_l)
        if plunge_beta <= 0:
            r_fall = 0.0
    if disk_mode == "slab" and not slab_exact:
        h_max = slab_h * max(1.0, (r_out / r_in) ** slab_flare)
        eps = min(eps, 0.25 * h_max)
    return TraceParamsC(
        a=a,
        r_stop=kerr.r_horizon(a) * (1.0 + horizon_margin),
        r_escape=r_escape,
        eps=eps,
        disk_r_in=r_in,
        disk_r_out=r_out,
        p_max=p_max,
        slab_h=slab_h,
        slab_flare=slab_flare,
        slab_tau=slab_tau,
        slab_slope=slab_slope,
        slab_taper=slab_taper,
        slab_inner=slab_inner,
        disk_sense=sense,
        max_steps=max_steps,
        disk_on=int(disk),
        disk_mode=modes[disk_mode],
        r_fall=r_fall,
        streak_amp=streaks,
        streak_density=streak_density,
        streak_period=streak_period,
        streak_lnr=streak_lnr,
        streak_t0=streak_t0,
        slab_sample=slab_sample,
        streak_grow=streak_grow,
        plunge_r=plunge_r,
        plunge_e=plunge_e,
        plunge_l=plunge_l,
        plunge_streaks=plunge_streaks,
        isco_flux=isco_flux,
        plunge_u0=plunge,
        plunge_inflow=plunge if plunge_inflow is None else plunge_inflow,
        plunge_beta=plunge_beta,
        fall_status=BEYOND if horizon_margin <= -1.0 else HORIZON,
        launch_check=int(launch_check),
        mirror=int(mirror and launch_check),
        slab_exact=int(slab_exact),
    )


def params_struct(params, precision="fp64"):
    """Convert trace_params() output to the struct of the given precision."""
    cls = PRECISIONS[precision].params
    if isinstance(params, cls):
        return params
    return cls(**{name: getattr(params, name) for name, _ in cls._fields_})


def camera_struct(cam, precision="fp64"):
    """Convert a camera.CameraFrame to the C struct of the given precision."""
    prec = PRECISIONS[precision]
    c = prec.camera()
    for i in range(4):
        for j in range(4):
            c.e_low[i][j] = float(cam.e_low[i, j])
    c.t = float(cam.t)
    c.pos = prec.vec3(*map(float, cam.pos))
    c.tan_half_fov = float(cam.tan_half_fov)
    c.width, c.height = int(cam.width), int(cam.height)
    return c
