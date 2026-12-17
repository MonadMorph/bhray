"""GPU backend: CuPy + NVRTC around csrc/bhray_cuda.cu.

Same interface as cpu.py for images:

    rec = gpu.trace_image(cam, params, kernel="naive")       # (H, W) record

kernel is one of KERNELS (see csrc/bhray_cuda.cu for what each one does).
GPUTracer.trace_image also returns the kernel time in milliseconds.

Precision. The kernels are written against `real` (csrc/common.h) and compiled
once per precision: "fp32" (-DBH_FP32, the default) or "fp64". Choose with the
`precision` argument, the --precision option of the commands, or the
environment variable BHRAY_PRECISION. The record that comes back is always
RAY_RESULT_DTYPE (double), whatever the kernels used, so shading and analysis
code does not depend on it. Camera and trace parameters are given in double
and converted when they are copied to the GPU (structs.py).
FP32 is about 40x faster on a GeForce/RTX/A40-class GPU (FP64 runs at 1/64 of
the FP32 rate there) but rays that skim the photon orbit amplify rounding
errors: see tests/test_gpu.py for the measured differences from FP64.

Notes:
  * The CUDA source is compiled at run time by NVRTC (needs a CUDA toolkit's
    NVRTC library and an NVIDIA driver, not nvcc). Before compiling, every
    #include "..." is pasted in, so CuPy's kernel cache, which is keyed on the
    source text (and the options), sees changes to any file in csrc/.
  * CuPy has no structured dtypes, so the per-pixel records are written into a
    raw byte buffer on the GPU and viewed with the record dtype after copying
    to the host. Coloring is done on the host for now.
"""

import ctypes as C
import os
import re
from functools import cache
from pathlib import Path

import numpy as np

from . import color, streaks
from .structs import PRECISIONS, RAY_RESULT_DTYPE, RUNNING, camera_struct, params_struct

CSRC = Path(__file__).resolve().parent / "csrc"
KERNELS = ("naive", "tiled", "persistent", "wavefront")
DEFAULT_PRECISION = "fp32"

_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"\s*$')


def resolve_precision(precision=None):
    """The precision to use: the argument, else $BHRAY_PRECISION, else DEFAULT_PRECISION."""
    name = precision or os.environ.get("BHRAY_PRECISION") or DEFAULT_PRECISION
    name = name.lower()
    if name not in PRECISIONS:
        raise ValueError(f"precision must be one of {tuple(PRECISIONS)}, not {name!r}")
    return name


def cuda_source(entry="bhray_cuda.cu"):
    """The CUDA entry file with every #include "..." pasted in, recursively.
    Each header is pasted once (they all have include guards), and #line
    markers keep compiler messages pointing at the original files and lines."""
    seen = set()

    def expand(name):
        out = [f'#line 1 "{name}"']
        for n, line in enumerate((CSRC / name).read_text().splitlines(), start=1):
            m = _INCLUDE.match(line)
            if not m:
                out.append(line)
                continue
            inc = m.group(1)
            if inc.endswith(".h") and inc in seen:
                out.append(f"// (already included: {inc})")
                continue
            seen.add(inc)
            out.append(expand(inc))
            out.append(f'#line {n + 1} "{name}"')
        return "\n".join(out)

    return expand(entry)


def available():
    """True if CuPy is installed and sees a CUDA device."""
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class GPUTracer:
    """Compiles the kernels once and traces images on the current CUDA device."""

    def __init__(self, precision=None):
        try:
            import cupy as cp
        except ImportError as e:
            raise RuntimeError(
                "CuPy is not installed. On Linux with an NVIDIA GPU: uv sync --extra gpu, "
                "then run with uv run --extra gpu ...") from e

        self.cp = cp
        self.precision = PRECISIONS[resolve_precision(precision)]
        # Extra NVRTC options for kernel experiments, e.g. BHRAY_NVRTC_OPTIONS="--maxrregcount=128"
        # (a cap on the registers per thread: more blocks fit on an SM, the rest spills to local memory).
        extra = tuple(os.environ.get("BHRAY_NVRTC_OPTIONS", "").split())
        base = self.precision.nvrtc_options
        if any(o.startswith("--maxrregcount") for o in extra):      # the experiment's cap replaces the default one
            base = tuple(o for o in base if not o.startswith("--maxrregcount"))
        self.module = cp.RawModule(code=cuda_source(), options=("-std=c++17",) + base + extra)
        names = ("struct_sizes", "trace_naive", "trace_tiled", "trace_persistent",
                 "wavefront_init", "wavefront_advance")
        self.fn = {name: self.module.get_function(name) for name in names}  # compiles here
        dev = cp.cuda.Device()
        self.n_sm = dev.attributes["MultiProcessorCount"]
        self.device_name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
        self._check_struct_sizes()
        self.set_slab_tables(None, color.kernel_xyz_table())
        self.streak_style = None
        self.set_streak_style("fine")     # the default streak pattern (used if streaks > 0)

    def set_slab_tables(self, temperature_table, xyz_table=None, plunge_table=None):
        """Copy the slab's tables to the GPU (csrc/slab.h): the gas temperature, which depends on
        the spin and the temperature scale (disk_model.kernel_temperature_table), the blackbody
        colors (color.kernel_xyz_table, set once when the tracer is made) and the plunging region
        (disk_model.plunge_table). None leaves a table as it is."""
        cp = self.cp
        for name, table in (("bh_temp_lut", temperature_table), ("bh_xyz_lut", xyz_table),
                            ("bh_plunge_lut", plunge_table)):
            if table is None:
                continue
            host = np.ascontiguousarray(table, dtype=np.float32)
            dev = cp.ndarray(host.shape, dtype=cp.float32, memptr=self.module.get_global(name))
            dev.set(host)

    def set_streak_table(self, table):
        """Copy a streak pattern (streaks.pattern_table: float32 NU x NPSI) to the GPU (csrc/slab.h)."""
        host = np.ascontiguousarray(table, dtype=np.float32)
        assert host.shape == (streaks.NU, streaks.NPSI), host.shape
        dev = self.cp.ndarray(host.shape, dtype=self.cp.float32, memptr=self.module.get_global("bh_streak_lut"))
        dev.set(host)
        self.streak_style = None        # a custom table: no named style

    def set_streak_style(self, style):
        """Copy the table of a named streak look (streaks.STYLES) to the GPU, unless it is already there."""
        if style != self.streak_style:
            self.set_streak_table(streaks.style_table(style))
            self.streak_style = style

    def _check_struct_sizes(self):
        cp, prec = self.cp, self.precision
        out = cp.zeros(4, dtype=cp.int32)
        self.fn["struct_sizes"]((1,), (1,), (out,))
        got = [int(v) for v in out.get()]
        expected = [np.dtype(prec.real).itemsize, C.sizeof(prec.camera), C.sizeof(prec.params),
                    prec.record.itemsize]
        if got != expected:
            raise RuntimeError(f"struct sizes on the GPU {got} != host mirrors {expected} ({prec.name})")

    def _set_constant(self, name, struct):
        """Copy a ctypes struct into the __constant__ variable `name`."""
        cp = self.cp
        host = np.frombuffer(bytes(struct), dtype=np.uint8)
        dev = cp.ndarray(host.shape, dtype=cp.uint8, memptr=self.module.get_global(name))
        dev.set(host)

    def trace_image(self, cam, params, kernel="naive", **options):
        """Trace one ray per pixel. Returns (record (H, W), kernel time in ms).
        The record is RAY_RESULT_DTYPE (double) whatever the kernel precision.
        Options as in _run."""
        out, ms = self._run(cam, params, kernel, **options)
        prec = self.precision
        rec = out.get().view(prec.record).reshape(cam.height, cam.width)
        if prec.record != RAY_RESULT_DTYPE:
            rec = rec.astype(RAY_RESULT_DTYPE)  # field by field, up to double
        return rec, ms

    def trace_fields(self, cam, params, kernel="naive", **options):
        """Like trace_image, but the record stays on the GPU: returns ({field name:
        CuPy array (H, W)}, time in ms). The arrays are strided views of one buffer
        (no copy), in the precision of the kernels (the record's own dtype), so
        that images can be shaded on the GPU without a host round trip."""
        cp, prec = self.cp, self.precision
        out, ms = self._run(cam, params, kernel, **options)
        shape = (cam.height, cam.width)
        strides = (cam.width * prec.record.itemsize, prec.record.itemsize)
        fields = {}
        for name in prec.record.names:
            dtype, offset = prec.record.fields[name][:2]
            fields[name] = cp.ndarray(shape, dtype=dtype, memptr=out.data + offset, strides=strides)
        return fields, ms

    def _run(self, cam, params, kernel="naive", block=128, blocks_per_sm=4,
             steps_per_round=32, wavefront_steps=64):
        """Launch a kernel; returns (the raw record buffer on the GPU, time in ms).

        block: threads per block (naive, persistent, wavefront; tiled is fixed at 128)
        blocks_per_sm: persistent grid size = blocks_per_sm * number of SMs
        steps_per_round: persistent: steps between lane refills
        wavefront_steps: wavefront: steps per launch between compactions
        """
        if kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}")
        if block % 32:
            raise ValueError("block must be a multiple of 32 (whole warps)")
        cp, prec = self.cp, self.precision
        self._set_constant("c_cam", camera_struct(cam, prec.name))
        self._set_constant("c_tp", params_struct(params, prec.name))
        n = cam.width * cam.height
        out = cp.zeros(n * prec.record.itemsize, dtype=cp.uint8)

        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        if kernel == "naive":
            self.fn["trace_naive"](((n + block - 1) // block,), (block,), (out,))
        elif kernel == "tiled":
            grid = ((cam.width + 15) // 16, (cam.height + 7) // 8)
            self.fn["trace_tiled"](grid, (128,), (out,))
        elif kernel == "persistent":
            counter = cp.zeros(1, dtype=cp.int32)
            self.fn["trace_persistent"](
                (self.n_sm * blocks_per_sm,), (block,), (out, counter, np.int32(steps_per_round)))
        else:
            self._wavefront(n, out, block, wavefront_steps)
        stop.record()
        stop.synchronize()
        ms = cp.cuda.get_elapsed_time(start, stop)
        return out, ms

    def _wavefront(self, n, out, block, n_steps):
        """V3: advance all live rays n_steps per launch; keep only the live ones."""
        cp = self.cp
        real = cp.dtype(self.precision.real)
        states = cp.empty(7 * n, dtype=real)
        pts = cp.empty(n, dtype=real)
        self.fn["wavefront_init"](((n + block - 1) // block,), (block,), (states, pts, out))
        # status is the first int of each record: a strided int32 view of the buffer.
        status = out.view(cp.int32)[:: self.precision.record.itemsize // 4]
        active = cp.arange(n, dtype=cp.int32)
        while active.size > 0:
            m = active.size
            self.fn["wavefront_advance"](
                ((m + block - 1) // block,), (block,),
                (np.int32(m), active, states, pts, out, np.int32(n_steps)))
            active = active[status[active] == RUNNING]  # compaction (keeps pixel order)


@cache
def _tracer(precision):
    return GPUTracer(precision)


def tracer(precision=None):
    """The GPUTracer of this process for the given precision (compiled on first use)."""
    return _tracer(resolve_precision(precision))


def trace_image(cam, params, kernel="naive", precision=None, **options):
    """One ray per pixel on the GPU; returns the per-pixel record, shape (H, W)."""
    return tracer(precision).trace_image(cam, params, kernel, **options)[0]
