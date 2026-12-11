"""Image order of the disk light: how many times a ray crossed the equatorial plane before it met the disk.

n = 0 is the direct image, n = 1 the first ring (one more pass through the plane, behind or under the hole), n = 2
the next, ... Successive orders shrink by e^gamma, gamma the Lyapunov exponent of the photon orbits (pi for
Schwarzschild: Johnson et al. 2020, doi 10.1126/sciadv.aaz1310; ring orders of a thin disk: Gralla, Holz & Wald
2019, doi 10.1103/PhysRevD.100.024018).

Counted on the host, with no change to the kernels: the CPU library advances the rays CHUNK steps at a time
(cpu.trace_states with max_steps = CHUNK, restarted from the end states: a ray's step depends only on its state, so
the path is the one of a single long trace), and sign changes of z between chunks are counted. The crossing that
ends the ray on the (opaque, sheet) disk is not counted. Two crossings inside one chunk would need half an orbit in
CHUNK steps of about eps r each: impossible for CHUNK = 8 and eps <= 0.01.
"""

import numpy as np

from . import cpu
from .structs import RAY_RESULT_DTYPE

CHUNK = 8


def trace_with_order(states, pts, params, max_steps=200_000):
    """Trace rays (n, 7) with constants pts (n,) to their end with the sheet disk of params (cpu.trace_params).
    Returns (records (n,), order (n,) int): order = crossings of z = 0 before the disk hit, -1 if the ray did not
    end on the disk."""
    n = len(states)
    rec = np.zeros(n, dtype=RAY_RESULT_DTYPE)
    order = np.zeros(n, dtype=np.int32)
    s, p = np.array(states, dtype=np.float64), np.array(pts, dtype=np.float64)
    active = np.arange(n)
    z_prev = s[:, 3].copy()
    chunk = cpu.trace_params(params.a, r_in=params.disk_r_in, r_out=params.disk_r_out, eps=params.eps,
                             r_escape=params.r_escape, max_steps=CHUNK,
                             disk_rotation="prograde" if params.disk_sense > 0 else "retrograde")
    if params.disk_mode != 0:
        raise ValueError("the image order is defined for the opaque sheet disk (disk_mode 'sheet')")
    done = 0
    while active.size and done < max_steps:
        r, end = cpu.trace_states(s[active], p[active], chunk)
        running = r["status"] == cpu.MAXSTEPS
        crossed = running & (np.sign(end[:, 3]) != np.sign(z_prev[active]))
        order[active[crossed]] += 1
        fin = ~running
        rec[active[fin]] = r[fin]
        s[active] = end
        z_prev[active] = end[:, 3]
        active = active[running]
        done += CHUNK
    rec["status"][active] = cpu.MAXSTEPS
    order[rec["status"] != cpu.DISK] = -1
    return rec, order
