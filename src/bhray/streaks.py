"""The streak pattern of the slab disk (csrc/slab.h, TraceParams.streak_*).

What is physical and what is not. The pattern is a dye painted on the gas: its brightness pattern is a free
choice made to look like the sheared knots and lanes of simulated disks (as in NASA Goddard's 2019
visualization, Schnittman). Its MOTION is not free: the kernel carries it with the gas's circular-orbit
angular velocity Omega(r) = s / (r^1.5 + s a) and evaluates it at the Kerr-Schild time of every sample along
every ray, so differential rotation, frame dragging (in Omega) and all light-travel delays are those of the
Kerr geometry; the Doppler and gravitational shifts of the streaks are those of the gas (gas_g).

The table f(u, psi): u = ln r over one period `lnr_period` (rows), psi the comoving azimuth over one turn
(columns), periodic in both, zero mean and unit variance. It is a sum of
  - an anisotropic Gaussian random field, long along the orbit and thin in radius (spectral synthesis with
    a power-law spectrum: structure on all scales between the table's resolution and the correlation
    lengths), and
  - ridged filaments (1 - |n|)^2 of a second such field: thin bright lanes.
The kernel turns f into the flux factor exp(sigma f - sigma^2 / 2) (the mean flux is unchanged).

Two looks (STYLES), both Gaussian fields, so the mean flux stays unchanged:
  - "fine" (the default): power-law spectrum, structure down to the table's resolution, plus the ridged
    filaments: many thin hairlines;
  - "knots": a steep spectrum (slope 4) with no ridges, the turnover at ~0.06 in ln r and azimuthal mode ~8:
    thick, separate knots with dark gaps between them, closer to NASA Goddard's 2019 visualization. Meant for
    a larger sigma (~1.6), a shorter layer life (streak_period ~40 M, so that the shear winds them up less) and
    a thinner layer (H/r ~0.01, so that grazing rays smear them less).

    from bhray import streaks
    tab = streaks.pattern_table()          # float32 (BH_STREAK_NU, BH_STREAK_NPSI)
    tab = streaks.style_table("knots")
"""

from functools import cache

import numpy as np

NU, NPSI = 256, 2048          # must match BH_STREAK_NU, BH_STREAK_NPSI in csrc/slab.h


def _field(rng, nu, npsi, lnr_period, width, length, slope):
    """Periodic anisotropic Gaussian random field on the (ln r, psi) grid, zero mean, unit variance.
    width: radial correlation length (in ln r), length: azimuthal correlation length (radians);
    amplitude spectrum (1 + kappa^2)^(-slope / 2) with kappa^2 = (k_u width)^2 + (m length)^2, cut off
    smoothly at half the table's resolution."""
    k_u = 2.0 * np.pi * np.fft.fftfreq(nu, d=lnr_period / nu)       # radians per unit ln r
    m = np.fft.fftfreq(npsi, d=1.0 / npsi)                          # azimuthal mode number
    ku, mm = np.meshgrid(k_u, m, indexing="ij")
    kappa2 = (ku * width) ** 2 + (mm * length) ** 2
    nyq_u, nyq_m = np.pi * nu / lnr_period, npsi / 2
    cut = np.exp(-((ku / (0.5 * nyq_u)) ** 2 + (mm / (0.5 * nyq_m)) ** 2))
    amp = (1.0 + kappa2) ** (-0.5 * slope) * cut
    amp[0, 0] = 0.0
    noise = rng.standard_normal((nu, npsi))
    f = np.fft.ifft2(np.fft.fft2(noise) * amp).real
    return (f - f.mean()) / f.std()


@cache
def pattern_table(seed=7, lnr_period=1.0, width=0.025, length=0.35, slope=1.6, ridges=0.6):
    """The streak table (float32, NU x NPSI, row-major [ln r][psi]); see the module docstring.
    width, length: correlation lengths of the base field (ln r, radians: thin in radius, long along the
    orbit); ridges: weight of the ridged filaments. `lnr_period` must equal TraceParams.streak_lnr."""
    rng = np.random.default_rng(seed)
    base = _field(rng, NU, NPSI, lnr_period, width, length, slope)
    n2 = _field(rng, NU, NPSI, lnr_period, 0.6 * width, 1.5 * length, slope)
    ridge = (1.0 - np.minimum(np.abs(n2) / 2.0, 1.0)) ** 2          # thin bright lines where n2 crosses zero
    f = base + ridges * (ridge - ridge.mean()) / ridge.std()
    f = (f - f.mean()) / f.std()
    return np.ascontiguousarray(f, dtype=np.float32)


# the parameters of pattern_table for each look (see the module docstring)
STYLES = {
    "fine": dict(width=0.025, length=0.35, slope=1.6, ridges=0.6),
    "knots": dict(width=0.02, length=0.12, slope=4.0, ridges=0.0),
}


def style_table(style="fine"):
    """The streak table of a named look (STYLES)."""
    if style not in STYLES:
        raise ValueError(f"unknown streak style {style!r}; one of {', '.join(STYLES)}")
    return pattern_table(**STYLES[style])


def log_flux(tab, a, sense, sigma, period, lnr_period, t, x, y, r):
    """NumPy copy of csrc/slab.cpp streak_log_flux (for previews and the CPU/GPU check): ln m at Kerr-Schild
    time t and position (x, y), radius r (arrays broadcast)."""
    lut = tab.astype(np.float64)
    omega = sense / (r * np.sqrt(r) + sense * a)
    phi = np.arctan2(y, x) / (2 * np.pi)
    u = np.log(r) / lnr_period
    c = t / period
    f = np.zeros(np.broadcast(t, x, y, r).shape)
    w2 = np.zeros_like(f)
    for k in (0, 1):
        ck = c + 0.5 * k
        n = np.floor(ck)
        age = ck - n
        w = np.sin(np.pi * age) ** 2
        h = _hash((n.astype(np.int64) * 2 + k) & 0xFFFFFFFF)
        du = (h & 0xFFFF) / 65536.0
        dv = (h >> 16) / 65536.0
        v = phi - omega * age * period / (2 * np.pi) + dv
        f += w * _lookup(lut, u + du, v)
        w2 += w * w
    return sigma * f / np.sqrt(w2) - 0.5 * sigma * sigma


def _hash(x):
    x = np.asarray(x, dtype=np.uint64) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _lookup(lut, u, v):
    nu, npsi = lut.shape
    fu = (u - np.floor(u)) * nu
    fv = (v - np.floor(v)) * npsi
    i0 = np.minimum(fu.astype(np.int64), nu - 1)
    j0 = np.minimum(fv.astype(np.int64), npsi - 1)
    wu, wv = fu - i0, fv - j0
    i1, j1 = (i0 + 1) % nu, (j0 + 1) % npsi
    a0 = (1 - wv) * lut[i0, j0] + wv * lut[i0, j1]
    a1 = (1 - wv) * lut[i1, j0] + wv * lut[i1, j1]
    return (1 - wu) * a0 + wu * a1
