# The look (exposure rule, tone-mapping operator) is a choice, not physics.
"""Colors of a blackbody: temperature -> what a camera or an eye would see.

What the camera receives from a disk element is thermal radiation. Gas at
temperature T radiates the Planck spectrum B_lambda(T). Light leaving it with
frequency ratio g = nu_camera / nu_emitter arrives with the spectrum
B_nu(g T): I_nu / nu^3 is conserved along a ray (Lindquist 1966), and Planck's
law has the form nu^3 f(nu / T), so shifting every frequency by g is the same as
a blackbody at temperature g T, with the amplitude unchanged. So the observed
color of a disk pixel is a function of one number, T_obs = g T(r).

From a spectrum to a pixel:
  1. XYZ: weight the spectrum with the CIE 1931 colour-matching functions
     xbar, ybar, zbar (how the average human eye responds). Y is the luminance.
  2. linear sRGB: a fixed 3x3 matrix applied to XYZ (sRGB primaries, D65 white).
  3. tone mapping: the disk spans a huge range of luminance, a screen does not.
     Reinhard's global operator maps luminance Y to Y / (1 + Y) and keeps the
     chromaticity (Reinhard et al. 2002).
  4. sRGB encoding: the display's transfer curve ("gamma").
Step 1 needs an integral over wavelength per pixel; as it depends only on
T_obs it is done once on a grid of temperatures (BlackbodyTable) and each pixel
interpolates.

The colour-matching functions are the multi-lobe analytic fit of Wyman, Sloan &
Shirley (2013), J. Comput. Graph. Tech. 2(2):1-11 (not the CIE table itself:
see tests/test_color.py for how close it is: better than 1 % of the table, and
Planckian chromaticities within 0.001 for T >= 3000 K). Replace cmf() by the
table to remove that approximation.

References:
  Lindquist (1966), Ann. Phys. 37:487, https://doi.org/10.1016/0003-4916(66)90207-7
  Reinhard, Stark, Shirley & Ferwerda (2002), ACM Trans. Graph. 21(3):267,
    https://doi.org/10.1145/566654.566575
"""

from functools import cache

import numpy as np
from scipy import constants as const

from .xp import array_module

C2 = const.h * const.c / const.k  # second radiation constant hc/k = 1.4388e-2 m K
LAMBDA_NM = np.arange(380.0, 781.0, 1.0)  # visible range, 1 nm steps

XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]])


def _lobe(lam, mu, s1, s2):
    """Piecewise Gaussian: width s1 below mu, s2 above."""
    return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, s1, s2)) ** 2)


def cmf(lam_nm):
    """CIE 1931 colour-matching functions xbar, ybar, zbar at wavelength lam_nm
    (Wyman, Sloan & Shirley 2013, multi-lobe fit). Returns an array (..., 3)."""
    lam = np.asarray(lam_nm, dtype=float)
    x = (1.056 * _lobe(lam, 599.8, 37.9, 31.0) + 0.362 * _lobe(lam, 442.0, 16.0, 26.7)
         - 0.065 * _lobe(lam, 501.1, 20.4, 26.2))
    y = 0.821 * _lobe(lam, 568.8, 46.9, 40.5) + 0.286 * _lobe(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(lam, 437.0, 11.8, 36.0) + 0.681 * _lobe(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def blackbody_xyz(T):
    """XYZ of a blackbody of temperature T (array, kelvin), by direct integration:
    X = sum_lambda B_lambda(T) xbar(lambda) dlambda, B_lambda = 2 h c^2 / lambda^5 / (exp(hc/(lambda k T)) - 1).
    Y is then the radiance in W / (m^2 sr) weighted by ybar."""
    T = np.asarray(T, dtype=float)[..., None]
    lam = LAMBDA_NM * 1e-9
    with np.errstate(over="ignore"):
        planck = 2 * const.h * const.c**2 / lam**5 / np.expm1(C2 / (lam * T))  # exp overflow -> 0
    return (planck[..., None] * cmf(LAMBDA_NM)).sum(axis=-2) * 1e-9


class BlackbodyTable:
    """XYZ of a blackbody on a logarithmic temperature grid, for fast lookup.

    Stored as log10 Y and the ratios X/Y, Z/Y, all smooth in log T. Below T_MIN
    the visible radiance is zero for all practical purposes (black)."""

    T_MIN, T_MAX, N = 200.0, 1e9, 4096

    def __init__(self):
        self.logT = np.linspace(np.log10(self.T_MIN), np.log10(self.T_MAX), self.N)
        xyz = blackbody_xyz(10.0**self.logT)
        self.logY = np.log10(xyz[:, 1])
        self.xy_ratio = xyz[:, 0] / xyz[:, 1]
        self.zy_ratio = xyz[:, 2] / xyz[:, 1]

    def _arrays(self, xp):
        """The table as arrays of the library xp (copied to the GPU once for CuPy)."""
        if xp is np:
            return self.logT, self.logY, self.xy_ratio, self.zy_ratio
        cache = self.__dict__.setdefault("_on_device", {})
        if xp not in cache:
            cache[xp] = tuple(xp.asarray(a) for a in (self.logT, self.logY, self.xy_ratio, self.zy_ratio))
        return cache[xp]

    def xyz(self, T):
        """XYZ for temperatures T (any shape; NumPy or CuPy array). T < T_MIN gives 0,
        T above the grid is clamped."""
        xp = array_module(T)
        logT, logY, xy_ratio, zy_ratio = self._arrays(xp)
        T = xp.asarray(T, dtype=float)
        lt = xp.log10(xp.clip(T, self.T_MIN, self.T_MAX))
        Y = 10.0 ** xp.interp(lt, logT, logY)
        out = xp.stack([xp.interp(lt, logT, xy_ratio) * Y, Y, xp.interp(lt, logT, zy_ratio) * Y], axis=-1)
        return xp.where((T >= self.T_MIN)[..., None], out, 0.0)


@cache
def blackbody_table():
    return BlackbodyTable()


# The table of the kernels (csrc/slab.h: BH_N_XYZ entries, log10 T from BH_XYZ_LOG_T0 to BH_XYZ_LOG_T1).
KERNEL_XYZ_N, KERNEL_XYZ_LOG_T0, KERNEL_XYZ_LOG_T1 = 1024, 2.6, 9.0


def kernel_xyz_table():
    """CIE XYZ of a blackbody on the grid log10 T = 2.6 ... 9 (400 K ... 1e9 K, 1024 points) as
    float32 (3 * 1024,), entry 3 i + c = component c at grid point i. Set it with
    cpu.set_slab_tables or the GPU tracer; the kernels interpolate linearly in log T."""
    logT = np.linspace(KERNEL_XYZ_LOG_T0, KERNEL_XYZ_LOG_T1, KERNEL_XYZ_N)
    return blackbody_xyz(10.0**logT).astype(np.float32).reshape(-1)


def srgb_encode(lin):
    """Linear sRGB in [0, 1] -> sRGB-encoded (the standard piecewise transfer curve)."""
    xp = array_module(lin)
    lin = xp.clip(lin, 0.0, 1.0)
    return xp.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def tone_map(xyz, y_ref, exposure=0.0, encode=True):
    """XYZ (..., 3) -> display sRGB floats in [0, 1] (NumPy or CuPy array).

    The luminance is scaled so that Y = y_ref (times 2**exposure) becomes 1, then
    compressed with Reinhard's operator Y -> Y / (1 + Y); the color keeps its
    chromaticity (all of R, G, B are multiplied by the same factor). Components
    outside the sRGB gamut (negative) are clipped to 0.
    exposure is in photographic stops (+1 doubles the brightness).
    encode=False returns the linear values, before the sRGB transfer curve (for
    blending, filtering and averaging in linear light)."""
    xp = array_module(xyz)
    scaled = xp.asarray(xyz, dtype=float) * (2.0**exposure / y_ref)
    X, Y, Z = scaled[..., 0], scaled[..., 1], scaled[..., 2]
    # linear sRGB_i = sum_j M_ij XYZ_j, written out (no matrix product: CuPy's needs cuBLAS)
    rgb = xp.stack([XYZ_TO_SRGB[i, 0] * X + XYZ_TO_SRGB[i, 1] * Y + XYZ_TO_SRGB[i, 2] * Z for i in range(3)], axis=-1)
    rgb = rgb * (1.0 / (1.0 + Y))[..., None]  # Reinhard: Y -> Y/(1+Y), i.e. all of R, G, B times 1/(1+Y)
    return srgb_encode(rgb) if encode else rgb
