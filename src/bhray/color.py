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

from dataclasses import dataclass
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


# ---------------------------------------------------------------------- camera looks
# A look is what a camera does with the light it receives; the light itself (a blackbody at g T, its brightness)
# is computed before and does not depend on it. "physical" is the plain tone map above. "vivid" is a camera with
# automatic white balance and a film-like response. The white balance multiplies every observed temperature by one
# factor k per frame (the frame's log-average temperature becomes the target): exactly the colour change of one
# global Doppler shift, so blackbody light stays blackbody light, and the ratios of temperatures in the frame (the
# Doppler and gravitational shifts) are kept, while the global blueshift of a falling camera is taken out, as the
# automatic exposure takes out its global brightening. Then the luminance is compressed (Y^compress before
# Reinhard, chromaticity kept) so the dim receding side stays visible, the saturation is raised about the
# luminance, and each channel rolls off softly above `shoulder` (a bright orange turns pale yellow, not flat).
LUMA = np.array([0.2126, 0.7152, 0.0722])   # luminance Y of linear sRGB (R, G, B)
RETEMPER_N = 1024                           # entries of the two tables of the white balance
RETEMPER_LOG_T = (np.log10(900.0), 5.2)     # 900 K (colder: no visible light to speak of) to 160,000 K


@dataclass(frozen=True)
class Look:
    white_balance: float | None = None   # K: the frame's log-average temperature is scaled to this; None: off
    compress: float = 1.0                # exponent of the luminance before Reinhard (1: plain Reinhard)
    saturation: float = 1.0              # about the luminance, in linear light (1: unchanged)
    shoulder: float | None = None        # per-channel soft roll-off above this linear value; None: none

    @property
    def physical(self):
        return self == Look()


LOOKS = {"physical": Look(), "vivid": Look(white_balance=6000.0, compress=0.65, saturation=1.8, shoulder=0.9)}


def _rgb(xyz, xp):
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return xp.stack([XYZ_TO_SRGB[i, 0] * X + XYZ_TO_SRGB[i, 1] * Y + XYZ_TO_SRGB[i, 2] * Z for i in range(3)], axis=-1)


@cache
def retemper_tables():
    """The white balance's tables (float32): the colour coordinate s = (B - R) / (R + G + B) of linear sRGB, which
    rises monotonically with the temperature of a blackbody from 900 K up, and
      s_range, log_t_of_s: log10 T at RETEMPER_N values of s, uniform over s_range (s(900 K), s(160,000 K));
      rgb_of_log_t: (RETEMPER_N, 3) blackbody linear sRGB at luminance 1, log10 T uniform over RETEMPER_LOG_T."""
    lt = np.linspace(*RETEMPER_LOG_T, RETEMPER_N)
    rgb = np.maximum(blackbody_xyz(10.0**lt) @ XYZ_TO_SRGB.T, 0.0)
    rgb_unit = rgb / (rgb @ LUMA)[:, None]
    sv = (rgb[:, 2] - rgb[:, 0]) / rgb.sum(axis=1)
    s_grid = np.linspace(sv[0], sv[-1], RETEMPER_N)
    return (float(sv[0]), float(sv[-1])), np.interp(s_grid, sv, lt).astype(np.float32), rgb_unit.astype(np.float32)


def observed_log_t(rgb):
    """log10 of the blackbody temperature with the colour of linear sRGB (..., 3): the inverse of the blackbody
    colours through s = (B - R) / (R + G + B), clamped to 900-160,000 K. NumPy or CuPy."""
    xp = array_module(rgb)
    (s0, s1), lt_of_s, _ = retemper_tables()
    tot = xp.maximum(rgb.sum(axis=-1), 1e-30)
    sv = (rgb[..., 2] - rgb[..., 0]) / tot
    return xp.interp(sv, xp.linspace(s0, s1, RETEMPER_N, dtype=sv.dtype), xp.asarray(lt_of_s, dtype=sv.dtype))


def retemper(rgb, k):
    """Linear sRGB (..., 3) whose colour is that of blackbodies at T, recoloured as at k T (NumPy): each sample is
    multiplied, channel by channel, by rgb_bb(k T) / rgb_bb(T) for its own T (observed_log_t; luminance-1 blackbody
    colours, so its luminance is kept). A blackbody colour becomes exactly the other blackbody colour; a mixture
    of temperatures moves with them."""
    _, _, rgb_of_lt = retemper_tables()
    lt = observed_log_t(rgb)
    grid = np.linspace(*RETEMPER_LOG_T, RETEMPER_N)
    eps = 1e-4
    out = np.empty_like(rgb)
    for c in range(3):
        c0 = np.interp(lt, grid, rgb_of_lt[:, c])
        c1 = np.interp(lt + np.log10(k), grid, rgb_of_lt[:, c])
        out[..., c] = rgb[..., c] * (c1 + eps) / (c0 + eps)
    return out


def white_balance_factor(xyz, t_target):
    """Automatic white balance: the factor k by which every observed temperature is multiplied so that the
    log-average temperature of the samples xyz (N, 3) becomes t_target (clamped to [1/8, 8]). Each sample counts
    once (its area, not its light), so the brighter, approaching side ends up on the hot side of the target.
    None if there are no samples. NumPy or CuPy input."""
    if xyz.shape[0] == 0:
        return None
    xp = array_module(xyz)
    rgb = xp.maximum(_rgb(xp.asarray(xyz, dtype=float), xp), 0.0)
    return float(np.clip(t_target / 10.0 ** float(xp.mean(observed_log_t(rgb))), 0.125, 8.0))


def graded_tone_map(xyz, y_ref, exposure=0.0, look=Look(), balance=None, encode=True):
    """tone_map with a camera look (Look; the physical look gives tone_map exactly). balance: the white balance
    factor of this frame (white_balance_factor; None: none). The look is computed in float32 (plenty for a
    display, and pow and exp in float64 are slow on consumer GPUs)."""
    if look.physical and balance is None:
        return tone_map(xyz, y_ref, exposure, encode)
    xp = array_module(xyz)
    if xp.__name__ == "cupy":
        rgb = graded_tone_map_gpu(xyz[..., 0], xyz[..., 1], xyz[..., 2], y_ref, exposure, look, balance)
        return srgb_encode(rgb) if encode else rgb
    f32 = xp.float32
    rgb = xp.maximum(_rgb(xp.asarray(xyz, dtype=f32) * f32(2.0**exposure / y_ref), xp), 0.0)
    if balance is not None and balance != 1.0:
        rgb = retemper(rgb, balance).astype(f32)
    Y = rgb[..., 0] * LUMA[0] + rgb[..., 1] * LUMA[1] + rgb[..., 2] * LUMA[2]
    Yc = Y if look.compress == 1.0 else Y ** f32(look.compress)
    L = Yc / (1.0 + Yc)
    rgb = rgb * (L / xp.maximum(Y, f32(1e-30)))[..., None]
    if look.saturation != 1.0:
        rgb = xp.maximum(L[..., None] + f32(look.saturation) * (rgb - L[..., None]), 0.0)
    if look.shoulder is not None:
        k = f32(look.shoulder)
        rgb = xp.where(rgb > k, k + (1 - k) * (1 - xp.exp(-(rgb - k) / (1 - k))), rgb)
    return srgb_encode(rgb) if encode else rgb


_GRADED_SRC = """
const int nt = {n};
float X = x * scale, Y = y * scale, Z = z * scale;
float R = fmaxf({m00}f * X + {m01}f * Y + {m02}f * Z, 0.f);
float G = fmaxf({m10}f * X + {m11}f * Y + {m12}f * Z, 0.f);
float B = fmaxf({m20}f * X + {m21}f * Y + {m22}f * Z, 0.f);
float tot = R + G + B;
if (dlk != 0.f && tot > 0.f) {{                 // white balance: recolour as at k T (color.retemper)
    float u = ((B - R) / tot - {s0}f) * {s_scale}f;
    u = fminf(fmaxf(u, 0.f), nt - 1.001f);
    int j = (int)u;                          // (i is the element index)
    float w = u - j;
    float lt = (1.f - w) * lt_of_s[j] + w * lt_of_s[j + 1];
    float v0 = fminf(fmaxf((lt - {lt0}f) * {lt_scale}f, 0.f), nt - 1.001f);
    float v1 = fminf(fmaxf((lt + dlk - {lt0}f) * {lt_scale}f, 0.f), nt - 1.001f);
    int i0 = (int)v0, i1 = (int)v1;
    float w0 = v0 - i0, w1 = v1 - i1;
    float f[3];
    for (int c = 0; c < 3; c++) {{
        float c0 = (1.f - w0) * rgb_of_lt[3 * i0 + c] + w0 * rgb_of_lt[3 * i0 + 3 + c];
        float c1 = (1.f - w1) * rgb_of_lt[3 * i1 + c] + w1 * rgb_of_lt[3 * i1 + 3 + c];
        f[c] = (c1 + 1e-4f) / (c0 + 1e-4f);
    }}
    R *= f[0]; G *= f[1]; B *= f[2];
}}
float lum = 0.2126f * R + 0.7152f * G + 0.0722f * B;
float lc = cexp == 1.f ? lum : powf(lum, cexp);
float L = lc / (1.f + lc);
float k = L / fmaxf(lum, 1e-30f);
R *= k; G *= k; B *= k;
if (sat != 1.f) {{
    R = fmaxf(L + sat * (R - L), 0.f); G = fmaxf(L + sat * (G - L), 0.f); B = fmaxf(L + sat * (B - L), 0.f);
}}
if (knee < 1.f) {{
    float wk = 1.f - knee;
    if (R > knee) R = knee + wk * (1.f - expf(-(R - knee) / wk));
    if (G > knee) G = knee + wk * (1.f - expf(-(G - knee) / wk));
    if (B > knee) B = knee + wk * (1.f - expf(-(B - knee) / wk));
}}
out[3 * i] = R; out[3 * i + 1] = G; out[3 * i + 2] = B;
"""


@cache
def _graded_kernel():
    import cupy as cp

    (s0, s1), lt_of_s, rgb_of_lt = retemper_tables()
    n = RETEMPER_N
    src = _GRADED_SRC.format(
        n=n, s0=repr(float(s0)), s_scale=repr(float((n - 1) / (s1 - s0))), lt0=repr(float(RETEMPER_LOG_T[0])),
        lt_scale=repr(float((n - 1) / (RETEMPER_LOG_T[1] - RETEMPER_LOG_T[0]))),
        **{f"m{i}{j}": repr(float(XYZ_TO_SRGB[i, j])) for i in range(3) for j in range(3)})
    kernel = cp.ElementwiseKernel(
        "float32 x, float32 y, float32 z, float32 scale, float32 dlk, float32 cexp, float32 sat, float32 knee, "
        "raw float32 lt_of_s, raw float32 rgb_of_lt", "raw float32 out", src, "bhray_graded_tone_map")
    return kernel, cp.asarray(lt_of_s), cp.asarray(rgb_of_lt.reshape(-1))


def graded_tone_map_gpu(X, Y, Z, y_ref, exposure=0.0, look=Look(), balance=None):
    """graded_tone_map on the GPU in one fused kernel (the same steps in float32; X, Y, Z: CuPy arrays of one shape,
    any dtype and strides). Returns linear display RGB, float32, shape X.shape + (3,)."""
    import cupy as cp

    kernel, lt_of_s, rgb_of_lt = _graded_kernel()
    X, Y, Z = (cp.asarray(v, dtype=cp.float32) for v in (X, Y, Z))
    out = cp.empty(X.shape + (3,), dtype=cp.float32)
    f = np.float32
    dlk = 0.0 if balance is None else np.log10(balance)
    kernel(X, Y, Z, f(2.0**exposure / y_ref), f(dlk), f(look.compress), f(look.saturation),
           f(1.0 if look.shoulder is None else look.shoulder), lt_of_s, rgb_of_lt, out)
    return out
