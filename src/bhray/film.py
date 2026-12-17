# The look parameters (exposure, glare, dither) are choices, not physics.
"""Finished frames on the GPU: trace, shade, anti-alias, glare, 8-bit.

    film = Film(size=(1920, 1080), ssaa=2)
    scene = dict(a=0.9, r=40.0, incl=80.0, fov=46.0, phi=0.0, r_out=30.0)
    fields, ms = film.trace(scene)                       # rays on the GPU, record stays there
    y_ref = film.auto_y_ref(fields, scene["a"], t_unit)  # exposure (once per film)
    frame = film.frame(fields, scene["a"], t_unit, y_ref)    # (H, W, 3) uint8 on the host

or with any camera frame and trace parameters (a falling camera, the slab disk):

    cam = worldline.frame(tau, W * ssaa, H * ssaa, fov)      # trajectory.py
    params = cpu.trace_params(a, disk_mode="slab", p_max=1e4, horizon_margin=-1, ...)
    fields, ms = film.trace(cam, params, unit=t_unit, precision="fp32")
    frame = film.frame(fields, a, t_unit, y_ref, cam=cam, slab=True, failed_black=True)

Steps of film.frame, all on the GPU, in linear light until the very end:
  1. shade every sample (ssaa x ssaa per output pixel): the disk (sheet: the thin-disk
     color at the first crossing; slab: the XYZ the ray collected, tone mapped, see slab.h),
     the sky from the star texture seen with the camera's Doppler shift g = 1 / p_t
     (the stars ahead of a falling camera turn blue and brighter), the horizon black;
  2. average the samples of each output pixel (anti-aliasing: the shadow edge,
     the photon ring and the stars would otherwise shimmer);
  3. veiling glare: add a little of the image blurred at two scales, as lens
     scattering does; bright areas bleed into the dark;
  4. sRGB transfer curve and 8-bit quantization with triangular dither, which
     hides the banding of smooth dark gradients.
The tone mapping (color.tone_map, Reinhard) is applied per sample before the
average; the exposure y_ref is fixed for a whole film so that brightness
changes come only from the physics (Doppler boosting, temperature), not from
re-normalizing every frame.
"""

import numpy as np

from . import camera, color, cpu, disk_model, gpu, stars
from .shade import KEY
from .structs import BAD, DISK, ESCAPED, MAXSTEPS, RUNNING

SEAM_RGB = (0.15, 0.85, 1.0)   # the mirror universe's edge (linear RGB, display-referred), cyan


class Film:
    def __init__(self, size=(1920, 1080), ssaa=2, precision=None, kernel="tiled",
                 star_width=16384, seed=7, star_texture=None, glare=((0.10, 3.0), (0.08, 14.0)),
                 streak_style="fine", look="physical"):
        """size: output (width, height); ssaa: samples per pixel side (rays = size * ssaa^2);
        precision: of the kernels (gpu.resolve_precision); star_texture: a CuPy texture to share
        between Films, else built here; glare: ((weight, sigma in pixels at 1080p), ...) of the
        blurred copies added back; streak_style: the look of the streaks (streaks.STYLES), sent to
        the tracer of each frame that has streaks; look: the camera's response (color.Look or a name in
        color.LOOKS; with white balance, pass each frame's factor: white_balance and WhiteBalanceFilter)."""
        import cupy as cp

        self.cp = cp
        self.W, self.H = size
        self.ssaa = ssaa
        self.kernel = kernel
        self.tracer = gpu.tracer(precision)
        self.glare = glare
        self.streak_style = streak_style
        self.look = color.LOOKS[look] if isinstance(look, str) else look
        self.tex = star_texture if star_texture is not None else cp.asarray(stars.make_star_texture(star_width, seed=seed))
        rng = np.random.default_rng(1)
        # triangular noise in 8-bit units (-1, 1), larger than the frame so that each frame can use a random crop
        noise = rng.random((self.H + 64, self.W + 64, 3)) - rng.random((self.H + 64, self.W + 64, 3))
        self.noise = cp.asarray(noise.astype(np.float32))
        self._rng = np.random.default_rng(2)
        self.last_cam = None
        self.nonfinite = 0  # samples that were NaN or infinite and were replaced by black

    # ------------------------------------------------------------------ tracing
    def trace(self, scene, params=None, unit=None, precision=None):
        """Trace the rays of one frame; the record stays on the GPU. Returns
        ({field: CuPy array (H*ssaa, W*ssaa)}, kernel time in ms).

        scene: a dict (a: spin, r, incl: degrees from the spin axis, fov: degrees, optional
        phi: camera azimuth in radians and r_out: disk outer radius) for a camera at rest with
        the opaque disk; or a camera.CameraFrame of size (W * ssaa, H * ssaa) together with
        params (cpu.trace_params). unit: the temperature scale (disk_model.temperature_unit...),
        needed for the slab disk, whose gas-temperature table is sent to the GPU here.
        precision: of this frame's kernels (None: this Film's)."""
        if isinstance(scene, dict):
            cam = camera.static_camera(scene["r"], scene["incl"], scene["a"], self.W * self.ssaa,
                                       self.H * self.ssaa, scene["fov"], phi=scene.get("phi", 0.0))
            params = cpu.trace_params(scene["a"], r_out=scene.get("r_out", 30.0))
        else:
            cam = scene
        tracer = self.tracer if precision is None else gpu.tracer(precision)
        if params.disk_on and params.disk_mode == 1:
            if unit is None:
                raise ValueError("the slab disk needs the temperature scale: trace(..., unit=...)")
            temp, plunge = disk_model.slab_tables(params, unit)
            tracer.set_slab_tables(temp, plunge_table=plunge)
            if params.streak_amp > 0:
                tracer.set_streak_style(self.streak_style)
        self.last_cam = cam
        return tracer.trace_fields(cam, params, self.kernel)

    # ------------------------------------------------------------------ shading
    def _disk_xyz(self, fields, mask, a, t_unit):
        cp = self.cp
        r = fields["disk_r"][mask].astype(cp.float64)
        g = fields["disk_g"][mask].astype(cp.float64)
        return color.blackbody_table().xyz(g * disk_model.temperature(r, a, t_unit))

    def auto_y_ref(self, fields, a, t_unit):
        """The luminance that maps to 1 before tone mapping, such that the log-average
        luminance of the disk of this frame becomes KEY (as in shade.physical_image)."""
        cp = self.cp
        xyz = self._disk_xyz(fields, fields["status"] == DISK, a, t_unit)
        lum = xyz[:, 1][xyz[:, 1] > 0]
        return float(cp.exp(cp.mean(cp.log(lum)))) / KEY if lum.size else 1.0

    def auto_exposure_slab(self, fields, percentile=90.0, target=2.5, floor=1e-3):
        """y_ref for a slab frame chosen from the light itself: among the clearly lit samples (luminance above
        `floor` times the 99.9th percentile, which leaves out the faint tails of the disk) the `percentile`-th
        percentile becomes Y = `target` before tone mapping (Reinhard: 0.71 of the display range for the 90th
        percentile at target 2.5; anchoring the median instead washed out the frames in which a camera falls
        toward the disk, where the luminance spans three decades), so the brightest tenth of the image rolls off
        toward white and the rest keeps its gradient, whatever the frame shows (a falling camera sees luminances that change by orders of magnitude, and a thin
        very bright crescent must not set the exposure). None if (almost) nothing is lit. Use
        ExposureFilter to follow it smoothly in time."""
        cp = self.cp
        y = fields["acc_y"]
        lit = y > 0
        if int(lit.sum()) < 1000:
            return None
        v = y[lit][::7].astype(cp.float64)
        v = v[v > floor * float(cp.percentile(v, 99.9))]
        return float(cp.percentile(v, percentile)) / target

    def white_balance(self, fields, floor=1e-3):
        """White-balance factor of this frame for self.look (color.white_balance_factor) from the lit samples of a
        slab frame (the same samples as auto_exposure_slab); None if the look has none or nothing is lit.
        Use WhiteBalanceFilter to follow it smoothly in time."""
        if self.look.white_balance is None:
            return None
        cp = self.cp
        y = fields["acc_y"]
        lit = y > 0
        if int(lit.sum()) < 1000:
            return None
        xyz = cp.stack([fields["acc_x"][lit][::7], y[lit][::7], fields["acc_z"][lit][::7]], axis=-1).astype(cp.float64)
        xyz = xyz[xyz[:, 1] > floor * float(cp.percentile(xyz[:, 1], 99.9))]
        return color.white_balance_factor(xyz, self.look.white_balance)

    def sky_g(self, cam, rows, cols, mirrored=None):
        """g = nu_camera / nu_at_infinity = 1 / p_t of the rays of the pixels (rows, cols) of
        camera cam (the constant p_t of the backward ray, from the frame as in csrc/camera.cpp:
        p_t = sum_a p^a e_low[a][0] with p^a = (-1, n))."""
        cp = self.cp
        aspect = cam.height / cam.width
        u = (2.0 * (cols + 0.5) / cam.width - 1.0) * cam.tan_half_fov
        v = (1.0 - 2.0 * (rows + 0.5) / cam.height) * cam.tan_half_fov * aspect
        inv = 1.0 / cp.sqrt(1.0 + u * u + v * v)
        e = cam.e_low
        pt = -e[0, 0] + inv * e[1, 0] + u * inv * e[2, 0] + v * inv * e[3, 0]
        if mirrored is not None:      # rays mapped into the mirror universe carry -p_t (geodesic.cpp)
            pt = cp.where(mirrored != 0, -pt, pt)
        return cp.where(pt > 0, 1.0 / cp.maximum(pt, 1e-30), 1.0)

    def mirror_seam(self, cam, a, shape, width=1.0, glow=8.0):
        """Opacity (shape) of the line that marks the mirror
        universe on the samples of camera cam (between the horizons, spin a): the screen curve P(r_+) = 0, where
        P = p_t (r_+^2 + a^2) + a p_phi of each pixel's backward ray decides at launch which rays are mapped (the same
        test as csrc/geodesic.cpp: launch_beyond). P is affine in the ray's direction, so the curve is a conic on the
        screen, found exactly from the camera (not from the traced rays): the distance to it in samples is P / |grad P|.
        The line is `width` output pixels wide (scaled with the height for 1080 lines) with a glow of `glow` pixels
        on the mirror side (P < 0) only, so that the side is clear."""
        cp = self.cp
        H, W = shape
        rp = 1.0 + np.sqrt(1.0 - a * a)
        x, y = float(cam.pos[0]), float(cam.pos[1])
        e = np.asarray(cam.e_low, dtype=np.float64)
        c = [e[k, 0] * (rp * rp + a * a) + a * (x * e[k, 2] - y * e[k, 1]) for k in range(4)]   # P = -c0 + n . c[1:]
        step = 2.0 * cam.tan_half_fov / W                       # one sample in u and in v
        u = ((2.0 * (cp.arange(W) + 0.5) / W - 1.0) * cam.tan_half_fov)[None, :]
        v = ((1.0 - 2.0 * (cp.arange(H) + 0.5) / H) * cam.tan_half_fov * H / W)[:, None]
        inv = 1.0 / cp.sqrt(1.0 + u * u + v * v)
        lin = c[1] + c[2] * u + c[3] * v
        P = -c[0] + inv * lin
        dPu = inv * c[2] - lin * u * inv ** 3
        dPv = inv * c[3] - lin * v * inv ** 3
        d = P / (cp.sqrt(dPu * dPu + dPv * dPv) * step + 1e-300)           # signed distance in samples
        w = max(0.5, width * self.ssaa * (H / self.ssaa) / 1080.0)          # half-width in samples
        g = glow * self.ssaa * (H / self.ssaa) / 1080.0
        line = cp.clip(1.0 - cp.abs(d) / w, 0.0, 1.0)
        line = line * line * (3.0 - 2.0 * line)
        side = cp.where(d < 0, cp.exp(-cp.maximum(-d - w, 0.0) / max(g, 1e-6)), 0.0) * 0.28
        return cp.maximum(line, side).astype(cp.float32)

    def shade_linear(self, fields, a, t_unit, y_ref, exposure=0.0, sky_gain=1.0, cam=None,
                     slab=False, failed_black=False, mirror_seam=None, balance=None):
        """Linear RGB (H*ssaa, W*ssaa, 3) float32 of every sample.

        a: the disk spin (disk_model.disk_spin: minus the spin for a retrograde disk); it only sets the
        temperature T(r) of the opaque sheet (the slab's light comes from the kernel).

        cam: the camera of the frame (default: the last traced): the stars are shown with its
        Doppler shift (None and no last camera: unshifted). slab: the fields come from the slab disk
        (disk_mode 1). failed_black: rays that ran out of steps or failed numerically are black
        instead of magenta (for cameras inside the horizon, where some rays never end). mirror_seam: the spin of
        the hole to draw the line around the mirror universe (camera between the horizons), or None. balance: the
        white balance factor of this frame for self.look (white_balance; None: none)."""
        cp = self.cp
        cam = self.last_cam if cam is None else cam
        status = fields["status"]
        sky = status == ESCAPED
        if slab:
            if self.look.physical and balance is None:
                xyz = cp.stack([fields["acc_x"], fields["acc_y"], fields["acc_z"]], axis=-1).astype(cp.float64)
                img = color.tone_map(xyz, y_ref, exposure, encode=False).astype(cp.float32)
                del xyz
            else:                                                      # a camera look: one fused kernel (color.py)
                img = color.graded_tone_map_gpu(fields["acc_x"], fields["acc_y"], fields["acc_z"], y_ref, exposure,
                                                self.look, balance)
        else:
            img = cp.zeros(status.shape + (3,), dtype=cp.float32)
            disk = status == DISK
            if disk.any():
                xyz = self._disk_xyz(fields, disk, a, t_unit)
                img[disk] = color.graded_tone_map(xyz, y_ref, exposure, self.look, balance, encode=False).astype(cp.float32)
        if sky.any():
            theta = fields["sky_theta"][sky].astype(cp.float64)
            phi = fields["sky_phi"][sky].astype(cp.float64)
            g = None
            if cam is not None:
                rows, cols = cp.nonzero(sky)
                g = self.sky_g(cam, rows.astype(cp.float64), cols.astype(cp.float64),
                               fields["mirrored"][sky] if "mirrored" in fields else None)
            rgb = stars.sky_rgb(self.tex, theta, phi, g) * sky_gain
            if slab:
                rgb *= fields["trans"][sky].astype(cp.float32)[:, None]   # seen through the disk
                img[sky] += rgb
            else:
                img[sky] = rgb
        failed = (status == MAXSTEPS) | (status == BAD) | (status == RUNNING)
        img[failed] = cp.asarray([0.0, 0.0, 0.0] if failed_black else [1.0, 0.0, 1.0], dtype=cp.float32)
        # A single infinite or NaN sample would be spread over a square by the glare filter:
        # replace them by black, and count them (the scripts report the total: it should be 0).
        bad = ~cp.isfinite(img)
        n_bad = int(bad.sum())
        if n_bad:
            self.nonfinite += n_bad
            img = cp.where(bad, 0.0, img).astype(cp.float32)
        if mirror_seam is not None and cam is not None:    # the mirror universe's edge, cyan
            alpha = self.mirror_seam(cam, mirror_seam, status.shape)[..., None]
            img = img * (1.0 - 0.85 * alpha) + cp.asarray(SEAM_RGB, dtype=cp.float32) * (0.85 * alpha)
        return img

    # ------------------------------------------------------------------ finishing
    def downsample(self, img):
        """Average the ssaa x ssaa samples of each output pixel (linear light)."""
        s = self.ssaa
        h, w = img.shape[0] // s, img.shape[1] // s
        return img.reshape(h, s, w, s, 3).mean(axis=(1, 3))

    def add_glare(self, img):
        """img + sum_k w_k * blur(img, sigma_k): veiling glare."""
        from cupyx.scipy import ndimage

        scale = img.shape[0] / 1080.0
        out = img.copy()
        for weight, sigma in self.glare:
            out += weight * ndimage.gaussian_filter(img, sigma=(sigma * scale, sigma * scale, 0), mode="nearest")
        return out

    def to_uint8(self, img):
        """sRGB-encode and quantize to 8 bits with triangular dither; a host array (H, W, 3)."""
        cp = self.cp
        oy, ox = self._rng.integers(0, 65, size=2)
        noise = self.noise[oy:oy + img.shape[0], ox:ox + img.shape[1]]
        v = color.srgb_encode(img) * 255.0 + noise
        return cp.asnumpy(cp.clip(cp.rint(v), 0, 255).astype(cp.uint8))

    def frame(self, fields, a, t_unit, y_ref, exposure=0.0, sky_gain=1.0, glare=True, cam=None,
              slab=False, failed_black=False, mirror_seam=None, balance=None):
        """The finished frame (H, W, 3) uint8 on the host."""
        img = self.downsample(self.shade_linear(fields, a, t_unit, y_ref, exposure, sky_gain, cam, slab, failed_black,
                                                mirror_seam, balance))
        if glare:
            img = self.add_glare(img)
        return self.to_uint8(img)


class ExposureFilter:
    """Camera auto-exposure that follows the scene smoothly: the log of y_ref (film.auto_exposure_slab)
    is low-pass filtered with a time constant of `tau_s` seconds of film (like the adaptation of an eye or
    a camera), so that the brightness does not jump from frame to frame.

        flt = ExposureFilter(fps=30)
        y_ref = flt.update(film.auto_exposure_slab(fields))     # once per frame, in order
        gain = flt.sky_gain()                                    # stars scale with the same exposure"""

    def __init__(self, fps, tau_s=0.8):
        self.alpha = 1.0 - np.exp(-1.0 / (fps * tau_s))
        self.log_y = None
        self.log_y0 = None

    def update(self, y_new):
        """The filtered y_ref after seeing y_new (None: nothing lit, keep the last one)."""
        if y_new is not None:
            if self.log_y is None:
                self.log_y = self.log_y0 = np.log(y_new)
            else:
                self.log_y += self.alpha * (np.log(y_new) - self.log_y)
        if self.log_y is None:
            raise ValueError("the first frame has nothing lit: no exposure to start from")
        return float(np.exp(self.log_y))

    def sky_gain(self, lo=0.02, hi=10.0):
        """Brightness factor of the (display-referred) stars relative to the first frame's exposure:
        when the exposure goes down for a bright scene, the stars fade with it."""
        return float(np.clip(np.exp(self.log_y0 - self.log_y), lo, hi))


class WhiteBalanceFilter:
    """Automatic white balance that follows the scene smoothly, like ExposureFilter: the log of the factor
    (film.white_balance) is low-pass filtered with a time constant of `tau_s` seconds of film.

        wb = WhiteBalanceFilter(fps=30)
        balance = wb.update(film.white_balance(fields))   # once per frame, in order; None until a frame is lit"""

    def __init__(self, fps, tau_s=0.8):
        self.alpha = 1.0 - np.exp(-1.0 / (fps * tau_s))
        self.log_g = None

    def update(self, g_new):
        """The filtered factor after seeing g_new (None: nothing lit or no white balance, keep the last one)."""
        if g_new is not None:
            lg = np.log(np.asarray(g_new, dtype=float))
            self.log_g = lg if self.log_g is None else self.log_g + self.alpha * (lg - self.log_g)
        return None if self.log_g is None else (float(np.exp(self.log_g)) if np.ndim(self.log_g) == 0 else np.exp(self.log_g))
