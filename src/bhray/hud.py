"""The head-up display of the free-fall film, drawn on finished frames on the host (PIL).

    hud = Hud((1920, 1080), a, wl, pacing, events)
    frame = hud.apply(frame, t, tau, rear=rear_image)          # t: film time, tau: proper time

Four parts:
  * MeridianMap  (top right)    the (rho, z) half-plane through the spin axis (the axis is the left edge): event horizon, inner
                                horizon, ergosurface, photon region, the gas disk, the ring singularity, the camera's
                                path (travelled part solid, the rest dotted), the camera and an arrow for the direction
                                it faces (the part of its forward axis that lies in the map's plane). It zooms with the camera's
                                radius, with a scale bar in M. The map is in Kerr-Schild Cartesian coordinates
                                (rho = sqrt(x^2 + y^2), z): surfaces r = const are oblate spheroids.
  * PacePanel    (bottom right) the current pace in M of proper time per second of film, how much slower it is than
                                the cruise pace, and the plan of the whole film (pace against film time, log scale)
                                with a cursor.
  * rear view    (top left)     the camera looking backward, a picture in picture.
  * banners      (lower middle) a caption for each crossing of a region, fading in and out.

Colors (the dark steps of the first three slots of the dataviz skill's categorical palette, which that palette
document gives as validated against each other, on a dark surface; the validator itself could not be run here:
no Node): blue = ergosphere, aqua = photon region, orange = gas disk. Everything else is neutral ink (white,
gray) told apart by line style: event horizon solid with a black fill, inner horizon dashed, the camera's path
white. Text is always ink, never a series color; the legend names every line.
"""

import functools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import kerr, regions
from .video import paste_over, smooth

INK, INK2 = (239, 239, 239), (156, 156, 156)
BLUE, AQUA, ORANGE = (51, 140, 237), (0, 168, 136), (231, 102, 36)     # ergosphere, photon region, gas disk
PANEL = (8, 8, 10)


def font(size):
    return _font(int(size))


@functools.lru_cache(maxsize=None)     # load_default decodes the font on every call
def _font(size):
    return ImageFont.load_default(size=size)


def banner_texts(a, wl, events, isco=None, plunging=False):
    """{event key: (title, subtitle)}: the caption of each crossing (ASCII only: the default font). isco: the radius of
    the disk's inner edge (default the prograde ISCO); plunging: the gas goes on inside it (the plunging region)."""
    isco = kerr.r_isco(a) if isco is None else isco
    r_plus, r_minus = regions.horizons(a)
    r_pro, r_ret = regions.photon_bounds(a)
    end = events[-1]
    if not wl.falls_in:
        end_text = ("PERIAPSIS", f"the camera turns around at r = {wl.r_min:.2f} M, outside the horizon")
    elif wl.ended_by == "p_max":
        end_text = ("END OF THE INGOING CHART",
                    "the camera reaches the inner horizon on the branch that these coordinates do not cover")
    else:
        end_text = ("TURNING POINT", f"the camera stops moving inward at r = {end['r']:.3f} M (it cannot reach the ring)")
    return {
        "photon_in": ("PHOTON REGION", f"light can move on spherical orbits here (r = {r_pro:.2f} to {r_ret:.2f} M on the equator)"),
        "photon_out": ("LEAVING THE PHOTON REGION", "the camera is now inside the innermost light orbits at its latitude"),
        "isco": (f"ISCO  r = {isco:.2f} M", "no stable circular orbit inside this radius: " +
                 ("from here the gas falls in" if plunging else "in this model the gas disk ends here")),
        "ergo": ("ERGOSPHERE", "space is dragged around so fast that nothing can stay at rest"),
        "r_plus": (f"EVENT HORIZON  r+ = {r_plus:.3f} M", "the point of no return; nothing local marks it. Black: light our ingoing coordinates cannot follow"),
        "r_minus": (f"INNER HORIZON  r- = {r_minus:.3f} M", "the Cauchy horizon: the inner boundary of the region between the horizons"),
        "end": end_text,
    }


def _dashed(draw, pts, fill, width, dash=9, gap=7):
    """Dashed polyline through the pixel points pts (list of (x, y))."""
    pts = np.asarray(pts, dtype=float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    period = dash + gap
    for k in range(int(s[-1] // period) + 1):
        a0, a1 = k * period, min(k * period + dash, s[-1])
        xs = np.interp([a0, a1], s, pts[:, 0])
        ys = np.interp([a0, a1], s, pts[:, 1])
        draw.line([(xs[0], ys[0]), (xs[1], ys[1])], fill=fill, width=width)


class MeridianMap:
    """The map tile; draw(tau) returns an RGBA image of size `size` (width, height). The plot shows the half-plane
    rho >= 0 (the spin axis is the vertical line near the left edge), with equal scales in rho and z."""

    def __init__(self, a, wl, events, size=(400, 500), ss=2, isco=None, yaw_deg=0.0, disk_label="gas disk"):
        """isco: the disk's inner edge (default the prograde ISCO); yaw_deg: the film's --yaw (the facing arrow turns
        with it); disk_label: the legend's name of the disk."""
        self.a, self.size, self.ss = a, size, ss
        self.curves = regions.meridian_curves(a, isco=isco)
        self.events = events
        self.wl, self.yaw = wl, np.radians(yaw_deg)
        self.disk_label = disk_label
        taus = np.linspace(0.0, wl.tau_end, 1500)
        pos = np.array([wl.state(t)[1:4] for t in taus])
        self.taus = taus
        self.path = np.stack([np.hypot(pos[:, 0], pos[:, 1]), pos[:, 2]], axis=1)
        self.r = np.array([kerr.ks_radius(p, a) for p in pos])
        self.plot = size[0] - 20                              # square plot area, 10 px margins
        # widest view: 9.5 M, or enough for the start of the path when the camera starts farther out
        self.span_max = max(9.5, (float(np.hypot(*self.path[0])) + 0.6) / 0.94)

    def span(self, tau):
        """Width (in M) of the plot at proper time tau: it follows the camera's radius, from the whole start (9.5 M, more
        for a start beyond r ~ 8.5 M) down to 6 M, which still holds the whole photon region (rho up to 4.0, |z| up to 2.9
        for a = 0.9)."""
        r = float(np.interp(tau, self.taus, self.r))
        return float(np.clip(1.45 * r + 1.0, 6.0, self.span_max))

    def facing(self, tau):
        """The direction the camera faces, on the map: (d_rho, d_z) of unit length and the fraction f in [0, 1] of the
        forward axis that lies in the map's plane. Forward is the tetrad's e_1 (turned by the yaw toward e_2); its
        Kerr-Schild spatial components v = (v_x, v_y, v_z) give d_rho = (x v_x + y v_y) / rho, d_z = v_z, and
        f = |(d_rho, d_z)| / |v| (Euclidean in the coordinates, as the map is). f near 0: the camera looks along phi."""
        E = self.wl.tetrad(tau)
        e1 = np.cos(self.yaw) * E[1] + np.sin(self.yaw) * E[2]
        v = e1[1:4]
        x, y = self.wl.state(tau)[1:3]
        rho = float(np.hypot(x, y))
        d_rho = (x * v[0] + y * v[1]) / rho if rho > 1e-9 else float(np.hypot(v[0], v[1]))
        d = np.array([d_rho, v[2]])
        n = float(np.hypot(*d))
        return (d / n if n > 0 else d), n / float(np.linalg.norm(v))

    def pixel(self, tau, rho, z):
        """Pixel (x, y) in the tile (at scale 1) of the point (rho, z) of the plot at proper time tau."""
        k = self.plot / self.span(tau)
        return (10 + 0.06 * self.plot + rho * k, 34 + self.plot / 2 - z * k)

    def _static(self):
        """The parts of the tile that do not change: the panel, the title and the legend (drawn once, for
        host speed). They do not overlap the plot square."""
        if getattr(self, "_static_img", None) is None:
            ss, (W, H) = self.ss, self.size
            img = Image.new("RGBA", (W * ss, H * ss), PANEL + (0,))
            d = ImageDraw.Draw(img, "RGBA")
            d.rounded_rectangle([0, 0, W * ss - 1, H * ss - 1], radius=10 * ss, fill=PANEL + (176,))
            d.text((12 * ss, 8 * ss), "MAP  (rho, z) in M", font=font(15 * ss), fill=INK + (255,), anchor="la")
            items = [("ergosphere", "line", BLUE), ("photon region", "box", AQUA), (self.disk_label, "thick", ORANGE),
                     ("event horizon", "line", INK), ("inner horizon", "dash", INK2), ("camera path, facing", "arrow", INK)]
            ly0 = 34 * ss + self.plot * ss + 8 * ss
            for n, (name, style, col) in enumerate(items):
                x = (12 + (n % 2) * 196) * ss
                y = ly0 + (n // 2) * 21 * ss
                if style == "box":
                    d.rectangle([x, y + 3 * ss, x + 22 * ss, y + 15 * ss], fill=AQUA + (70,), outline=AQUA + (255,), width=ss)
                elif style == "arrow":
                    d.line([(x, y + 9 * ss), (x + 16 * ss, y + 9 * ss)], fill=col + (255,), width=int(2.0 * ss))
                    d.polygon([(x + 23 * ss, y + 9 * ss), (x + 15 * ss, y + 4.5 * ss), (x + 15 * ss, y + 13.5 * ss)], fill=col + (255,))
                elif style == "dash":
                    _dashed(d, [(x, y + 9 * ss), (x + 22 * ss, y + 9 * ss)], col + (255,), int(1.6 * ss), dash=5 * ss, gap=4 * ss)
                else:
                    d.line([(x, y + 9 * ss), (x + 22 * ss, y + 9 * ss)], fill=col + (255,), width=int((3.0 if style == "thick" else 2.0) * ss))
                d.text((x + 30 * ss, y + 9 * ss), name, font=font(14 * ss), fill=INK + (255,), anchor="lm")
            self._static_img = img
        return self._static_img.copy()

    def draw(self, tau):
        ss, (W, H) = self.ss, self.size
        img = self._static()
        S = self.span(tau)
        px0, py0, side = 10 * ss, 34 * ss, self.plot * ss          # plot square: left, top, side
        k = side / S                                               # pixels per M
        x_axis, y_eq = 0.06 * side, side / 2                       # the spin axis and the equatorial plane (in the plot)
        tile = img
        img = Image.new("RGBA", (side, side), (0, 0, 0, 150))      # the plot is drawn on its own square, so that it is clipped
        d = ImageDraw.Draw(img, "RGBA")

        def pt(rho, z):
            return (x_axis + rho * k, y_eq - z * k)

        def line(curve):
            return [pt(p[0], p[1]) for p in curve]

        d.line([pt(0, -S), pt(0, S)], fill=INK2 + (110,), width=ss)
        d.line([pt(0, 0), pt(S, 0)], fill=INK2 + (60,), width=ss)
        c = self.curves
        # photon region: aqua fill and outline (for a = 0 the sphere r = 3)
        ph = line(c["photon"] if c["photon"] is not None else c["photon_sphere"])
        if c["photon"] is not None:
            d.polygon(ph, fill=AQUA + (70,))
        d.line(ph + ([ph[0]] if c["photon"] is not None else []), fill=AQUA + (255,), width=int(1.6 * ss))
        # event horizon: black fill; ergosurface in blue
        d.polygon(line(c["horizon"]), fill=(0, 0, 0, 255))
        d.line(line(c["ergo"]), fill=BLUE + (255,), width=int(2.0 * ss))
        d.line(line(c["horizon"]), fill=INK + (255,), width=int(2.0 * ss))
        _dashed(d, line(c["inner"]), INK2 + (255,), int(1.6 * ss), dash=6 * ss, gap=5 * ss)
        # gas disk: from the ISCO outward, on the equator; the ring singularity
        d.line([pt(float(c["isco"][0]), 0), pt(S, 0)], fill=ORANGE + (255,), width=int(3.0 * ss))
        x, y = pt(self.a, 0)
        d.ellipse([x - 3 * ss, y - 3 * ss, x + 3 * ss, y + 3 * ss], outline=INK + (255,), width=int(1.5 * ss))
        # the camera's path: the rest dotted, the travelled part solid; the crossings as dots
        i = int(np.searchsorted(self.taus, tau))
        path = line(self.path)
        for j in range(i, len(path) - 1, 3):
            d.line([path[j], path[min(j + 1, len(path) - 1)]], fill=INK2 + (200,), width=int(1.5 * ss))
        if i > 1:
            d.line(path[:i + 1], fill=INK + (255,), width=int(2.2 * ss))
        for e in self.events:
            if e["key"] == "end":
                continue
            x, y = pt(float(np.interp(e["tau"], self.taus, self.path[:, 0])), float(np.interp(e["tau"], self.taus, self.path[:, 1])))
            done = e["tau"] <= tau
            d.ellipse([x - 3.5 * ss, y - 3.5 * ss, x + 3.5 * ss, y + 3.5 * ss],
                      fill=(INK + (255,)) if done else (0, 0, 0, 255), outline=INK + (255,) if done else INK2 + (255,), width=ss)
        cam = path[min(i, len(path) - 1)]
        # the facing arrow: length 34 px times the in-plane fraction of the forward axis
        (f_rho, f_z), frac = self.facing(tau)
        length = 34 * ss * frac
        if length > 4 * ss:
            ux, uy = f_rho, -f_z                                   # pixel direction (z grows upward)
            tip = (cam[0] + ux * length, cam[1] + uy * length)
            d.line([cam, tip], fill=INK + (255,), width=int(2.4 * ss))
            hw, hl = 5 * ss, 9 * ss                                # arrowhead half width and length
            base = (tip[0] - ux * hl, tip[1] - uy * hl)
            d.polygon([tip, (base[0] - uy * hw, base[1] + ux * hw), (base[0] + uy * hw, base[1] - ux * hw)], fill=INK + (255,))
        d.ellipse([cam[0] - 8 * ss, cam[1] - 8 * ss, cam[0] + 8 * ss, cam[1] + 8 * ss], outline=INK + (140,), width=ss)
        d.ellipse([cam[0] - 5 * ss, cam[1] - 5 * ss, cam[0] + 5 * ss, cam[1] + 5 * ss], fill=INK + (255,), outline=(0, 0, 0, 255), width=int(1.5 * ss))
        # scale bar (a round number of M that is 40-110 px long)
        nice = max(n for n in (0.1, 0.2, 0.5, 1, 2, 5) if n * k / ss <= 110)
        bx, by = 10 * ss, side - 12 * ss
        d.line([(bx, by), (bx + nice * k, by)], fill=INK + (255,), width=int(2 * ss))
        d.text((bx, by - 4 * ss), f"{nice:g} M", font=font(14 * ss), fill=INK + (255,), anchor="lb")
        d.text((x_axis + 4 * ss, 4 * ss), "spin axis", font=font(12 * ss), fill=INK + (255,), anchor="la")
        d.rectangle([0, 0, side - 1, side - 1], outline=INK2 + (90,), width=ss)
        tile.alpha_composite(img, (px0, py0))
        # the zoom (the title and the legend are in the cached static part)
        ImageDraw.Draw(tile, "RGBA").text((W * ss - 12 * ss, 8 * ss), f"{S:.1f} M wide", font=font(13 * ss),
                                          fill=INK2 + (255,), anchor="ra")
        return tile.reduce(ss)        # the ss x ss box average (LANCZOS is 4x slower)


class PacePanel:
    """The pace tile: the number, the slow-motion factor, and the plan of the whole film."""

    def __init__(self, pacing, events, size=(400, 190), ss=2):
        self.p, self.size, self.ss, self.events = pacing, size, ss, events
        self.t, self.pace = pacing.curve(400)
        self.lo, self.hi = float(self.pace.min()), float(self.pace.max())
        self.ev_t = [float(pacing.film_time_at(e["tau"])) for e in events if e["key"] != "end"]

    def _xy(self, tt, pp):
        ss, (W, H) = self.ss, self.size
        x0, x1, y0, y1 = 12 * ss, (W - 12) * ss, 104 * ss, (H - 28) * ss
        l0, l1 = np.log(self.lo), np.log(self.hi)
        return (x0 + tt / self.p.seconds * (x1 - x0), y1 - (np.log(pp) - l0) / (l1 - l0) * (y1 - y0))

    def _static(self):
        """The parts that do not change: the panel, the labels and the plan of the film (drawn once, for
        host speed). The cursor is now drawn over the plan's scale labels, not under them."""
        if getattr(self, "_static_img", None) is None:
            ss, (W, H) = self.ss, self.size
            img = Image.new("RGBA", (W * ss, H * ss), PANEL + (0,))
            d = ImageDraw.Draw(img, "RGBA")
            d.rounded_rectangle([0, 0, W * ss - 1, H * ss - 1], radius=10 * ss, fill=PANEL + (176,))
            d.text((12 * ss, 8 * ss), "PACE", font=font(15 * ss), fill=INK + (255,), anchor="la")
            d.text((140 * ss, 62 * ss), "M / s", font=font(20 * ss), fill=INK + (255,), anchor="ls")
            d.text((12 * ss, 76 * ss), "M of the camera's own time per second of film", font=font(13 * ss), fill=INK2 + (255,), anchor="la")
            # the plan: log pace against film time
            x0, x1, y0, y1 = 12 * ss, (W - 12) * ss, 104 * ss, (H - 28) * ss
            pts = [self._xy(a, b) for a, b in zip(self.t, self.pace)]
            d.polygon(pts + [(x1, y1), (x0, y1)], fill=INK + (28,))
            d.line(pts, fill=INK + (255,), width=int(2 * ss))
            d.line([(x0, y1), (x1, y1)], fill=INK2 + (160,), width=ss)
            for te in self.ev_t:
                xe = self._xy(te, self.lo)[0]
                d.line([(xe, y1), (xe, y1 + 5 * ss)], fill=INK2 + (255,), width=ss)
            d.text((x0 + 2 * ss, y0 + 1 * ss), f"{self.hi:.2f}", font=font(12 * ss), fill=INK2 + (255,), anchor="la")
            d.text((x0 + 2 * ss, y1 - 2 * ss), f"{self.lo:.3f}", font=font(12 * ss), fill=INK2 + (255,), anchor="lb")
            d.text((x0, (H - 6) * ss), "plan of the film: pace against film time (log scale); ticks = region crossings",
                   font=font(11 * ss), fill=INK2 + (255,), anchor="ls")
            self._static_img = img
        return self._static_img.copy()

    def draw(self, t):
        ss, (W, H) = self.ss, self.size
        t = min(t, self.p.seconds)                              # the held last frames show the end of the plan
        img = self._static()
        d = ImageDraw.Draw(img, "RGBA")
        pace = float(self.p.pace_at(t))
        w = pace / self.p.cruise
        d.text((W * ss - 12 * ss, 8 * ss), f"film {t:5.1f} / {self.p.seconds:g} s", font=font(13 * ss), fill=INK2 + (255,), anchor="ra")
        d.text((12 * ss, 28 * ss), f"{pace:.3f}", font=font(46 * ss), fill=INK + (255,), anchor="la")
        tag = (f"FAST  x{w:.1f} faster" if w > 1.2 else "CRUISE" if w > 0.9 else
               f"SLOW MOTION  x{1.0 / w:.0f} slower" if w < 0.5 else f"slowing  x{1.0 / w:.1f} slower")
        d.text((W * ss - 12 * ss, 58 * ss), tag, font=font(15 * ss), fill=INK + (255,), anchor="rs")
        y0, y1 = 104 * ss, (H - 28) * ss
        cx, cy = self._xy(t, pace)
        d.line([(cx, y0), (cx, y1)], fill=INK + (150,), width=ss)
        d.ellipse([cx - 5 * ss, cy - 5 * ss, cx + 5 * ss, cy + 5 * ss], fill=INK + (255,), outline=(0, 0, 0, 255), width=int(1.5 * ss))
        return img.reduce(ss)         # the ss x ss box average (LANCZOS is 4x slower)


class Banners:
    """Captions for the crossings: the title and a line (wrapped to max_w pixels) below it, centered low, fading in
    (0.3 s) and out (0.8 s)."""

    def __init__(self, size, events, texts, pacing, dur=4.0, end_lead=1.5, max_w=None):
        self.W, self.H, self.dur = size[0], size[1], dur
        self.max_w = max_w if max_w is not None else 0.6 * size[0]
        items = []
        for e in events:
            t0 = float(pacing.film_time_at(e["tau"]))
            if e["key"] == "end":
                t0 -= end_lead
            items.append((t0, *texts[e["key"]]))
        self.items = sorted(items)

    def active(self, t):
        """(title, subtitle, alpha) of the banner on screen at film time t, or None."""
        for i in range(len(self.items) - 1, -1, -1):
            t0, title, sub = self.items[i]
            if t >= t0:
                t1 = t0 + self.dur
                if i + 1 < len(self.items):
                    t1 = min(t1, self.items[i + 1][0])
                if t >= t1:
                    return None
                a = smooth((t - t0) / 0.3) * (1 - smooth((t - (t1 - 0.8)) / 0.8))
                return (title, sub, a) if a > 0 else None
        return None

    @staticmethod
    def wrap(draw, text, fnt, max_w):
        """Greedy word wrap of text into lines no wider than max_w pixels (a single long word stays whole)."""
        lines, cur = [], ""
        for word in text.split():
            trial = (cur + " " + word).strip()
            if cur and draw.textlength(trial, font=fnt) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        return lines + [cur] if cur else lines

    def image(self, title, sub):
        """(RGBA image, (x, y) of its top left on the frame) of a banner at full opacity, drawn once per banner
        (for host speed: the fade only scales its alpha)."""
        cache = self.__dict__.setdefault("_cache", {})
        if (title, sub) not in cache:
            ft, fs = font(self.H / 21), font(self.H / 42)
            probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
            lines = self.wrap(probe, sub, fs, self.max_w - 60)
            lh = fs.size * 1.3
            w = max([probe.textlength(title, font=ft)] + [probe.textlength(x, font=fs) for x in lines]) + 60
            box_h = ft.size * 1.35 + lh * len(lines) + 22
            x0, y0 = int(self.W // 2 - w / 2) - 1, int(self.H * 0.735) - 1
            img = Image.new("RGBA", (int(w) + 3, int(box_h) + 3), (0, 0, 0, 0))
            d = ImageDraw.Draw(img, "RGBA")
            cx, top = self.W // 2 - x0, int(self.H * 0.735) - y0
            d.rounded_rectangle([cx - w / 2, top, cx + w / 2, top + box_h], radius=12, fill=PANEL + (170,))
            d.text((cx, top + 12 + ft.size * 0.55), title, font=ft, fill=INK + (255,), anchor="mm")
            for i, x in enumerate(lines):
                d.text((cx, top + 12 + ft.size * 1.2 + lh * (i + 0.5)), x, font=fs, fill=INK + (235,), anchor="mm")
            cache[(title, sub)] = (img, (x0, y0))
        return cache[(title, sub)]

    def draw_on(self, frame, t):
        """Composite the banner on screen at film time t (if any) onto the (H, W, 3) uint8 array frame, in place."""
        item = self.active(t)
        if item is None:
            return
        title, sub, a = item
        img, xy = self.image(title, sub)
        if a < 1.0:
            img = img.copy()
            img.putalpha(img.getchannel("A").point(lambda v: int(round(v * a))))
        paste_over(frame, img, xy)


class Hud:
    """All the parts, with their places on a frame of `size`. The tiles are designed for 1080 lines and scaled with
    the frame height (so that a small test render has the same layout)."""

    def __init__(self, size, a, wl, pacing, events, margin=24, banner_dur=4.0, isco=None, yaw_deg=0.0,
                 disk_label="gas disk", plunging=False):
        self.W, self.H = size
        self.scale = self.H / 1080.0
        self.margin = int(round(margin * self.scale))
        self.map = MeridianMap(a, wl, events, isco=isco, yaw_deg=yaw_deg, disk_label=disk_label)
        self.pace = PacePanel(pacing, events)
        free_right = self.W - self.scale * (self.pace.size[0] + 1.5 * margin)   # the banner stays left of the pace panel
        self.banners = Banners(size, events, banner_texts(a, wl, events, isco, plunging), pacing, dur=banner_dur,
                               max_w=2 * (free_right - self.W / 2))

    def _tile(self, img):
        if self.scale == 1.0:
            return img
        return img.resize((max(1, int(img.width * self.scale)), max(1, int(img.height * self.scale))), Image.LANCZOS)

    def apply(self, frame, t, tau, rear=None):
        """frame (H, W, 3) uint8 -> the same with the HUD; rear: (h, w, 3) uint8 of the rear view or None
        (its size is the caller's choice: about a quarter of the frame)."""
        # For host speed, each tile is composited onto its own part of the frame (paste_over);
        # the banners are drawn once and faded.
        m = self.margin
        out = np.array(frame, dtype=np.uint8, copy=True)
        tile = self._tile(self.map.draw(tau))
        paste_over(out, tile, (self.W - tile.width - m, m))
        tile = self._tile(self.pace.draw(t))
        paste_over(out, tile, (self.W - tile.width - m, self.H - tile.height - m))
        if rear is not None:
            r = Image.fromarray(rear).convert("RGBA")
            rw, rh = r.size
            box = Image.new("RGBA", (rw + 4, rh + 4), INK + (200,))
            box.alpha_composite(r, (2, 2))
            d = ImageDraw.Draw(box, "RGBA")
            strip = max(16, int(22 * self.scale))
            d.rectangle([2, rh - strip, rw + 1, rh + 1], fill=(0, 0, 0, 150))
            d.text((8, rh - strip // 2), "REAR VIEW", font=font(max(11, 15 * self.scale)), fill=INK + (255,), anchor="lm")
            paste_over(out, box, (m, m))
        self.banners.draw_on(out, t)
        return out
