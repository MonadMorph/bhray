"""Captions, title card, fades and the H.264 encoder of the film scripts (scripts/render_*.py)."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def smooth(x):
    """Smoothstep: 0 below 0, 1 above 1, 3x^2 - 2x^3 between."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def open_encoder(path, size, fps, crf=16):
    """An ffmpeg process that takes raw RGB frames (bytes) on its stdin and writes an H.264 file
    (yuv420p, BT.709 tagged, CRF 16, preset slow); close stdin and wait() when done."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# For host speed: composite a mostly transparent layer onto a frame
# only where it has content (its bounding box). The full-frame RGB -> RGBA -> RGB conversion and alpha composite cost about 18 ms per
# 1080p frame each time; the HUD and the caption cover a few percent of it. The result is the same, pixel for pixel
# (alpha compositing is per pixel, and a fully transparent pixel leaves the frame unchanged: tests/test_hud.py).
def composite_over(frame, layer):
    """frame (H, W, 3) uint8 array, layer an RGBA PIL image of the same size -> a new (H, W, 3) uint8 array, as
    np.asarray(Image.alpha_composite(Image.fromarray(frame).convert("RGBA"), layer).convert("RGB")), composited
    only inside the bounding box of the layer's visible pixels."""
    out = np.array(frame, dtype=np.uint8, copy=True)
    box = layer.getchannel("A").getbbox()
    if box is not None:
        paste_over(out, layer.crop(box), box[:2])
    return out


def paste_over(out, tile, xy):
    """Alpha-composite the RGBA PIL image tile onto the (H, W, 3) uint8 array out at xy (top left), in place;
    the part outside the frame is dropped."""
    x, y = xy
    H, W = out.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + tile.width, W), min(y + tile.height, H)
    if x1 <= x0 or y1 <= y0:
        return
    t = tile.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    dst = Image.fromarray(out[y0:y1, x0:x1]).convert("RGBA")
    out[y0:y1, x0:x1] = np.asarray(Image.alpha_composite(dst, t).convert("RGB"))


class Overlay:
    """Title card, caption and fades, drawn on finished frames on the host.

    title card: `title` and `subtitle` fade in and out between title_span = (start, end) seconds
    (times are multiplied by time_scale, to follow a film whose length was changed); the caption
    (a section name and lines of text, bottom left) fades in at caption_from; the film fades in from
    black at the start and out to black at the end."""

    def __init__(self, size, duration, title="bhray", subtitle="", time_scale=1.0, title_span=(0.5, 4.5),
                 caption_from=4.5):
        self.W, self.H = size
        self.duration, self.scale = duration, time_scale
        self.title_span, self.caption_from = title_span, caption_from
        self.title, self.subtitle = title, subtitle
        self.small = ImageFont.load_default(size=max(14, self.H // 44))
        self.big = ImageFont.load_default(size=self.H // 9)
        self.sub = ImageFont.load_default(size=self.H // 28)

    @staticmethod
    def _text(draw, xy, s, font, alpha, anchor="la"):
        draw.text(xy, s, font=font, fill=(255, 255, 255, int(255 * alpha)), anchor=anchor,
                  stroke_width=2, stroke_fill=(0, 0, 0, int(200 * alpha)))

    def apply(self, frame, t, section="", lines=()):
        """frame (H, W, 3) uint8 at film time t (seconds) -> the same with the overlay; section: bold-ish
        first caption line; lines: more caption lines."""
        k = self.scale
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        t0, t1 = self.title_span
        ta = smooth((t - t0 * k) / k) * (1 - smooth((t - (t1 - 1.0) * k) / k))
        if ta > 0:
            self._text(d, (self.W // 2, self.H // 2 - self.H // 18), self.title, self.big, ta, anchor="mm")
            self._text(d, (self.W // 2, self.H // 2 + self.H // 12), self.subtitle, self.sub, ta, anchor="mm")
        ca = smooth((t - self.caption_from * k) / k) * 0.9
        if ca > 0 and (section or lines):
            x, y = self.H // 28, self.H - self.H // 11 - int(self.small.size * 1.35) * max(len(lines) - 1, 0)
            self._text(d, (x, y), section, self.small, ca)
            for i, line in enumerate(lines):
                self._text(d, (x, y + int(self.small.size * 1.35) * (i + 1)), line, self.small, ca * 0.8)
        out = composite_over(frame, layer)
        fade = smooth(t / (0.8 * k)) * smooth((self.duration - t) / (1.5 * k))
        return out if fade >= 1 else (out * fade).astype(np.uint8)
