"""Tests of hud.py: the captions appear and fade at the right film times, the map draws what it should where it
should (checked at pixels computed from the plot's own transformation), and the pace panel shows the pace."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from bhray import hud, kerr, pacing, regions
from bhray import trajectory as T

A = 0.9


@pytest.fixture(scope="module")
def spiral():
    wl = T.Worldline(A, 8.0, 80.0, p_max=1e3, v_phi=0.1, v_theta=-0.15)
    ev = regions.events(wl, A)
    return wl, ev, pacing.Pacing(wl, A, "ramps", 90.0, n=4000)


@pytest.mark.slow
def test_every_event_has_a_caption_and_the_end_depends_on_how_the_film_ends(spiral):
    wl, ev, _ = spiral
    texts = hud.banner_texts(A, wl, ev)
    assert {e["key"] for e in ev} <= set(texts)
    assert texts["end"][0] == "TURNING POINT"
    branch = T.Worldline(A, 8.0, 80.0, v_phi=0.2, p_max=1e3)
    assert hud.banner_texts(A, branch, regions.events(branch, A))["end"][0] == "END OF THE INGOING CHART"
    fast = T.Worldline(A, 8.0, 80.0, v_phi=0.3, p_max=1e3)
    assert hud.banner_texts(A, fast, regions.events(fast, A))["end"][0] == "PERIAPSIS"
    for title, sub in texts.values():          # the default font has no non-ASCII glyphs
        assert title.isascii() and sub.isascii()


def test_banner_timing(spiral):
    wl, ev, pc = spiral
    b = hud.Banners((1920, 1080), ev, hud.banner_texts(A, wl, ev), pc, dur=4.0)
    starts = [t for t, _, _ in b.items]
    assert starts == sorted(starts)
    assert b.active(starts[0] - 0.5) is None and b.active(0.0) is None
    t0 = starts[0]
    assert b.active(t0 + 0.01)[2] < 0.1                       # fading in
    assert b.active(t0 + 1.0)[2] == pytest.approx(1.0)        # fully on
    assert b.active(t0 + 1.0)[0] == "PHOTON REGION"
    assert b.active(t0 + 3.9)[2] < 0.1                        # fading out
    nxt = starts[1]
    assert b.active(min(t0 + 4.0, nxt) + 0.01) is None or b.active(nxt + 1.0)[0] != "PHOTON REGION"
    end_item = b.items[-1]
    assert end_item[0] == pytest.approx(float(pc.film_time_at(ev[-1]["tau"])) - 1.5)   # the end caption leads the end by 1.5 s


def test_banner_wrapping_keeps_the_lines_inside_the_width():
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    fnt = hud.font(26)
    text = "the point of no return; nothing local marks it. Black: light our ingoing coordinates cannot follow"
    lines = hud.Banners.wrap(d, text, fnt, 600)
    assert len(lines) >= 2 and " ".join(lines) == text
    assert all(d.textlength(x, font=fnt) <= 600 for x in lines)


def test_map_marks_the_regions_where_they_are(spiral):
    wl, ev, _ = spiral
    m = hud.MeridianMap(A, wl, ev)
    tile = np.asarray(m.draw(0.0))
    assert tile.shape == (500, 400, 4)

    def px(rho, z):
        x, y = m.pixel(0.0, rho, z)
        return tile[int(round(y)), int(round(x))]

    inside_horizon = px(0.5, 0.0)
    assert inside_horizon[:3].max() < 25 and inside_horizon[3] == 255           # black fill inside r_+ (the inner horizon dashes aside)
    photon = px(3.0, 0.3)                                                       # inside the photon region, off the equator line
    assert photon[1] > photon[0] + 15 and photon[1] > 25                        # aqua tint: green over red
    outside = px(5.5, 3.0)
    assert outside[:3].max() < 60                                               # plot background
    gas = px(6.5, 0.0)
    assert gas[0] > 180 and gas[2] < 120                                        # orange gas disk beyond the ISCO
    nothing = px(1.0, 0.0)                                                      # on the equator inside the ISCO: no gas line
    assert not (nothing[0] > 180 and nothing[2] < 120)


def test_map_zooms_with_the_camera(spiral):
    wl, ev, _ = spiral
    m = hud.MeridianMap(A, wl, ev)
    assert m.span(0.0) == pytest.approx(9.5)
    assert m.span(wl.tau_end) == pytest.approx(6.0)
    assert 6.0 <= m.span(0.5 * wl.tau_end) <= 9.5
    x0, y0 = m.pixel(0.0, 0.0, 0.0)
    x1, y1 = m.pixel(wl.tau_end, 0.0, 0.0)
    assert x0 == pytest.approx(x1) and y0 == pytest.approx(y1)                  # the axis and the equator do not move


def test_map_camera_marker_is_at_the_camera(spiral):
    wl, ev, _ = spiral
    m = hud.MeridianMap(A, wl, ev)
    tau = 0.6 * wl.tau_end
    tile = np.asarray(m.draw(tau))
    pos = wl.state(tau)[1:4]
    x, y = m.pixel(tau, float(np.hypot(pos[0], pos[1])), float(pos[2]))
    patch = tile[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3]
    assert patch[..., :3].min() > 200                                           # the white dot of the camera


def test_pace_panel_shows_the_pace_and_the_end_of_the_plan(spiral):
    _, ev, pc = spiral
    panel = hud.PacePanel(pc, ev)
    a, b = np.asarray(panel.draw(10.0)), np.asarray(panel.draw(75.0))
    assert a.shape == b.shape == (190, 400, 4) and not np.array_equal(a, b)
    assert np.array_equal(np.asarray(panel.draw(90.0)), np.asarray(panel.draw(95.0)))   # held frames show the end


def test_hud_leaves_the_rest_of_the_frame_alone_and_scales_with_the_frame(spiral):
    wl, ev, pc = spiral
    for size in ((1920, 1080), (960, 540)):
        h = hud.Hud(size, A, wl, pc, ev)
        frame = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
        out = h.apply(frame, 1.0, float(pc.tau_at(1.0)), rear=np.zeros((size[1] // 4, size[0] // 4, 3), dtype=np.uint8))
        assert out.shape == frame.shape and out.dtype == np.uint8
        cy, cx = size[1] // 2, size[0] // 2
        assert np.array_equal(out[cy - 5:cy + 5, cx - 5:cx + 5], frame[cy - 5:cy + 5, cx - 5:cx + 5])   # the middle is untouched
        assert not np.array_equal(out[: size[1] // 4, -size[0] // 5:], frame[: size[1] // 4, -size[0] // 5:])  # map at the top right
        assert not np.array_equal(out[-size[1] // 8:, -size[0] // 5:], frame[-size[1] // 8:, -size[0] // 5:])  # pace at the bottom right
        assert not np.array_equal(out[: size[1] // 5, : size[0] // 5], frame[: size[1] // 5, : size[0] // 5])  # rear view at the top left


# The facing arrow and the retrograde disk's ISCO on the map.
@pytest.mark.slow
def test_facing_arrow_points_at_the_hole_at_the_release_of_a_zamo():
    """At release the forward axis is -pos made orthogonal to the ZAMO's u, whose spatial part is a pure rotation
    about z: the in-plane part of forward is exactly -(rho, z), and nothing of it is lost (fraction 1 up to the
    small phi component that the orthogonalization adds)."""
    wl = T.Worldline(A, 8.0, 80.0, p_max=1e3)
    m = hud.MeridianMap(A, wl, regions.events(wl, A))
    (d_rho, d_z), frac = m.facing(0.0)
    pos = wl.state(0.0)[1:4]
    want = -np.array([np.hypot(pos[0], pos[1]), pos[2]])
    np.testing.assert_allclose([d_rho, d_z], want / np.linalg.norm(want), atol=1e-9)
    assert 0.98 < frac <= 1.0
    # the arrow is drawn: ink pixels between the camera dot and the tip, toward the hole (to the left)
    tile = np.asarray(m.draw(0.0))
    x, y = m.pixel(0.0, *(-want))
    ux, uy = d_rho, -d_z
    px, py = int(round(x + ux * 24)), int(round(y + uy * 24))                    # 24 px along the arrow (tip at 34 px)
    assert tile[py - 1:py + 2, px - 1:px + 2, :3].max() > 200
    # turned by 90 degrees (--yaw 90) the camera looks along phi: the arrow shrinks
    m90 = hud.MeridianMap(A, wl, regions.events(wl, A), yaw_deg=90.0)
    assert m90.facing(0.0)[1] < 0.2


@pytest.mark.slow
def test_retrograde_isco_on_the_map_and_in_the_events():
    isco = kerr.r_isco(-A)
    near = T.Worldline(A, 8.0, 80.0, p_max=1e3)                                  # starts inside the retrograde ISCO
    assert "isco" not in [e["key"] for e in regions.events(near, A, isco=isco)]   # no crossing at tau = 0
    far = T.Worldline(A, 12.0, 80.0, p_max=1e3)
    ev = regions.events(far, A, isco=isco)
    e = [x for x in ev if x["key"] == "isco"][0]
    assert e["tau"] > 0 and e["r"] == pytest.approx(isco, abs=0.02)
    m = hud.MeridianMap(A, far, ev, isco=isco, disk_label="gas disk (retrograde)")
    assert m.curves["isco"][0] == pytest.approx(np.sqrt(isco**2 + A * A))
    assert m.span(0.0) > 12.0                                                     # the start at 12 M is on the map
    assert hud.banner_texts(A, far, ev, isco)["isco"][0] == f"ISCO  r = {isco:.2f} M"
    assert hud.banner_texts(A, far, ev, isco)["isco"][1].endswith("the gas disk ends here")
    assert hud.banner_texts(A, far, ev, isco, plunging=True)["isco"][1].endswith("the gas falls in")   # --plunge
    knots = pacing.ramp_knots(A, isco)
    assert any(abs(r - isco) < 1e-12 for r, _ in knots) and knots[-1][0] > isco  # cruise beyond the ISCO
    assert pacing.ramp_knots(A) == pacing.ramp_knots(A, kerr.r_isco(A))           # prograde unchanged


# The sparse compositing (video.composite_over) gives the frame of the full-frame composite
def test_sparse_composite_is_the_full_composite(spiral, monkeypatch):
    from bhray import video
    from bhray.video import Overlay, composite_over
    wl, ev, pc = spiral
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    rear = rng.integers(0, 256, (270, 480, 3), dtype=np.uint8)
    h = hud.Hud((1920, 1080), A, wl, pc, ev)
    ov = Overlay((1920, 1080), 91.5, "bhray", "subtitle")
    for t in (1.0, 2.5, 30.0, float(pc.film_time_at(ev[2]["tau"])) + 1.0, 89.0):   # title card, banner, plain, fade
        tau = float(pc.tau_at(t))
        layer = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
        ImageDraw.Draw(layer).ellipse([100, 100, 900, 700], fill=(200, 50, 20, 97))
        ImageDraw.Draw(layer).rectangle([1900, 1070, 1919, 1079], fill=(5, 250, 5, 255))   # the last, partial blocks
        full = np.asarray(Image.alpha_composite(Image.fromarray(frame).convert("RGBA"), layer).convert("RGB"))
        assert np.array_equal(composite_over(frame, layer), full)
        out = ov.apply(h.apply(frame, t, tau, rear), t, "section", ["a line", "another"])
        with monkeypatch.context() as m:                # the caption the old way: the whole frame composited
            def whole(f, la):
                return np.asarray(Image.alpha_composite(Image.fromarray(f).convert("RGBA"), la).convert("RGB"))
            m.setattr(video, "composite_over", whole)
            old = ov.apply(h.apply(frame, t, tau, rear), t, "section", ["a line", "another"])
        assert np.array_equal(out, old)
