"""Tests of video.py: the fades go to black at both ends, the title card and the caption appear when they should,
and ffmpeg gets a valid file."""

import shutil
import subprocess

import numpy as np
import pytest

from bhray import video


def frame(value=120, size=(160, 90)):
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def test_smoothstep():
    assert video.smooth(-1) == 0 and video.smooth(2) == 1 and video.smooth(0.5) == pytest.approx(0.5)
    assert video.smooth(0.25) == pytest.approx(3 * 0.0625 - 2 * 0.015625)


def test_fades_to_black_at_both_ends_and_is_unchanged_in_between():
    ov = video.Overlay((160, 90), duration=20.0, title="t", subtitle="s")
    assert ov.apply(frame(), 0.0).max() == 0                      # black at the start
    assert ov.apply(frame(), 20.0).max() == 0                     # and at the end
    mid = ov.apply(frame(), 10.0)                                 # no title, no caption (none given)
    assert np.array_equal(mid, frame())
    half = ov.apply(frame(), 0.4)                                 # fading in: darker than the frame, not black
    assert 0 < half.mean() < 120


def test_title_card_and_caption_appear_in_their_windows():
    ov = video.Overlay((320, 180), duration=30.0, title="bhray", subtitle="sub", title_span=(0.5, 4.5), caption_from=4.5)
    base = frame(60, (320, 180))
    assert not np.array_equal(ov.apply(base, 2.5), base)          # title card at the middle of its window
    assert np.array_equal(ov.apply(base, 15.0), base)             # nothing before a caption is given
    with_caption = ov.apply(base, 15.0, "SECTION", ["line one", "line two"])
    changed = (with_caption != base).any(axis=2)
    assert changed.any()
    ys, xs = np.nonzero(changed)
    assert ys.min() > 180 * 0.6 and xs.max() < 320 * 0.8          # the caption sits in the lower left
    assert np.array_equal(ov.apply(base, 4.0, "SECTION", ["x"]), ov.apply(base, 4.0))       # before caption_from: not drawn


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_encoder_writes_a_valid_h264_file(tmp_path):
    path = tmp_path / "t.mp4"
    enc = video.open_encoder(path, (64, 36), 10)
    for k in range(12):
        enc.stdin.write(frame(20 * k, (64, 36)).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,nb_frames,pix_fmt,color_space",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    assert info.startswith("h264,64,36,yuv420p") and "bt709" in info and info.endswith(",12")
