"""Tests of the SIMT-efficiency prediction in bench.py."""

import numpy as np
import pytest

from bhray.bench import simt_efficiency


@pytest.mark.parametrize("layout", ["rows", "tiles"])
def test_uniform_work_is_fully_efficient(layout):
    assert simt_efficiency(np.full((8, 64), 100), layout) == pytest.approx(1.0)


def test_one_slow_ray_per_warp():
    # In every warp one ray takes 1000 steps and 31 take 100.
    steps = np.full((4, 64), 100)
    steps[:, ::32] = 1000
    eff = simt_efficiency(steps, "rows")
    assert eff == pytest.approx((1000 + 31 * 100) / (32 * 1000))


def test_tiles_group_2d_neighbors():
    # A slow 8x4 block is exactly one tile, but spans 4 row-warps.
    steps = np.full((8, 64), 100)
    steps[0:4, 0:8] = 1000
    assert simt_efficiency(steps, "tiles") == pytest.approx(1.0)
    assert simt_efficiency(steps, "rows") < 1.0
