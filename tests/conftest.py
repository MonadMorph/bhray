"""Test options. `uv run pytest` skips the tests marked @pytest.mark.slow (each takes
a second or more on 8 cores: the camera's fall to the ring singularity, the film's
events, the interior camera); `uv run pytest --slow` runs them too."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="also run the tests marked slow (about 55 s more on 8 cores)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow; run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
