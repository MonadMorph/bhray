"""Which array library an array belongs to: NumPy on the host, CuPy on the GPU."""

import numpy as np


def array_module(*arrays):
    """numpy, or cupy if any of the arrays is a CuPy array (CuPy need not be installed)."""
    try:
        import cupy
    except ImportError:
        return np
    return cupy.get_array_module(*arrays)
