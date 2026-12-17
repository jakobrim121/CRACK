"""Evaluate a candidate light distribution before fitting its derivatives."""

import numpy as np
from numba import njit
from functools import lru_cache
import ctypes
from ....cap_lookup.lookup import COEFFICIENTS, COUNT, LOW, STEP
from .build import load_library


@lru_cache(maxsize=1)
def native_kernel():
    lib = load_library(("seed_values.c",), vector_math=False)
    if lib is None or not hasattr(lib, "seed_values"):
        return None
    size = ctypes.c_size_t
    ptr = ctypes.c_void_p
    fn = ctypes.CFUNCTYPE(
        ctypes.c_int, size, size, *([ptr] * 7), size, ctypes.c_double, ctypes.c_double, ptr
    )
    return fn(("seed_values", lib))


@njit(cache=True)
def native_values(fn, positions, normals, points, axes, emission, weights, table):
    out = np.empty(len(positions))
    code = fn(
        len(positions),
        len(points),
        positions.ctypes,
        normals.ctypes,
        points.ctypes,
        axes.ctypes,
        emission.ctypes,
        weights.ctypes,
        table.ctypes,
        COUNT,
        LOW,
        STEP,
        out.ctypes,
    )
    return code, out


def accelerated(positions, normals, x, us, weights, path, emission):
    fn = native_kernel()
    if fn is not None:
        arrays = (positions, normals, path[0], path[1], emission, weights)
        code, value = native_values(
            fn, *(np.ascontiguousarray(a, dtype=np.float64) for a in arrays), COEFFICIENTS
        )
        if code == 0:
            return value
    from .....reviews.value_only_receiver import kernel

    return kernel(positions, normals, x, us, weights, path, emission)


def initialized_values(positions, normals, x, us, weights, path, emission):
    from .....reviews.value_only_receiver import kernel
    from .build import verified_math_library

    # Initialize the release dispatcher on the actual calibration and signature.
    # Its compiled dependencies are shared by subsequent reconstruction stages.
    if not kernel.signatures or not verified_math_library():
        return kernel(positions, normals, x, us, weights, path, emission)
    return accelerated(positions, normals, x, us, weights, path, emission)
