"""Evaluate the charged-track SIMD kernel through a compiled array bridge."""

import ctypes
from functools import lru_cache

import numpy as np
from numba import njit

from ..cap_lookup.integration import integrate as scalar
from ..cap_lookup.lookup import COEFFICIENTS, COUNT, LOW, STEP
from ..detector.wctering.receiver.build import load_library


@lru_cache(maxsize=1)
def kernel():
    library = load_library(("charge_derivatives.c",), vector_math=True)
    if library is None:
        return None
    size, pointer = ctypes.c_size_t, ctypes.c_void_p
    prototype = ctypes.CFUNCTYPE(
        None,
        size,
        size,
        *([pointer] * 12),
        size,
        ctypes.c_double,
        ctypes.c_double,
        pointer,
        pointer,
    )
    return prototype(("charged_jacobian", library))


@njit(cache=True)
def evaluate(function, pos, norm, x, nodes, weights, points, axes, dp, du, emission, edges, table):
    value = np.empty(len(pos))
    jac = np.empty((len(pos), 12))
    function(
        len(pos),
        len(nodes),
        pos.ctypes,
        norm.ctypes,
        x.ctypes,
        nodes.ctypes,
        weights.ctypes,
        points.ctypes,
        axes.ctypes,
        dp.ctypes,
        du.ctypes,
        emission.ctypes,
        edges.ctypes,
        table.ctypes,
        COUNT,
        LOW,
        STEP,
        value.ctypes,
        jac.ctypes,
    )
    return value, jac


def integrate(positions, normals, x, nodes, weights, path, emission):
    fn = kernel()
    if fn is None:
        return scalar(positions, normals, x, nodes, weights, path, emission)
    widths = 12.0 * np.sqrt(emission[:, 6])
    edges = np.column_stack(
        [
            np.cos(np.minimum(np.pi, emission[:, 0] + widths)),
            np.cos(np.maximum(0.0, emission[:, 0] - widths)),
        ]
    )
    arrays = (positions, normals, x, nodes, weights, *path, emission)
    return evaluate(
        fn, *(np.ascontiguousarray(a, dtype=np.float64) for a in arrays), edges, COEFFICIENTS
    )


# Other integration backends can continue using individual calls for each panel.
from .charged_subintervals import subintervals

integrate.subintervals = subintervals
