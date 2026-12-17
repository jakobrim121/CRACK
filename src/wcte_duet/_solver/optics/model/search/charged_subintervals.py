"""Integrate core, tail and moving boundary with one evaluation of the charged trajectory."""

import ctypes
from functools import lru_cache
import numpy as np
from numba import njit
from ..cap_lookup.lookup import COEFFICIENTS, COUNT, LOW, STEP
from ..detector.wctering.receiver.build import load_library


@lru_cache(maxsize=1)
def kernel():
    library = load_library(("charge_derivatives.c",), vector_math=True)
    if library is None:
        return None
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    prototype = ctypes.CFUNCTYPE(
        None,
        size,
        size,
        size,
        size,
        *([ptr] * 12),
        size,
        ctypes.c_double,
        ctypes.c_double,
        ptr,
        ptr,
        ptr,
    )
    return prototype(("charged_subintervals", library))


@njit(cache=True)
def nodes_and_weights(bounds, cut, base, weights, boundary):
    n = (len(bounds) - 1) * len(base)
    result = np.empty(n + int(boundary))
    scaled = np.empty_like(result)
    for j in range(len(bounds) - 1):
        width = bounds[j + 1] - bounds[j]
        for k in range(len(base)):
            result[j * len(base) + k] = bounds[j] + width * base[k]
            scaled[j * len(base) + k] = width * weights[k]
    if boundary:
        result[n] = cut
        scaled[n] = 1.0
    return result, scaled, len(base) * np.searchsorted(bounds, cut), n


@njit(cache=True)
def call(
    function,
    pos,
    norm,
    x,
    nodes,
    weights,
    points,
    axes,
    dp,
    du,
    emission,
    edges,
    table,
    ncore,
    nregular,
):
    values = np.empty((2, len(pos)))
    jac = np.empty((2, len(pos), 12))
    boundary = np.empty(len(pos))
    function(
        len(pos),
        ncore,
        nregular - ncore,
        len(nodes) - nregular,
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
        values.ctypes,
        jac.ctypes,
        boundary.ctypes,
    )
    return values, jac, boundary


def subintervals(positions, normals, x, m, cut, dc, base, weights, bounds, bridge):
    from ..bridge_soft_mesh import source

    fn = kernel()
    if fn is None:
        return None
    moving = 0.0 < cut < 1.0
    u, w, na, n = nodes_and_weights(bounds, cut, base, weights, moving)
    path = source.trajectory(x, u)
    emission = source.states(
        x,
        u,
        m["distance"],
        m["energy_at"].c,
        m["scatter_at"].c,
        *source.angular_rule(),
        bridge,
        m["mass"],
        m["index"],
        *source.moment_table(),
        m["margin_mm"],
    )
    widths = 12.0 * np.sqrt(emission[:, 6])
    edges = np.column_stack(
        [
            np.cos(np.minimum(np.pi, emission[:, 0] + widths)),
            np.cos(np.maximum(0.0, emission[:, 0] - widths)),
        ]
    )
    arrays = (positions, normals, x, u, w, *path, emission)
    values, jac, boundary = call(
        fn, *(np.ascontiguousarray(a, dtype=np.float64) for a in arrays), edges, COEFFICIENTS, na, n
    )
    # Retain the dense original reference for faint nonempty intervals.
    for j, lo, hi in ((0, 0, na), (1, na, n), (2, n, len(u))):
        if hi == lo:
            continue
        target = values[j] if j < 2 else boundary
        if target.sum() < 1.0e-250:
            local = tuple(a[lo:hi] for a in path)
            v, d = source.integrate_reference(
                positions, normals, x, u[lo:hi], w[lo:hi], local, emission[lo:hi]
            )
            target[:] = v
            if j < 2:
                jac[j] = d
    if moving:
        shift = boundary[:, None] * dc
        jac[0] += shift
        jac[1] -= shift
    return values, jac
