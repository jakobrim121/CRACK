"""Compare two counted legs with one track plus a short charged recoil."""

import numpy as np

from ..delta_coupled.analytic_knockon import render as knockon
from ..bridge_soft_mesh.source import raw


def render(model, p, mass, order, *, core_gradient=False):
    """Use the calibrated light of the arc, including its uncounted tail."""
    length = 1000.0 * p[9] * p[10]
    parts, derivative = raw(model.pos, model.normals, p, order, False, mass)
    delta, d_delta = knockon(model.pos, model.normals, p, mass, order)
    dr = np.zeros(len(p))
    dr[9:11] = 1000.0 * p[[10, 9]]
    summed = parts.sum(0)
    core = length * parts[0]
    light = length * summed + delta
    gradient = length * derivative.sum(0) + summed[:, None] * dr + d_delta
    if core_gradient:
        return core, light, gradient, length * derivative[0] + parts[0, :, None] * dr
    return core, light, gradient
