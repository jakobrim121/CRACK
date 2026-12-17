"""Refit the geometry of an independent prompt source in unexplained light."""

import numpy as np

from ..detector.wctering.receiver.angular_panels import finite_integrate
from ..detector.wctering.receiver.finite_source import quadrature


def optical_shape(model, path, order):
    """Normalize the optical response over hit and unhit PMTs."""
    shape, derivative, _ = finite_integrate(model.pos, model.normals, path, *quadrature(order))
    total = shape.sum()
    if total <= 1e-250:
        return np.zeros_like(shape), np.zeros_like(derivative)
    normalized = shape / total
    return normalized, (derivative - normalized[:, None] * derivative.sum(0)) / total
