"""Propose a missed charged section from a timed finite-track footprint."""

import numpy as np

from ..bridge_soft_mesh.source import trajectory


def arc(path, left, right):
    """Reparameterize the same physical trajectory between two arclength fractions."""
    length = path[9] * path[10]
    span = (right - left) * length
    remaining = path[9] - left * length
    if not 0.008 <= span <= remaining:
        return None
    points, tangents, _, _ = trajectory(path, np.array([left, right]))
    axis = tangents[0]
    change = tangents[1] - (axis @ tangents[1]) * axis
    sine = np.linalg.norm(change)
    turn = change * (np.arctan2(sine, axis @ tangents[1]) / max(sine, 1e-12))
    return np.r_[points[0] / 1000.0, axis, turn, remaining, span / remaining, path[11]]
