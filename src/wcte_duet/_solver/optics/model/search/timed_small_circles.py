"""Seed short light cones from three independent, time-compatible PMTs."""

import numpy as np


def circles(rays, indices):
    """Find the small circle through each triplet of rays from one vertex."""
    r = rays[indices]
    cross = np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0])
    area = np.linalg.norm(cross, axis=1)
    axis = cross / np.maximum(area[:, None], 1e-20)
    dot = np.einsum("ij,ij->i", axis, r[:, 0])
    axis *= np.where(dot < 0.0, -1.0, 1.0)[:, None]
    angle = np.arccos(np.clip(abs(dot), 0.0, 1.0))
    return axis, angle, area


def sample_axes(rays, weights, modules, random):
    """Favor excess prompt charge while keeping separate module footprints."""
    if np.count_nonzero(weights > 0.05 * weights.max()) < 12 or weights.sum() < 9.0:
        return np.empty((0, 3)), np.empty(0)
    module = np.bincount(modules, weights=weights)
    weight = weights / np.sqrt(np.maximum(module[modules], 0.5))
    triples = random.choice(len(weights), size=(512, 3), p=weight / weight.sum())
    separate = np.all(np.diff(np.sort(modules[triples], axis=1), axis=1) != 0, axis=1)
    axis, angle, area = circles(rays, triples[separate])
    keep = (area > 0.035) & (angle >= np.deg2rad(16.0)) & (angle <= np.deg2rad(42.4))
    return axis[keep], angle[keep]
