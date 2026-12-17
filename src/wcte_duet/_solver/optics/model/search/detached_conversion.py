"""Find possible origins of light left over from the primary fit."""

import numpy as np
from .four_hit_vertices import intersections
from .residual_timing_vertices import refine as refine_vertices
from ..detector.wctering.seeding.coherent_timing import C, N_GROUP


def residual_vertices(event, fraction, count=4):
    """Triangulate the residual pulse without using the trigger's origin time."""
    pos = event.pmt_positions_mm / 1000.0
    t = event.times_ns - np.median(event.times_ns)
    weight = np.minimum(event.charges_pe, 2.0) * fraction
    groups = np.unique(event.pmt_ids // 100, return_inverse=True)[1]
    module_charge = np.bincount(groups, weights=weight)
    balanced = weight / np.sqrt(np.maximum(module_charge[groups], 0.5))
    if (module_charge >= 1.0).sum() < 4:
        return []
    draws = np.random.default_rng(271828).choice(
        len(t), size=(1024, 4), p=balanced / balanced.sum()
    )
    distinct = np.all(np.diff(np.sort(groups[draws], axis=1), axis=1) != 0, axis=1)
    travel = 1000.0 * N_GROUP / C
    points, birth = intersections(pos, t / travel, draws[distinct])
    if not len(points):
        return []
    flight = np.linalg.norm(points[:, None] - pos, axis=2) * travel
    residual = t - flight - travel * birth[:, None]
    gain = (
        np.exp(-0.5 * (residual / 1.4) ** 2) - 0.35 * np.exp(-0.5 * (residual / 3.6) ** 2)
    ) @ weight
    modes = []
    for j in np.argsort(-gain, kind="stable"):
        if gain[j] < 7.0:
            break
        if all(np.linalg.norm(points[j] - p) > 0.16 for p in modes):
            modes.append(points[j])
        if len(modes) == 2 * count:
            break
    return refine_vertices(modes, pos, t, weight, maximum=count)
