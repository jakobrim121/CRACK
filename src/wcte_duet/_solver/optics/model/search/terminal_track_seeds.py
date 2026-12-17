"""Search for a charged daughter after removing a possibly overfit track end."""

import numpy as np

from .charge_starts import weighted_quantile
from .junction_residual_seeds import OPENINGS
from ..detector.wctering.seeding.coherent_timing import C, N_GROUP, N_PHASE
from ...counting import track_counting


def ridge_peaks(strength, axes, delta, time, birth, charge, excess, limit, spans):
    """Keep distinct directions and infer a finite span from prompt hits."""
    found = []
    for flat in np.argsort(strength.ravel())[::-1]:
        j, k = np.unravel_index(flat, strength.shape)
        support, axis, opening = strength[j, k], axes[j], OPENINGS[k]
        if support < track_counting.get().scaled_support(12.0):
            break
        if any(axis @ prior > 0.972 for prior in found):
            continue
        along = delta @ axis
        radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
        sine, cosine = np.sin(opening), np.cos(opening)
        emission = along - radial * cosine / sine
        expected = (N_PHASE * cosine * emission + N_GROUP * radial / sine) / C
        use = (emission >= -95.0) & (emission <= limit)
        weight = (
            charge
            * np.maximum(excess, 0.0)
            * use
            * np.exp(-0.5 * ((time - birth - expected) / 2.0) ** 2)
        )
        found.append(axis)
        if weight.sum() >= 15.0:
            extent = weighted_quantile(emission, weight, [0.80])[0] / 1000.0 + 0.035
            yield support, axis, opening, np.clip(extent, *spans)
        if len(found) == 2:
            break
