"""Compare light within a multi-PMT module, allowing its total brightness to vary."""

import numpy as np


def conditional(active, indices, charges, means):
    """Charge-weighted log score after profiling one intensity per module.

    The Poisson conditional model removes the unknown module brightness.
    All active receivers in each module remain in the normalization, so
    lighting a nominally unhit PMT still changes the score. The cap is a
    robust weight for analogue pulses and makes this a composite score.
    """
    modules = active // 100
    grouping = np.unique(modules, return_inverse=True)[1]
    mass = np.bincount(grouping, weights=means)
    group = grouping[indices]
    fraction = means[indices] / np.maximum(mass[group], 1e-300)
    w = np.minimum(charges, 2.0)
    score = w * np.log(np.maximum(fraction, 1e-300))
    return np.bincount(group, weights=score, minlength=len(mass))
