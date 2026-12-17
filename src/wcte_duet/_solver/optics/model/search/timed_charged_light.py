"""Compare visible cores with calibrated unresolved short charged sources."""

import numpy as np

from numba import njit
from ..detector.wctering.receiver.point_source import T, cap


@njit(cache=True)
def projected_aperture(incidence):
    """Evaluate the same cap exposure as the charge integral."""
    result = np.empty_like(incidence)
    for i in range(incidence.shape[0]):
        for j in range(incidence.shape[1]):
            mu = incidence[i, j]
            result[i, j] = cap(mu)[0] if abs(mu) < T else max(mu, 0.0)
    return result
