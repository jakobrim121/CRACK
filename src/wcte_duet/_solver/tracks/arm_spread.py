"""Share unassigned light among eligible groups while keeping the incident fractions fixed."""

import numpy as np


def grow(F, b, cols, p):
    H = F.copy()
    y = np.maximum(0.0, F[:, 0, None]) * p / np.maximum(1.0, p.sum(1))[:, None]
    H[:, cols] += y
    H[:, 0] = np.maximum(0.0, F[:, 0] - y.sum(1))
    assert np.array_equal(F[:, b], H[:, b]) and H.min() >= -1.0e-9
    return H, b
