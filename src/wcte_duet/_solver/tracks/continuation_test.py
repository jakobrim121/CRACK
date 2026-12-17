"""Can one independent slowing path account for two existing beam fragments?
Only measured optical strengths and the two existing measured assignments enter.
"""

import numpy as np


MODES = (
    "cover",
    "both",
    "dominant",
    "constant",
    "full",
    "short",
    "bright",
    "independent",
    "natural",
    "geometry",
    "stable",
    "tiny",
    "filling",
)


def join(F, b, j, *, grey=False):
    t = 0 if grey else b
    P = F.copy()
    P[:, t] += F[:, j]
    P = np.delete(P, j, axis=1)
    assert np.allclose(P.sum(1), 1.0, atol=1.0e-9, rtol=0)
    return P, b - int(j < b)
