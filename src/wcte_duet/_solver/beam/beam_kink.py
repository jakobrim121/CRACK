"""A conditional, finite direct-light change-point comparison for a tagged beam.
Use all surveyed tubes, including empty tubes. No simulated history enters this fit.
Units cm, radians and MeV. Data are capped, so likelihood scores are approximate.
"""

import numpy as np
from functools import lru_cache
from .. import detector_profile
from ..beam_material import stopping, scattering_power


@lru_cache(2)
def water(beam):
    mass = {"pion": 139.57039, "proton": 938.27208816}[beam]
    n = 1.344
    lower = mass * (1.0 / np.sqrt(1.0 - n**-2) - 1.0) + 30.0
    E = np.geomspace(lower, 3000.0, 4097)
    e = (E[1:] + E[:-1]) / 2
    d = np.diff(E) / stopping(e, mass)
    L = np.r_[0.0, np.cumsum(d)] / 10
    var = np.r_[0.0, np.cumsum(d * scattering_power(e, mass))]
    theta = np.arccos(1.0 / (n * np.sqrt(1.0 - (mass / (mass + E)) ** 2)))
    g = detector_profile.tubes()
    pos = g[:, 3:6] - [0.0, -42.476249695, -134.8763]
    idx = (100 * g[:, 1] + g[:, 2] - 1).astype(int)
    rev = np.full(idx.max() + 1, -1)
    rev[idx] = np.arange(len(idx))
    return pos, g[:, 6:9], rev, L, var, theta
