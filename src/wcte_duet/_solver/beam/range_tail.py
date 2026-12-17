"""Tabulate range in cm, accumulated scattering and cone angle versus excess kinetic energy in MeV."""

from functools import lru_cache
import numpy as np
from ..beam_material import stopping, scattering_power

M = {"pion": 139.57039, "muon": 105.6583755, "proton": 938.27208816}
DSP = 1.0 + 1.0 / 5.113466869


@lru_cache(3)
def material(sp):
    m = M[sp]
    threshold = m * (1.0 / np.sqrt(1.0 - 1.0 / 1.344**2) - 1.0)
    E = np.geomspace(threshold, 3500.0, 4097)
    mid = (E[1:] + E[:-1]) * 0.5
    dx = np.diff(E) / stopping(mid, m)
    R = np.r_[0.0, np.cumsum(dx)] * 0.1
    V = np.r_[0.0, np.cumsum(scattering_power(mid, m) * dx)]
    T = np.arccos(np.clip(1.0 / (1.344 * np.sqrt(1.0 - (m / (m + E)) ** 2)), 0.0, 1.0))
    edge = np.interp(threshold + 30.0, E, R)
    return R, V, T, E - threshold, edge
