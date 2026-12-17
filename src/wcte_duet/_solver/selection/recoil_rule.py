"""Approximate stationary recoil tests for analytic finite trajectory candidates.
All masses and kinetic energies in MeV. All directions and opening angles are
from the optical fit. The oxygen approximation neglects binding and Fermi motion.
"""

import numpy as np
from ..decay.two_body_flight import PION

P = 938.27208816
M = {"pion": PION, "proton": P}


def available(ti, to, angle, mi, mo, target):
    # Residual mass is minimized by taking exactly the net missing baryons,
    # with any additional energy available for unmeasured motion or excitation.
    rem = target + (mi == P) * P - (mo == P) * P
    pi = np.sqrt(ti * (ti + 2 * mi))
    po = np.sqrt(to * (to + 2 * mo))
    p2 = (pi - po) ** 2 + 2 * pi * po * (1.0 - np.cos(angle))
    return mi + ti + target - mo - to - np.sqrt(np.maximum(0.0, rem * rem + p2))
