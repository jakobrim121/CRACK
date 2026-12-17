"""Conditional return times from the measured prompt illumination of the WCTE domes."""

import numpy as np
from numba import njit
from math import floor


@njit(cache=True)
def response(receiver, area, modules, mass, delay, bins, lobe, optics, offset, dt):
    # Average over the measured incidence lobe, cap aperture and spectrum.
    # Keep the entire distribution of return times by receiving PMT.
    out = np.zeros((len(receiver), int(modules.max()) + 1, 1 + int(40.0 / dt)))
    for i in range(len(area)):
        m = modules[i]
        for j in range(len(optics)):
            wt = area[i] * optics[j, 3] * (1.0 - 1.0 / optics[j, 0] ** 2)
            for z, dst in enumerate(receiver):
                if mass[i, j, dst] <= 0.0:
                    continue
                v = wt * mass[i, j, dst] * lobe[bins[i, j, dst]]
                u = (delay[i, j, dst] + offset) / dt
                a = int(floor(u))
                if a < 0 or a + 1 >= out.shape[2]:
                    continue
                out[z, m, a] += v * (1.0 - (u - a))
                out[z, m, a + 1] += v * (u - a)
    return out


def pulses(src, times, mod, lo, dt, n, nm):
    """The rounded run clock can move a pulse onto the right bin edge."""
    from .. import detector_profile

    return _place_pulses(src, times, mod, lo, dt, n, nm, detector_profile.is_data())


@njit(cache=True)
def _place_pulses(src, times, mod, lo, dt, n, nm, rounded_clock):
    cols = np.zeros((nm, n))
    for i in range(len(mod)):
        for j in range(src.shape[1]):
            v = (times[i, j] - lo) / dt
            if rounded_clock:
                assert -0.00100001 <= v <= n - 1 + 0.00100001
                v = min(float(n - 1), max(0.0, v))
            elif v < 0 or v >= n - 1:
                continue
            b = min(n - 2, int(v))
            x = v - b
            cols[mod[i], b] += src[i, j] * (1.0 - x)
            cols[mod[i], b + 1] += src[i, j] * x
    return cols.ravel()
