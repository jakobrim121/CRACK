"""Find the intersection of a photon ray and a spherical detector surface."""

import math
from numba import njit


@njit(cache=True)
def intersect(s, v, c, radius):
    d = s - c
    b = d @ v
    h = b * b - (d @ d - radius * radius)
    if h < 0.0:
        return -1.0
    t = -b - math.sqrt(h)
    return t if t > 1.0e-5 else -1.0
