"""Differentiate the closest point on the spherical branch of a truncated dome."""

from numba import njit
import math


@njit(cache=True)
def radial_clearance(d, a, normal, length, radius, cut, along):
    # The spherical branch at its closest approach provides a rigorous lower
    # bound for the maximum of spherical and planar clearance along the chord.
    half = length * 0.5
    at = min(half, max(-half, -along))
    v = d + at * a
    dist = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    radial = dist - radius
    # NumPy's 3-term einsum is used only in this guard, with generous separation.
    planar = cut - (v[0] * normal[0] + v[1] * normal[1] + v[2] * normal[2])
    if radial <= planar + 2.1e-12 or abs(abs(along) - half) <= 1.0e-10:
        return False, radial, v, at, 0.0
    if dist > 1.0e-15:
        v /= dist
    else:
        v[:] = 0.0
    dc = v - 0.0 * normal
    endpoint = -0.5 if at == -half else 0.5 if at == half else 0.0
    return True, radial, dc, at, endpoint
