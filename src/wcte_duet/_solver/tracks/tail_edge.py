"""Finite cone with an explicit split between the two luminous ranges.
R=0 is the optical threshold. The arm is scored down to threshold, only
light above threshold + 30 MeV is eligible for the hadronic partition.
Keep the survey geometry, angular response and smearing of edge_track.
"""

from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from ..beam.range_tail import material
from ..views.radiance_view import COEF, cap
from ..ring_geometry import N


@lru_cache(2)
def grid(sp):
    r, v, t, e, boundary = material(sp)
    assert r[0] == 0.0 and e[0] == 0.0 and t[0] < 1.0e-6 and boundary > 0.0
    return r, v, t, np.gradient(t, r), boundary


def eligible(op, sp):
    r, v, t, dt, cut = grid(sp)
    return np.maximum(0.0, np.interp(op, t, r) - cut)


def edge(R, axis, t, l, sp, extra=0.0):
    r, v, d, inc, n, p, c = R
    ran, V, T, dT, boundary = grid(sp)
    A = np.atleast_2d(axis)
    op = np.clip(np.atleast_1d(t)[:, None], T[0], T[-1])
    z = A @ r.T
    rho = np.sqrt(np.maximum(1.0e-9, d * d - z * z))
    mu = A @ n.T
    rg = np.interp(op, T, ran)
    proj = A @ N.T
    wall = np.min(np.divide(c, proj, out=np.full_like(proj, 1.0e8), where=proj > 1.0e-9), axis=1)
    length = np.maximum(0.0, np.minimum(np.atleast_1d(l)[:, None], np.minimum(wall[:, None], rg)))
    mid = np.minimum(length, np.maximum(0.0, rg - boundary))

    def offset(s):
        return np.arctan2(rho, z - s) - np.interp(rg - s, ran, T)

    g0 = np.arctan2(rho, z) - op
    g1 = offset(mid)

    def piece(a, b, g, end):
        s = a + (b - a) * np.clip(-g / np.maximum(end - g, 1.0e-12), 0.0, 1.0)
        for _ in range(2):
            D2 = np.maximum(1.0, (z - s) ** 2 + rho * rho)
            s = np.clip(s - offset(s) / (rho / D2 + np.interp(rg - s, ran, dT)), a, b)
        D2 = np.maximum(1.0, (z - s) ** 2 + rho * rho)
        rem = rg - s
        eff = cap((inc + s * mu) / np.sqrt(D2))
        gain = (
            COEF
            / (2.0 * np.pi)
            * eff
            * np.sin(np.interp(rem, ran, T))
            / ((D2 + 100.0) * (rho / D2 + np.interp(rem, ran, dT)))
        )
        f = s * (z - s) / D2
        var = (
            0.020**2
            + (1.925**2 + 2.0**2) / D2
            + (np.interp(rg, ran, V) - np.interp(rem, ran, V)) * (1.0 + f + f * f / 3.0)
        )

        def band(h):
            width = np.sqrt(var + h * h)
            return gain * np.maximum(0.0, ndtr(end / width) - ndtr(g / width))

        return band, np.sqrt(var)

    pre, width = piece(0.0, mid, g0, g1)
    if np.any(mid < length):
        tail, _ = piece(mid, length, g1, offset(length))

        def band(h):
            return pre(h) + tail(h)
    else:
        band = pre
    return band(extra), g0, width, length[:, 0], op[:, 0], band
