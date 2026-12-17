"""Optical onset of a finite trajectory at the measured primary vertex.
Test the sharp outside edge and a smooth alternative with the same light.
No beam setting, event key, or truth history enters.
"""

import numpy as np
from scipy.special import ndtr
from functools import lru_cache
from ..beam.beam_kink import water
from ..views.radiance_view import PORT, COEF, cap, material
from ..views.network_view import unit
from ..ring_geometry import N, H

DSP = 1.0 + 1.0 / 5.113466869


@lru_cache(2)
def module(beam):
    p, n, rev, *_ = water(beam)
    tags = np.flatnonzero(rev >= 0)
    mods = np.empty(len(p), int)
    mods[rev[tags]] = tags // 100
    return np.unique(mods, return_inverse=True)[1].ravel()


def chart(u):
    a = unit(np.cross(u, np.eye(3)[np.argmin(abs(u))]))
    return np.vstack([a, np.cross(u, a)])


def edge(R, axis, t, l, sp, extra=0.0):
    # First-order integration of the Cherenkov kernel from s=0 to l.
    # Radiance at the closest ray includes the local angular Jacobian.
    r, v, d, inc, n, p, c = R
    ran, V, T, dT = material(sp)
    A = np.atleast_2d(axis)
    op = np.clip(np.atleast_1d(t)[:, None], T[0], T[-1])
    rg = np.interp(op, T, ran)
    axisproj = A @ N.T
    wall = np.min(
        np.divide(c, axisproj, out=np.full_like(axisproj, 1.0e8), where=axisproj > 1.0e-9), axis=1
    )
    length = np.maximum(0.0, np.minimum(np.atleast_1d(l)[:, None], np.minimum(wall[:, None], rg)))
    z = A @ r.T
    rho = np.sqrt(np.maximum(1.0e-9, d * d - z * z))
    g = np.arctan2(rho, z) - op
    end = np.arctan2(rho, z - length) - np.interp(rg - length, ran, T)
    s = length * np.clip(-g / np.maximum(end - g, 1.0e-12), 0.0, 1.0)
    for _ in range(2):
        a = rg - s
        D2 = np.maximum(1.0, (z - s) ** 2 + rho * rho)
        s = np.clip(
            s
            - (np.arctan2(rho, z - s) - np.interp(a, ran, T)) / (rho / D2 + np.interp(a, ran, dT)),
            0.0,
            length,
        )
    a = rg - s
    D2 = np.maximum(1.0, (z - s) ** 2 + rho * rho)
    mu = cap((inc + s * (A @ n.T)) / np.sqrt(D2))
    gain = (
        COEF
        / (2.0 * np.pi)
        * mu
        * np.sin(np.interp(a, ran, T))
        / ((D2 + 100.0) * (rho / D2 + np.interp(a, ran, dT)))
    )
    f = s * (z - s) / D2
    var = (
        0.020**2
        + (1.925**2 + 2.0**2) / D2
        + (np.interp(rg, ran, V) - np.interp(a, ran, V)) * (1.0 + f + f * f / 3.0)
    )

    def band(h):
        width = np.sqrt(var + h * h)
        return gain * np.maximum(0.0, ndtr(end / width) - ndtr(g / width))

    return band(0.0), g, np.sqrt(var), length[:, 0], op[:, 0], band


def rays(p, n, x):
    r = p - x
    d = np.maximum(0.01, np.linalg.norm(r, axis=1))
    return r, unit(r), d, -np.sum(r * n, axis=1), n, p, np.maximum(0.0, H - N @ (x + PORT))
