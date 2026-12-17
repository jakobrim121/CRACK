"""Kinematic support for pion decay into a visible muon and a neutrino.
Uses the fitted opening angles, deflection and two measured distances.
The score is an approximate profile discrepancy, not a likelihood ratio.
"""

import numpy as np
from functools import lru_cache
from ..beam_material import stopping, scattering_power

PION = 139.57039
MU = 105.6583755
N = 1.344


def theta(mass, ke):
    return np.arccos(np.clip(1.0 / (N * np.sqrt(1.0 - (mass / (ke + mass)) ** 2)), 0.0, 1.0))


@lru_cache(2)
def lookup(mass):
    # The far end of a disappearing cone carries almost no information.
    # Downweight diffusion near the far end through the chord factors.
    lim = mass * (1.0 / np.sqrt(1.0 - 1.0 / N**2) - 1.0)
    E = np.geomspace(lim, 6000.0, 4097)
    T = 0.5 * (E[:-1] + E[1:])
    dr = np.diff(E) / stopping(T, mass) / 10.0
    s = np.r_[0.0, np.cumsum(dr)]
    return s, E, 10.0 * scattering_power(E, mass)


def variance(L, energy, mass, incoming):
    r, k, g = lookup(mass)
    R = np.interp(energy, k, r)
    if not incoming:
        L = np.minimum(R, L)
    a = (np.arange(20) + 0.5) / 20.0
    rs = R[..., None] + (1.0 if incoming else -1.0) * L[..., None] * a
    return L * np.mean((1.0 - a) ** 2 * np.interp(rs, r, g), axis=-1)


def boost(ki, c):
    p = (PION**2 - MU**2) / (2.0 * PION)
    e = np.sqrt(p * p + MU * MU)
    gamma = ki / PION + 1.0
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    along = gamma * (p * c + beta * e)
    transverse = p * np.sqrt(np.maximum(0.0, 1.0 - c * c))
    kout = gamma * (e + beta * p * c) - MU
    return kout, np.arctan2(transverse, along)


def profile(degrees_in, degrees_out, turn_deg, cm, wall_cm, blur=0.020):
    # Vary the incoming speed within its angular uncertainty. Parameterise
    # the two-body manifold by the rest-frame muon polar angle.
    ti, to, turn = np.deg2rad([degrees_in, degrees_out, turn_deg])
    beam = np.clip(ti + np.linspace(-3.0, 3.0, 25)[:, None] * blur, 0.0, theta(PION, 6000.0))
    ki = PION * (1.0 / np.sqrt(1.0 - (1.0 / (N * np.cos(beam))) ** 2) - 1.0)
    # Include the exact observed opening in the scan even near saturation.
    c = np.cos(np.linspace(0.0, np.pi, 91))[None, :]
    k, angle = boost(ki, c)
    opening = theta(MU, k)
    s0 = variance(np.asarray(cm), ki, PION, True)
    s1 = variance(np.asarray(wall_cm), k, MU, False)
    opt = 2.0 * (7.9883 / np.sqrt(12.0) / max(10.0, wall_cm)) ** 2
    va = s0 + s1 + opt
    x = (beam - ti) ** 2 / blur**2
    y = (opening - to) ** 2 / blur**2
    z = (angle - turn) ** 2 / va
    chi = np.where(opening > 0.0, x + y + z, np.inf)
    i, j = np.unravel_index(chi.argmin(), chi.shape)
    if not np.isfinite(chi[i, j]):
        return {}
    return dict(
        distance=float(np.sqrt(chi[i, j])),
        pull=float((turn - angle[i, j]) / np.sqrt(va[i, j])),
        spread=float(np.degrees(np.sqrt(va[i, j]))),
        expected=float(np.degrees(angle[i, j])),
        ke_pi=float(ki[i, 0]),
        ke_mu=float(k[i, j]),
        opening=float(np.degrees(opening[i, j])),
    )
