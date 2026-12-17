"""Beam-column identification using only the aperture, PMT data and existing ring charge shares."""

import numpy as np
from functools import lru_cache
from . import detector_profile


@lru_cache(2)
def channel_positions():
    # Native WCSim frame, beam-centred entrance along +z. Units cm.
    geo = detector_profile.tubes()
    ids = geo[:, 1].astype(int) * 100 + geo[:, 2].astype(int) - 1
    pos = np.full((max(ids) + 1, 3), np.nan)
    pos[ids] = geo[:, 3:6] - [0.0, -42.476249695, -134.8763]
    return pos


def aperture_scores(ids, q, times, fractions, particle):
    """Two independent votes. Score beam-like annuli at the physical entry window.
    Indices refer to fit.fractions, including background in column zero.
    """
    if particle not in ("pion", "proton"):
        return None
    if fractions.shape[1] <= 1:
        return None
    x, y, z = channel_positions()[np.asarray(ids, dtype=int)].T
    if not np.all(np.isfinite(z)):
        raise ValueError("Unknown PMT")
    rho = np.hypot(x, y)
    if fractions.shape[1] == 2:
        return (1, 1, 1, 1, 1, 1)
    mass = {"pion": 139.57039, "proton": 938.27208816}[particle]
    n = 1.344
    ng = 1.388
    gamma = 1 / np.sqrt(1 - 1 / n**2) + 30 / mass
    tmin = np.arccos(1 / (n * np.sqrt(1 - gamma**-2)))
    tmax = np.arccos(1 / n)
    angle = np.linspace(tmin, tmax, 1 + int(np.ceil(np.degrees(tmax - tmin))))[:, None]
    s, c = np.sin(angle), np.cos(angle)
    # A pulse projects back to z - rho*cot(theta). A finite beam port and
    # receiver disk smear the launch point, together with angular dispersion.
    a = z - rho * c / s
    width = np.sqrt((3.85 * c / s) ** 2 + (2.0 / s) ** 2 + (0.0384 * rho / s**2) ** 2)
    # Path integral over a short incident interval of length 2 longitudinal resolutions.
    # A smooth approximation to window convolution avoids endpoint quantisation.
    span = 2 * width
    gap = a - np.clip(a, 0, span)
    A = np.exp(-0.5 * (gap / width) ** 2)
    Q = np.minimum(q, 2.0)[:, None] * fractions[:, 1:]
    phi = np.arctan2(y, x)
    # Use the whole pulse pattern to estimate one robust event-clock offset per angle.
    clock = times - (n * c * a + ng * rho / s) / 29.9792458
    weight = A * Q.sum(1)
    offset = (weight * clock).sum(1) / np.maximum(1.0e-12, weight.sum(1))
    timing = np.exp(-0.5 * ((clock - offset[:, None]) / 1.7) ** 2)
    B = A * timing
    Qx = Q * np.cos(phi)[:, None]
    Qy = Q * np.sin(phi)[:, None]

    def opp(W):
        # Sum of pair votes weighted by 1-cos(delta azimuth).
        return np.sqrt(np.maximum(0.0, (W @ Q) ** 2 - (W @ Qx) ** 2 - (W @ Qy) ** 2))

    time = opp(B).max(0)
    space = opp(A).max(0)
    mass = np.maximum(Q.sum(0), 1.0e-10)

    def vote(exponent, margin):
        a, b = time / mass**exponent, space / mass**exponent
        i = int(a.argmax())
        return i + 1 if i == b.argmax() and a[i] > margin * a[0] else 1

    # Raw paired light, Poisson significance, and fractional aperture coverage.
    return tuple(vote(e, m) for e in [0.0, 0.5, 1.0] for m in [1.0, 2.0])
