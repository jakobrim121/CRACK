"""A further measured scatter on an outgoing trajectory, in its local coordinate system."""

import numpy as np
from ..views.network_view import unit
from .beam_kink import water
from ..ring_geometry import towall_cm
from ..views.radiance_view import PORT, cap, COEF, GAIN


def basis(origin, direction):
    a = unit(np.asarray(direction, float))
    ex = unit(np.cross(np.eye(3)[np.argmin(abs(a))], a))
    return np.array(origin, float), np.column_stack((ex, np.cross(a, ex), a))


def grid(g, j, frame, opening, beam):
    # Reuse direct integral over a slowing straight trial. Fit both length and
    # opening. Near saturation a wide range of stopping lengths gives similar angles.
    pos, norm, rev, R, V, T = water(beam)
    x0, U = frame
    try:
        wall = float(towall_cm(x0, U[:, 2])[0])
    except ValueError:
        return []
    Lmax = min(wall, R[-1])
    if Lmax < 12.0:
        return []
    ib = rev[g["pmt_ids"]]
    q = g["charges"]
    F = g["fractions"][:, j]
    count = np.bincount(ib, weights=q * F / GAIN, minlength=len(pos))
    n = count.sum()
    if n < 36.0:
        return []
    ray = (pos + PORT - x0) @ U
    normal = norm @ U
    r = np.hypot(ray[:, 0], ray[:, 1])
    t = np.arange(1.5, Lmax, 3.0)[:, None]
    z = ray[:, 2] - t
    D2 = np.maximum(0.01, z * z + r * r)
    D = np.sqrt(D2)
    c = z / D
    scale = (
        COEF
        * 3.0
        * cap((t * normal[:, 2] - (ray * normal).sum(1)) / D)
        / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))
    )
    angular = np.arctan2(r, z)
    blur = 0.02**2 + (1.925**2 + 2.0**2) / D2
    v = 1.0 + t * c / D + (t * c / D) ** 2 / 3.0
    lengths = np.minimum(Lmax, 2 * t.ravel() * 0.0 + t.ravel() + 1.5)
    # Handle uncertainty in the preceding fitter's opening and water range.
    probe = np.unique(
        np.r_[
            np.interp(opening + 0.02 * np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), T, R),
            Lmax,
            min(R[-1], 2.0 * Lmax),
        ]
    )
    rows = []
    for ran in probe:
        if ran < 12.0:
            continue
        stop = ran - t
        theta = np.interp(stop, R, T)
        var = blur + v * (np.interp(ran, R, V) - np.interp(stop, R, V))
        y = scale * np.sin(theta) * np.exp(-0.5 * (angular - theta) ** 2 / var) / np.sqrt(var)
        B = np.cumsum(y, axis=0)
        total = B.sum(1)
        valid = np.where((lengths <= ran) & (lengths >= 12.0) & (total > 0))[0]
        if not valid.size:
            continue
        # Hellinger distance for the field plus a bounded optical amplitude.
        affinity = np.sqrt(B) @ np.sqrt(count) / np.sqrt(np.maximum(1.0e-12, total * n))
        mu = np.clip(n * 0.9, total * 0.8, total * 1.2)
        cost = -2.0 * np.sqrt(n * 0.9 * mu) * affinity + n * 0.9 + mu
        prior = 0.5 * ((np.interp(ran, R, T) - opening) / 0.04) ** 2
        a = int(valid[cost[valid].argmin()])
        rows.append(
            (float(cost[a] + prior), float(lengths[a]), float(ran), float(affinity[a]), beam)
        )
    return rows
