"""Finite hadron vs displaced conversion tested on alternating module sets.
The old light assignment proposes a group. A fresh direction, speed and amount
of light are inferred from only one half of the modules, then extrapolated to
the other. This is a conditional test, since the old candidate used all PMTs.
Absolute charge and directional support are checked independently.
"""

from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from ..beam.beam_kink import water
from ..light.photon_residue import X0
from ..views.network_view import unit

DSP = 1.0 + 1.0 / 5.113466869


@lru_cache(2)
def geometry(beam):
    p, n, rev, *_ = water(beam)
    tags = np.flatnonzero(rev >= 0)
    mod = np.empty(len(p), int)
    mod[rev[tags]] = tags // 100
    labels, col = np.unique(mod, return_inverse=True)
    centers = np.column_stack([np.bincount(col, weights=a) / np.bincount(col) for a in p.T])
    # Greedy near-neighbour matching. Split every pair by surveyed geometry.
    D = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(2)
    chosen = np.full(len(labels), -1)
    order = 0
    for i in range(len(labels)):
        if chosen[i] >= 0:
            continue
        chosen[i] = order % 2
        order += 1
        if (chosen < 0).any():
            j = int(np.where(chosen < 0, D[i], np.inf).argmin())
            chosen[j] = 1 - chosen[i]
    half = chosen[col]
    assert min(np.bincount(half)) > 0.4 * len(p)

    def smooth(m):
        sel = np.flatnonzero(m)
        d, j = cKDTree(p[sel]).query(p, 80)
        u = np.exp(-0.5 * (d / X0) ** 2)
        u /= u.sum(1, keepdims=True)
        return csr_matrix(
            (u.ravel(), sel[j].ravel(), np.arange(len(p) + 1) * 80), shape=(len(p), len(p))
        )

    return p, n, rev, col, [(half == a, smooth(half == a)) for a in (0, 1)]


def seeds(r, idx, w):
    # Robust spherical centre and small-circle fit. An arc alone can admit
    # more than one axis. Retain both and allow a rotation on either side.
    X = unit(r[idx])
    h = w @ X
    if np.linalg.norm(h) < 0.01:
        return
    a = X - h
    center = unit(h)
    perp = np.linalg.eigh((a.T * w) @ a)[1][:, 0]
    if h @ perp < 0.0:
        perp = -perp
    core = [center, unit(center + perp), perp]
    for axis in [center, perp]:
        v = axis
        for _ in range(3):
            z = X @ v
            mu = w @ z
            dz = z - mu
            scale = max(0.015, np.sqrt(w @ (dz**2)))
            y = w / (1.0 + (dz / scale) ** 2)
            x = X - y @ X / y.sum()
            q = np.linalg.eigh((x.T * y) @ x)[1][:, 0]
            if q @ center < 0.0:
                q = -q
            v = q
        core.append(v)
    u = np.array(core)
    return u
