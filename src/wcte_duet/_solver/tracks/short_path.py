"""Search a measured endpoint for one short decelerating charged trajectory.
The axis and opening are unknown. Use only previously unallocated charge to
construct the new group. No threshold or particle labels come from the event file.
"""

from functools import lru_cache
import numpy as np
from ..beam.beam_kink import water


@lru_cache(2)
def basis(beam):
    p = water(beam)[0]
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix

    r, j = cKDTree(p).query(p, 96)
    v = np.exp(-0.5 * (r / 32.0) ** 2)
    v[:, 0] = 0.0
    v /= v.sum(1)[:, None]
    wide = csr_matrix((v.ravel(), j.ravel(), np.arange(len(p) + 1) * 96), shape=(len(p), len(p)))
    m = 2048
    z = 1 - (2 * np.arange(m) + 1) / m
    phi = np.arange(m) * (np.sqrt(5.0) - 1.0) * np.pi
    r = np.sqrt(1.0 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z], wide


def add(F, x):
    G = np.column_stack((F, x))
    G[:, 0] -= x
    assert G.min(initial=0.0) >= -1.0e-10 and np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return G
