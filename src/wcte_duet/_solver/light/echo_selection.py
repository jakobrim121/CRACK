"""Replace a fraction of the uniform-light component by returns propagated from other modules."""

from functools import lru_cache
from numba import njit
import numpy as np
from .paired_module_echo import pulses as pulses, response


@lru_cache(1)
def kernel():
    from .. import detector_profile

    if detector_profile.is_data():
        # Optical propagation depends on physical domes. Restrict the
        # readout rows and illuminated module columns only after integration.
        return detector_profile.return_grid()
    from ..optics.reviews.lickety_dome_field import LicketyDomeField

    g = LicketyDomeField()
    modules, mod = np.unique(g.ids // 100, return_inverse=True)
    angle, wt = np.polynomial.legendre.leggauss(24)
    mu = 0.5 * (angle + 1.0)
    lobe = np.asarray([np.sum(wt * mu * np.interp(mu, g.angles, x)) for x in g.lobes.T])
    optical = (347.0 - 267.406) * np.average(g.optics[:, 1], weights=g.optics[:, 3])
    grid = response(
        np.arange(len(g.ids)),
        g.panel_area,
        g.module,
        g.factors,
        g.flight,
        g.outbin,
        lobe,
        g.optics,
        g.internal - optical,
        1.0,
    )
    assert np.isfinite(grid).all() and (grid >= 0.0).all()
    assert all(grid[j, m].sum() == 0.0 for j, m in enumerate(mod))
    return g.ids, mod, grid


@njit(cache=True)
def propagate(grid, packets):
    nt, nm, nb = grid.shape
    nr, nu, _ = packets.shape
    result = np.zeros((nt, nu + nb - 1, nr))
    for k in range(nr):
        for u in range(nu):
            for m in range(nm):
                q = packets[k, u, m]
                if q <= 0.0:
                    continue
                for j in range(nt):
                    for b in range(nb):
                        p = grid[j, m, b]
                        if p > 0.0:
                            result[j, u + b, k] += p * q
    return result
