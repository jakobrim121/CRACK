"""Reproduce the light envelope without using any event or truth records.

From the source checkout with src on PYTHONPATH, run this module in a fresh
Python process. It checks the packaged grid without modifying the source.
"""

import numpy as np
from scipy.special import gammainc, gammaincc
from scipy.stats import qmc

from wcte_duet._capture_grid import DEPTH_CM, MAXIMUM
from wcte_duet.api import _configure


def capped_response(gain: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean min(charge, 2) for a Poisson mixture of gamma-distributed pulses."""
    mean = np.linspace(0.0, 22.0, 4401)
    probability = np.exp(-mean)
    capped = np.zeros_like(mean)
    shape = 5.113466869
    cut = 2.0 * shape / gain
    for n in range(1, 82):
        probability *= mean / n
        capped += probability * (
            gain * n * gammainc(1.0 + shape * n, cut) + 2.0 * gammaincc(shape * n, cut)
        )
    return mean, capped


def grid() -> np.ndarray:
    _configure("simulation")
    from wcte_duet._solver.light.conversion_pair import GAIN, X0, fields, water

    tubes, normals, *_ = water("pion")
    samples = qmc.Sobol(4, scramble=True, seed=814193).random_base2(10)
    phi = 2.0 * np.pi * samples[:, 0]
    cosine = 2.0 * samples[:, 1] - 1.0
    sine = np.sqrt(1.0 - cosine * cosine)
    axes = np.column_stack((sine * np.cos(phi), sine * np.sin(phi), cosine))
    travel = -np.log1p(-samples[:, 2:]) * 9.0 * X0 / 7.0
    energy = 139.57039
    charge, capped = capped_response(GAIN)

    def measures(pe):
        full = pe.sum(axis=1) * GAIN
        limited = np.interp(pe, charge, capped).sum(axis=1)
        occupied = -np.expm1(-pe).sum(axis=1)
        return np.column_stack((full, limited, occupied))

    rows = []
    for depth in DEPTH_CM:
        start = np.array([0.0, 0.0, depth])
        cases = []
        for i in range(0, len(axes), 128):
            block = slice(i, i + 128)
            single = fields(start, tubes, normals, axes[block], travel[block, 0], energy)[0]
            pair = fields(start, tubes, normals, axes[block], travel[block, 0], energy / 2.0)[0]
            pair += fields(start, tubes, normals, -axes[block], travel[block, 1], energy / 2.0)[0]
            cases.extend((measures(single), measures(pair)))
        rows.append(np.vstack(cases).max(axis=0))
    return np.array([np.max(rows[max(0, i - 1) : i + 2], axis=0) for i in range(len(rows))])


if __name__ == "__main__":
    computed = grid()
    print(computed)
    np.testing.assert_allclose(computed, MAXIMUM, rtol=1.0e-7)
