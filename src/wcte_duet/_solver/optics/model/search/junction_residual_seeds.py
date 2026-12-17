"""Look for short emitting tracks at points along the measured tracks."""

from functools import lru_cache

import numpy as np
from numba import njit

from ..bridge_residual.residual_search import axis_grid
from ..detector.wctering.seeding.coherent_timing import C, N_GROUP, N_PHASE


OPENINGS = np.deg2rad([23.0, 30.0, 35.0, 39.0, 42.0])
SINES = np.sin(OPENINGS)
COSINES = np.cos(OPENINGS)


@lru_cache(maxsize=1)
def directions():
    return axis_grid(480)


@njit(cache=True)
def ridge_scores(delta, distance, axes, t, q, excess, clock, lengths):
    """Test a finite emission interval on either side of a candidate junction.

    Intersect each PMT ray with the cone to infer its emission coordinate.
    Use a broad angular resolution here so the grid can seed narrower rings.
    The full finite-track likelihood later evaluates hit and unhit PMTs.
    """
    score = np.zeros((len(lengths), len(axes), len(OPENINGS), 2))
    extent = max(lengths)
    for i, axis in enumerate(axes):
        for j in range(len(distance)):
            z = delta[j, 0] * axis[0] + delta[j, 1] * axis[1] + delta[j, 2] * axis[2]
            r = np.sqrt(max(distance[j] ** 2 - z * z, 0.0))
            for k, (sine, cosine) in enumerate(zip(SINES, COSINES)):
                s = z - r * cosine / sine
                # A PMT's opening-angle error grows into a longer interval
                # of possible emission coordinates at greater distance.
                sigma = max(30.0, 0.079 * r / sine**2)
                if abs(s) > extent + 2.5 * sigma:
                    continue
                flight = (N_PHASE * cosine * s + N_GROUP * r / sine) / C
                mismatch = (t[j] - clock - flight) / 2.0
                if abs(mismatch) > 3.5:
                    continue
                timed = q[j] * excess[j] * np.exp(-0.5 * mismatch * mismatch)
                for h, length in enumerate(lengths):
                    if abs(s) > length + 2.5 * sigma:
                        continue
                    for sign in range(2):
                        along = s if sign else -s
                        edge = (along - min(max(along, 0.0), length)) / sigma
                        score[h, i, k, sign] += timed * np.exp(-0.5 * edge * edge)
    return score
