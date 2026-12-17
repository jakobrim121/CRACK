"""Resolve ambiguous low-charge pulses without changing any fitted light yield."""

from functools import lru_cache

import numpy as np

from .pe_sharing import posterior


@lru_cache(maxsize=1)
def _gain_table():
    # Integrate the existing calibrated single-photon response on a fixed grid.
    # The lookup is independent of the detector geometry and event.
    charge = np.linspace(1.0e-6, 4.0, 4097)
    return charge, posterior(charge)[:, 0]


def redistribute(fractions, charge):
    """Sharpen a majority assignment only when a reverse transfer is available.

    Each PMT has a unit budget of fractions. Suppose a pulse most likely
    belongs to A. It can donate the fraction assigned to B to A, scaled by
    the probability of a single photoelectron. Only transfer the smaller
    of the two proposed PE flows A to B and B to A. This cancels the net
    change of each source, including the background, exactly in real
    arithmetic. No new nonzero membership is created.

    This is a constrained point estimate. The returned numbers are not a
    posterior over all possible partitions.
    """
    if fractions.shape[1] < 2 or not len(charge):
        return fractions
    grid, single = _gain_table()
    probability = np.interp(charge, grid, single, right=0.0)
    row = np.arange(len(charge))
    winner = np.argmax(fractions, axis=1)
    probability *= fractions[row, winner] > 0.5
    proposed = fractions * probability[:, None]
    proposed[row, winner] = 0.0
    # flow[a, b] is the PE that a would receive from b before balancing.
    flow = np.zeros((fractions.shape[1],) * 2)
    np.add.at(flow, winner, proposed * charge[:, None])
    ratio = np.divide(np.minimum(flow, flow.T), flow, out=np.zeros_like(flow), where=flow > 0.0)
    transfer = proposed * ratio[winner]
    result = fractions - transfer
    result[row, winner] += transfer.sum(axis=1)
    return result
