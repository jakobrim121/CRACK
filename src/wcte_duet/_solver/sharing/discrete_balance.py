"""Assign ambiguous pulses using the calibrated discrete PE response.

A fitted fraction is a useful estimate of the probability that a single PE
came from a particular track. A measured pulse, however, contains an integer
number of PE. Use a binomial sharing model to estimate the actual fraction
while preserving each track's total PE, including the unassigned column.
"""

from wcte_duet.settings import minimum_pmts
from functools import lru_cache

import numpy as np
from scipy.special import betainc

from .pe_sharing import posterior


@lru_cache(maxsize=1)
def _intervals():
    """Tabulate marginal reduction in absolute error for every fraction interval."""
    charge = np.linspace(1.0e-6, 5.0, 501)
    probability = np.linspace(0.0, 1.0, 257)
    pe = posterior(charge)

    # At most twelve discrete PE bins are needed at these charges. Include
    # the remaining upper tail in the last bin, keeping unit probability.
    n = np.arange(1, 13)
    weights = pe[:, : len(n)].copy()
    weights[:, -1] += pe[:, len(n) :].sum(axis=1)
    fractions = np.unique(np.concatenate([np.arange(j + 1) / j for j in n]))
    middle = (fractions[1:] + fractions[:-1]) * 0.5

    # If K of N photons are from the first track, increasing its assignment
    # by dt reduces expected absolute error by (2 P[K/N > t] - 1) dt.
    # This slope is constant between consecutive attainable fractions.
    k = np.floor(middle[None, :] * n[:, None]).astype(int) + 1
    tail = betainc(k[:, None, :], n[:, None, None] - k[:, None, :] + 1, probability[None, :, None])
    mixture = weights @ tail.reshape(len(n), -1)
    slopes = 2.0 * mixture.reshape(len(charge), len(probability), -1) - 1.0
    return np.diff(fractions), slopes.astype(np.float32)


def _allocate(slopes, capacity, budget):
    """Spend the fixed PE budget on the most beneficial increments first."""
    order = np.argsort(-slopes, kind="stable")
    cumulative = np.cumsum(capacity[order])
    at = min(len(order) - 1, np.searchsorted(cumulative, budget))
    cutoff = slopes[order[at]]

    # Equal slopes must receive the same fractional fill. Selecting one
    # PMT arbitrarily would make the estimate depend on the input ordering.
    chosen = slopes > cutoff
    tied = slopes == cutoff
    remaining = budget - capacity[chosen].sum()
    share = np.clip(remaining / capacity[tied].sum(), 0.0, 1.0)
    return chosen + share * tied


def balance(fractions: np.ndarray, charge: np.ndarray) -> np.ndarray:
    """Refine two-source pulses on distinct prompt channels without moving rings."""
    if fractions.shape[1] <= 1:
        return fractions
    appreciable = fractions > 1.0e-5
    rows = np.flatnonzero((charge > 0) & (charge <= 5.0) & (appreciable.sum(axis=1) == 2))
    if len(rows) < 2:
        return fractions

    # Each pulse participates in at most one transfer. Smaller fractions
    # from additional sources are carried through without modification.
    left, right = np.nonzero(appreciable[rows])[1].reshape(-1, 2).T
    width, table = _intervals()
    a, b = fractions[rows, left], fractions[rows, right]
    mass = a + b
    q_index = np.rint(charge[rows] * 100).astype(int)
    p_index = np.rint((a / mass) * 256).astype(int)
    slopes = table[q_index, p_index].astype(float)
    capacity = (charge[rows] * mass)[:, None] * width

    result = fractions.copy()
    columns = fractions.shape[1]
    pair = left * columns + right
    for code in np.unique(pair):
        group = np.flatnonzero(pair == code)
        if len(group) < 2:
            continue
        selected = rows[group]
        budget = charge[selected] @ a[group]
        fill = _allocate(slopes[group].ravel(), capacity[group].ravel(), budget)
        estimate = fill.reshape(len(group), -1) @ width
        first, second = divmod(code, columns)
        result[selected, first] = mass[group] * estimate
        result[selected, second] = mass[group] * (1.0 - estimate)

    # A final partition adjustment must keep the minimum support and
    # conserve all fitted yields, including that of the background.
    if (np.sum(result[:, 1:] > 1.0e-10, axis=0) < minimum_pmts()).any():
        return fractions
    if not np.allclose(charge @ result, charge @ fractions, rtol=1.0e-11, atol=1.0e-8):
        return fractions
    return result
