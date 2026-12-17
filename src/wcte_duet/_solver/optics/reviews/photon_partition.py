"""Allocate calibrated PE to sources under the shared-charge overlap loss."""

import numpy as np
from scipy.special import bdtr


def photon_numbers(charges):
    """Most likely detected PE count, using the calibrated compound-Poisson readout."""
    from ..model.calibrated_response.readout import observation

    obs = observation(charges)
    counts = np.empty(len(charges), dtype=int)
    for i, (begin, end) in enumerate(zip(obs.offsets[:-1], obs.offsets[1:], strict=True)):
        n = np.arange(1, end - begin + 1)
        rate = max(charges[i] / obs.gain, 1.0e-12)
        counts[i] = 1 + np.argmax(obs.coefficients[begin:end] + n * np.log(rate))
    return counts


def allocate(fractions, counts):
    """Maximize expected overlap with multinomial photon assignments at fixed N."""
    after = np.empty_like(fractions)
    for n in np.unique(counts):
        where = counts == n
        p = np.clip(fractions[where], 0.0, 1.0)
        # The kth photon assigned to a source adds P(X >= k) expected overlap,
        # where its true count X has the binomial marginal of the multinomial.
        k = np.arange(n, dtype=int)
        gains = 1.0 - bdtr(k, int(n), p[:, :, None])
        marginal = gains.reshape(len(p), -1)
        cutoff = np.partition(marginal, -n, axis=1)[:, -n, None, None]
        assigned = (gains > cutoff).sum(axis=2)
        ties = (gains == cutoff).sum(axis=2)
        remainder = n - assigned.sum(axis=1)
        after[where] = (assigned + ties * (remainder / ties.sum(axis=1))[:, None]) / n
    return after
