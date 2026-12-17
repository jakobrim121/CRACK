"""Check the actual set of PMT identifiers receiving allocated prompt light."""

import numpy as np

from .settings import minimum_pmts

SHARE_EPSILON = 1.0e-10


def counts_by_column(fractions, ids):
    """Count distinct contributing channels, including the background."""
    f = np.asarray(fractions)
    p = np.asarray(ids)
    if f.ndim != 2 or p.shape != (len(f),):
        raise ValueError("Inconsistent PMT or partition shape")
    unique, inverse = np.unique(p, return_inverse=True)
    occupied = f > SHARE_EPSILON
    if len(unique) != len(p):
        seen = np.zeros((len(unique), f.shape[1]), bool)
        np.logical_or.at(seen, inverse.ravel(), occupied)
        occupied = seen
    return occupied.sum(0)


def apply(fractions, ids, minimum=None):
    """Move unsupported rings to background without redistributing their light.

    The kept indices count signal columns starting at zero, excluding the
    background. The returned array always includes background at column zero.
    """
    if minimum is None:
        minimum = minimum_pmts()
    f = np.asarray(fractions)
    if f.ndim != 2 or f.shape[1] == 0:
        raise ValueError("The background column is required")
    counts = counts_by_column(f[:, 1:], ids)
    valid = counts >= minimum
    note = dict(
        counts=counts.tolist(), kept=np.flatnonzero(valid).tolist(), removed=int((~valid).sum())
    )
    if valid.all():
        return f, note
    x = f[:, 1:]
    now = np.column_stack((f[:, 0] + x[:, ~valid].sum(1), x[:, valid]))
    if not np.allclose(now.sum(1), 1.0, atol=1.0e-10, rtol=0.0):
        raise ValueError("PMT charge was not conserved")
    return now, note
