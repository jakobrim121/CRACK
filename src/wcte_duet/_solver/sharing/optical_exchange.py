"""Redistribute light between background and independent optical groups.

An additional image that chiefly occupies unclaimed hadronic light is a
candidate for a bent electron path. This is a shape hypothesis only. No
particle identity, hadronic decision or ring count is changed.
"""

import numpy as np
from ..beam.beam_kink import water
from .companion import clock_at_entry
from .electron_arc import solve


def candidates(H, M, tag, q):
    """Select optical groups with weak overlap with every hadron.

    Overlap is twice the common capped charge divided by the sum of
    the two capped charges. Never consider a tagged incident group.
    """
    w = np.minimum(q, 2.0)
    amounts = w @ H
    for j in range(1, M.shape[1]):
        if j == tag:
            continue
        f = M[:, j]
        total = w @ f
        if total < 5.0:
            continue
        shared = w @ np.minimum(f[:, None], H)
        overlap = 2.0 * shared[1:] / (amounts[1:] + total)
        if shared[0] > 0.5 * total and overlap.max(initial=0.0) < 0.5:
            yield j


def exchange(M, q, columns, probability, intensity):
    """Trade equal PE between each ring and background.

    The groups compete for the same background charge at each PMT.
    Bound their claims by the fitted intensity. Each ring can release
    charge that its trajectory explains poorly, but only to the extent
    it can take the same number of PE back elsewhere.
    """
    odds = probability / np.maximum(1.0e-8, 1.0 - probability)
    free = M[:, 0, None] * odds / (1.0 + odds.sum(1))[:, None]
    draw = np.minimum(free, intensity / np.maximum(q[:, None], 1.0e-6))
    give = M[:, columns] * (1.0 - probability)
    # A reciprocal transfer needs a reliable destination and a poorly
    # explained departure. Weight each side by its own direct-light
    # evidence before matching the two PE budgets. This is a preference
    # for unambiguous transfers, not a second independent observation.
    draw *= probability
    give *= 1.0 - probability
    requested = q @ draw
    available = q @ give
    both = np.minimum(requested, available)
    change = draw * (both / np.maximum(requested, 1.0e-9)) - give * (
        both / np.maximum(available, 1.0e-9)
    )
    result = M.copy()
    result[:, columns] += change
    result[:, 0] -= change.sum(1)
    return result


def refine(ids, q, t, sp, H, b, M, u):
    """Fit independent alternatives and exchange light simultaneously."""
    if not b:
        return M, ()
    indices = list(candidates(H, M, u, q))
    if not indices:
        return M, ()
    entry = clock_at_entry(sp, ids, q, t, H, b)
    if entry is None:
        return M, ()
    depth, slope, clock = entry
    pos, norm, rev, *_ = water(sp)
    P = np.c_[pos, norm]
    fields = []
    accepted = []
    for j in indices:
        stats, field = solve(P, rev, ids, q, t, M[:, j], clock, slope, depth)
        # This penalized likelihood gain is a screening value, not a
        # calibrated probability for an electron.
        if stats["gain"] > np.log(19.0):
            fields.append(field)
            accepted.append(j)
    if not fields:
        return M, ()
    p, light = np.stack(fields, axis=1).transpose(2, 0, 1)
    return exchange(M, q, accepted, p, light), tuple(accepted)
