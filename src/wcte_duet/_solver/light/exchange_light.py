"""Adjust the incoming charge map at fixed total measured incident PE.
On each PMT, intersect credible ranges under four analytic pulse laws.
Allow an exchange with the unassigned channel only. Scale both sides to
the smaller available PE budget. Neither the tag nor other tracks can move.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from math import fsum


def exchange(t, Y, F, b, ids, q, room, *, exact=False):
    if not b or t is None:
        return {}
    B = F[:, b]
    free = np.maximum(0.0, np.minimum(room, F[:, 0]))
    A = {k: Y[:, i] for i, k in enumerate(t["modes"])}

    def bound(fields):
        lo = np.min([A[h + "_low"] for h in fields], axis=0)
        hi = np.max([A[h + "_high"] for h in fields], axis=0)
        mean0 = np.min([A[h + "_mean"] for h in fields], axis=0)
        mean1 = np.max([A[h + "_mean"] for h in fields], axis=0)
        common = np.min([A[h + "_median"] for h in fields], axis=0)
        possible = np.max([A[h + "_median"] for h in fields], axis=0)
        return dict(
            interval=(lo, hi),
            average=(mean0, mean1),
            median=(common, possible),
            constrained=(lo, mean1),
            limit=(mean0, hi),
            weighted=(lo, possible),
        )

    result = {}
    for group, sample in [
        ("all", ("residual", "full", "counts", "fixed")),
        ("timed", ("residual", "full")),
        ("direct", ("full",)),
        ("spatial", ("residual",)),
    ]:
        for label, (lower, upper) in bound(sample).items():
            # A claim can be made only for measured unassigned PE.
            increase = np.minimum(free, np.maximum(0.0, lower - B))
            decrease = np.maximum(0.0, B - upper)
            if exact:
                # Products are binary64. Sum them without a device-specific
                # vector reduction before dividing the two small PE budgets.
                want = fsum(q * increase)
                give = fsum(q * decrease)
            else:
                want = q @ increase
                give = q @ decrease
            if min(want, give) < 1.0e-7:
                continue
            v = B + increase * min(1.0, give / want) - decrease * min(1.0, want / give)
            assert (
                abs(q @ (B - v)) < 1.0e-8 and v.min() >= -1.0e-10 and np.max(v - B - free) < 1.0e-9
            )
            if len(np.unique(ids[v > 1.0e-10])) < minimum_pmts():
                continue
            result["exchange_" + group + "_" + label] = v
    return result


def apply(F, b, v):
    G = F.copy()
    G[:, 0] += F[:, b] - v
    G[:, b] = v
    assert G.min() >= -1.0e-9 and np.allclose(G.sum(1), 1.0, atol=1.0e-9, rtol=0.0)
    return G, b
