"""Reconcile two optical partitions of exactly the same prompt digits.
H carries the incident group and tests for connected charged paths. I
also includes displaced candidates. Never add a second copy of a group.
Use fractional light from the unassigned share only for new groups.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from ..sharing.secondary_budget import occupancy


def residual(ids, q, H, b, I, t):
    w = np.minimum(2.0, q)
    A = H[:, 1:]
    B = I[:, 1:]
    a = w @ A
    c = w @ B
    ov = np.einsum("i,ijk->jk", w, np.minimum(A[:, :, None], B[:, None, :]))
    dice = 2.0 * ov / np.maximum(0.001, a[:, None] + c[None, :])
    # One-to-one agreement. Incoming tags from both procedures identify
    # a common start, even when they disagree about the end of that start.
    Z = dice.copy()
    if b and t:
        Z[b - 1, t - 1] += 2.0
    j, k = linear_sum_assignment(-Z)
    keep = set(k[Z[j, k] >= 0.5].tolist())
    if t:
        keep.add(t - 1)
    ix = [h for h in range(len(c)) if h not in keep]
    if not ix:
        return [], np.empty((len(q), 0))
    # A column already covered in more than one assigned group is still
    # consumed. Split the remaining capacity proportionately if needed.
    X = B[:, ix]
    cap = np.maximum(H[:, 0], 0.0)
    Y = X * np.minimum(1.0, cap / np.maximum(1.0e-12, X.sum(1)))[:, None]
    rows = []
    for h, l in enumerate(ix):
        y = Y[:, h]
        size = float(c[l])
        n, s, p = occupancy(ids, q, y)
        rows.append(
            dict(
                col=l + 1,
                charge=q @ y,
                mass=w @ y,
                retained=w @ y / max(0.001, size),
                independent=w @ np.maximum(0.0, X[:, h] + H[:, 0] - 1.0) / max(0.001, size),
                agree=dice[:, l].max(initial=0.0),
                covered=(ov[:, l] / max(0.001, size)).max(initial=0.0),
                support=len(np.unique(ids[y > 1.0e-10])),
                effective=n,
                sd=s,
                qualify=p,
            )
        )
    return rows, Y
