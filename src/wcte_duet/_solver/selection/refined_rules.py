"""Duet II.1. Conditional charge updates following the Duet II tag.
Keep the two counts and the complete in-flight decision.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..light.photon_residue import X0


def beam(F, b, S, j, ids, q, entrance):
    if not b or j != b or not entrance or S.shape[1] > 4 or not np.array_equal(F[:, b], S[:, j]):
        return F
    z, Y = entrance
    # Require evidence at the port and a direct component between
    # half the assignment and one gain-prior width below unity.
    if (
        z["added"]
        or not z["weights"]
        or z["field"] > z["observed"]
        or not (
            z["robust"] > np.log(19.0)
            and min(z["entry"], z["longer"]) > 0.0
            and 0.5 < z["near"] < 0.85
            and z["angle"] < 6.0
            and z["pull"] < 2.0
            and z["timing"] < 4.0
        )
    ):
        return F
    _, direct, wide, p = Y.T
    a = F[:, b]
    pool = F[:, 0] + a
    diff = pool * p - a
    add = np.maximum(diff, 0.0)
    f = np.maximum(-diff, 0.0) * (1.0 - wide)
    if z["earlyFrac"] < 0.5:
        # Missing majority at entry. Give credit to either the predicted
        # core or a co-located diffuse return. Both must disagree to release.
        e = add * (1.0 - (1.0 - p) * (1.0 - wide))
        delta = 0.5 * (e - f * (1.0 - p))
    else:
        # Already connected to the port. Move only high-odds fractions.
        # Downweight any removal for a pulse below mean observed charge.
        rel = np.minimum(1.0, q / max(0.01, q.mean()))
        delta = 0.75 * (add * (p > 0.75) - f * (p < 0.25) * rel)
    y = np.minimum(pool, np.maximum(0.0, a + delta))
    if np.array_equal(y, a) or len(np.unique(ids[y > 1.0e-10])) < minimum_pmts():
        return F
    G = F.copy()
    G[:, b] = y
    G[:, 0] = np.maximum(0.0, F[:, 0] + a - y)
    return G


def shower(G, u, I, ids, showers):
    if not u or not showers:
        return G
    z, Y = showers
    j = np.asarray([x["col"] for x in z["rows"]])
    length = np.asarray([x["length"] for x in z["rows"]])
    d = np.asarray([x["d"] for x in z["rows"]])
    if not np.any(length >= X0):
        return G
    core, _, _, _, clock = np.hsplit(Y, 5)
    old = I[:, j]
    total = old.sum(1) + I[:, 0]
    pred = total[:, None] * (core * clock)
    # A track longer than a radiation length can absorb nearby shower
    # light at the same vertex. Interpolate between overlap and growth.
    # For an isolated start the growth term dominates.
    f = np.where(length < X0, 1.0, d / (d + X0))
    y = f * np.maximum(old, pred) + (1.0 - f) * np.sqrt(old * pred)
    y *= np.minimum(1.0, total / np.maximum(1.0e-12, y.sum(1)))[:, None]
    active = j != u
    h = j[active]
    if not len(h):
        return G
    pooled = G[:, 0] + G[:, h].sum(1)
    y = (0.5 * y + 0.5 * old)[:, active].copy()
    y *= np.minimum(1.0, pooled / np.maximum(1.0e-12, y.sum(1)))[:, None]
    if any(len(np.unique(ids[a > 1.0e-10])) < minimum_pmts() for a in y.T):
        return G
    P = G.copy()
    P[:, h] = y
    P[:, 0] = np.maximum(0.0, pooled - y.sum(1))
    assert np.array_equal(P[:, u], G[:, u])
    return P
