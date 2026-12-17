"""Duet II. Same measured digits, multiplicities and flight decisions.
The beam and full readouts are two views of the same light. A tag correction
never removes the small neighbouring component. Lengths in cm.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from scipy.optimize import linear_sum_assignment

PITCH = 7.9883


def primary(H, b, S, a, ids, stitch=None, entrance=None):
    if not b:
        return H, b
    # Both charge and full-pulse tests must favour an unbroken beam.
    # Allow retagging only if the nominal split is within two PMT pitches
    # and the other piece carries more capped charge.
    support = []
    if stitch:
        for r in stitch[0]["rows"]:
            if (
                r["assigned"] < 2.0 * PITCH
                and r["right"] > r["left"]
                and r["prob"] > np.log(19.0)
                and min(r["pe_held"], r["area_held"]) > 0.0
                and min(r["before"], r["next"]) > 0.5
                and abs(r["delay"]) < 1.0
                and r["rms"] < 2.0
                and r["shape"] > 0.70
                and r["coverage"] > 0.5
            ):
                loss = max(r["logbf"], r["all_logbf"])
                if loss <= 0.0:
                    support.append((loss, r["j"]))
    if support:
        return H, min(support)[1]
    # Restore only light compatible with the entrance in the case of an
    # observed deficit. Non-beam columns are outside the available pool.
    if not entrance or S.shape[1] > 4 or a != b or not np.array_equal(S[:, a], H[:, b]):
        return H, b
    z, Y = entrance
    if (
        z["added"]
        or not z["weights"]
        or z["field"] <= z["observed"]
        or not (
            z["robust"] > np.log(19.0)
            and min(z["entry"], z["longer"]) > 0.0
            and z["near"] > 0.5
            and z["angle"] < 6.0
            and z["pull"] < 2.0
            and z["timing"] < 4.0
        )
    ):
        return H, b
    _, direct, halo, p = Y.T
    A = H[:, b]
    pool = A + H[:, 0]
    diff = pool * p - A
    dx = np.maximum(diff, 0.0) * (p >= 0.5) + np.minimum(diff, 0.0) * (1.0 - halo)
    y = np.minimum(pool, np.maximum(0.0, A + 0.5 * dx))
    if np.array_equal(y, A) or len(np.unique(ids[y > 1.0e-10])) < minimum_pmts():
        return H, b
    G = H.copy()
    G[:, b] = y
    G[:, 0] = np.maximum(0.0, H[:, 0] + (A - y))
    return G, b


def expand(I, showers):
    if not showers:
        return I
    z, Y = showers
    core, _, _, _, timing = np.hsplit(Y, 5)
    j = np.array([s["col"] for s in z["rows"]])
    old = I[:, j]
    pool = I[:, 0] + old.sum(1)
    y = np.maximum(old, pool[:, None] * (core * timing))
    y *= np.minimum(1.0, pool / np.maximum(1.0e-12, y.sum(1)))[:, None]
    val = 0.5 * y + 0.5 * old
    E = I.copy()
    E[:, j] = val
    E[:, 0] = np.maximum(0.0, pool - val.sum(1))
    return E


def combined(H, b, I, t, ids, q, showers=None):
    if not b or not t or H.shape[1] > I.shape[1]:
        return I, t
    if b == t and np.array_equal(H, I) and not showers:
        return I, t
    w = np.minimum(q, 2.0)
    h = H.shape[1] - 1
    n = I.shape[1] - 1
    A = H[:, 1:]
    B = I[:, 1:]
    ov = w @ np.minimum(A[:, :, None], B[:, None, :]).reshape(len(w), -1)
    d = 2.0 * ov.reshape(h, n) / np.maximum(0.001, (w @ A)[:, None] + (w @ B)[None, :])
    u = int(d[b - 1].argmax()) + 1
    if d[b - 1, u - 1] <= 0.5 or d[b - 1, t - 1] >= 0.5:
        u = t
    D = d.copy()
    D[b - 1, u - 1] += 2.0
    j, l = linear_sum_assignment(-D)
    ok = (j != b - 1) & (d[j, l] >= 0.5)
    jj = j[ok] + 1
    ll = l[ok] + 1
    # Photons consistent with a displaced, scattered EM track compete for
    # available charge first. Hedge the beam extent between two estimates
    # when the full readout has extra tracks. Never shrink a beam solely
    # because exactly the same number of candidates was fitted two ways.
    E = expand(I, showers)
    prev = E[:, u]
    first = H[:, b]
    room = E[:, 0] + prev
    y = prev + np.where(first > prev, 1.0, 0.5 if h < n else 0.0) * (np.minimum(room, first) - prev)
    G = E.copy()
    G[:, u] = y
    G[:, 0] = np.maximum(0.0, E[:, 0] + (prev - y))
    if len(ll):
        a = G[:, ll]
        opt = np.maximum(H[:, jj], a)
        pool = G[:, 0] + a.sum(1)
        y = opt * np.minimum(1.0, pool / np.maximum(0.00001, opt.sum(1)))[:, None]
        G[:, ll] = a + (y - a)
        G[:, 0] = np.maximum(0.0, G[:, 0] - (G[:, ll] - a).sum(1))
    if any(len(np.unique(ids[x > 1.0e-10])) < minimum_pmts() for x in G[:, 1:].T):
        return I, t
    return G, u
