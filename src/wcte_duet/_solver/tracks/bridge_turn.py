"""Does the assigned pair require an abrupt turn?
Conditional angular intensity comparison at a measured junction. The continuous
alternative uses the minimum integrated squared curvature interpolating both
chord directions, subject to a shared tangent. All lengths are cm.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..beam.beam_kink import water
from .turn_precision import table


def statistic(A, beam):
    # Test single surviving pion turns that could represent a continuing track.
    if (
        beam != "pion"
        or len(A["turns"]) != 1
        or len(A["tests"]) != 1
        or not A["first_turn_retained"]
    ):
        return {}
    t = A["tests"][0]
    e = A["turns"][0]
    if not t["continuous"] or t["radius2"] >= 4.0 * np.log(t["n_eff"]):
        return {}
    a, b = e["left"], e["right"]
    G = A["groups"]
    F = G["fractions"]
    q = G["charges"]
    ids = G["pmt_ids"]
    pos, norm, rev, ran, var, theta = water(beam)
    loc = rev[ids]
    assert np.min(loc) >= 0
    Q = q * (F[:, a] + F[:, b])
    w = np.bincount(loc, weights=Q, minlength=len(pos))
    obs = np.minimum(w, 2.0)
    nz = obs > 1.0e-10
    ne = obs.sum()
    origin = np.array(e["vertex_cm"]) - [0.0, -42.476249695, -134.8763]
    U = np.array([e["incoming"], e["outgoing"]])
    U /= np.linalg.norm(U, axis=1)[:, None]
    L = np.array([t["length"], t["out_cm"]])
    T = np.array([t["theta_in"], t["theta_out"]])
    mid = float(np.interp(T.mean(), theta, ran))
    c = table(beam)
    if min(*L, mid) <= 0 or ne < minimum_pmts():
        return {}
    # Diffusion of the chord relative to the tangent at the join.
    v = (np.arange(32) + 0.5) / 32.0
    depth = mid + np.array([1.0, -1.0])[:, None] * L[:, None] * v
    V = L * np.mean(np.interp(depth, c[1], c[3]) * (1.0 - v) ** 2, axis=1)
    tangent = (U.T @ (1 / V)) / np.sum(1 / V)
    # A common depth offset of the curve, along the mean direction, can be
    # mimicked by a small common offset in cone opening. Profile that offset
    # and total non-direct share under each hypothesis.
    pos = pos - origin
    rr = (pos**2).sum(1)
    dot = (pos * norm).sum(1)
    x = (np.arange(12) + 0.5) / 12.0
    offset = x[None, :] * L[:, None] * np.array([-1.0, 1.0])[:, None]
    opening = np.interp(mid - offset, ran, theta)
    width = (np.abs(np.interp(mid - offset, ran, var) - np.interp(mid, ran, var)) * 0.25).reshape(
        -1, 1
    )
    proj = U[:, None, :]
    grid = np.linspace(-0.020, 0.020, 5)
    eta = np.array([0.02, 0.05, 0.10, 0.20, 0.35, 0.55])

    def score(smooth):
        # d(s) = d0 + (chord - d0)(3s-1.5s^2), with zero curvature
        # at the far end. The integral over the arm is its measured chord.
        s = x[None, :, None]
        J = tangent[None, None, :] if smooth else proj
        d = J + (proj - J) * (3 * s - 1.5 * s * s)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        center = offset[:, :, None] * (J + (proj - J) * (1.5 * s - 0.5 * s * s))
        C = center.reshape(-1, 3)
        d = d.reshape(-1, 3)
        r2 = np.maximum(1.0e-7, rr[None, :] + (C**2).sum(1)[:, None] - 2.0 * C @ pos.T)
        r = np.sqrt(r2)
        cos = (d @ pos.T - (C * d).sum(1)[:, None]) / r
        inc = np.maximum(0.0, C @ norm.T - dot[None, :]) / (r * r2)
        sig2 = 0.020**2 + width + 1.925**2 / r2
        gap = np.arccos(np.clip(cos, -1.0, 1.0)) - opening.reshape(-1, 1)
        A = inc * (np.sin(opening) * L[:, None]).reshape(-1, 1) / np.sqrt(sig2)
        best = -1.0e100
        for u in grid:
            B = (A * np.exp(-0.5 * (gap - u) ** 2 / sig2)).sum(0)
            p = B[nz] / max(1.0e-14, B.sum())
            ll = 2.0 * np.log((1.0 - eta[:, None]) * p[None, :] + eta[:, None] / len(pos)) @ obs[nz]
            best = max(best, float(ll.max() - (u / 0.020) ** 2))
        return best

    gap = score(False) - score(True)
    return dict(
        gap=gap,
        sq=t["radius2"],
        logn=float(np.log(ne)),
        col=int(b),
        angle=float(e["angle_deg"]),
        score=float(e["score"]),
    )


def combine(F, b, col):
    assert b and b != col
    z = np.delete(F, col, axis=1)
    j = b - int(col < b)
    z[:, j] += F[:, col]
    assert np.allclose(z.sum(1), 1.0, rtol=0.0, atol=1.0e-9)
    return z, j
