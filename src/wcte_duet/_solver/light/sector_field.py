"""Independent search for the incoming trajectory using azimuthal cross-prediction.
Only the final hypothesis comparison sees the existing partition. Distances are cm.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from functools import lru_cache
from ..beam.beam_kink import water
from ..beam.beam_profile import response


@lru_cache(2)
def bank(beam):
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix

    grid, L, R, rev = response(beam)
    P = grid.T.astype(float) ** 2
    xyz = water(beam)[0]
    x, y, z = xyz.T
    n = len(x)
    u = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    d, h = cKDTree(u).query(u, k=49)
    kernel = np.exp(-0.5 * (d[:, 1:] / d[:, 24, None]) ** 2)
    kernel /= kernel.sum(1)[:, None]
    K = csr_matrix((kernel.ravel(), (h[:, 1:].ravel(), np.repeat(np.arange(n), 48))), shape=(n, n))
    phi = np.arctan2(y, x)
    j = ((phi + np.pi) * 4 / np.pi).astype(int) % 8
    V = np.eye(8)[j]
    return P, L, R, rev, K, phi, V, j


def infer(ids, q, times, beam):
    if beam == "muon" or len(q) < minimum_pmts():
        return
    P, L, R, rev, K, phi, V, j = bank(beam)
    ix = rev[ids]
    n = len(V)
    W = np.minimum(q, 2.0)
    w = np.bincount(ix, weights=W, minlength=n)
    m = w.sum()
    if m < minimum_pmts():
        return
    # Estimate a smooth background from other receivers. Iterate subtraction of
    # the best finite beam image before asking if the background still explains it.
    h = w > 0
    base = 0.9 * (K @ w) + 0.1 * m / n
    # Variance-stabilized contrast against the angular background.
    a = (np.sqrt(w) - np.sqrt(base)) @ np.sqrt(P.T)

    def top(mask, num):
        return np.flatnonzero(mask)[np.argsort(a[mask])[-num:]]

    sel = np.unique(
        np.r_[top(L > 0, 36), top(L <= 24, 20), top((L > 24) & (L <= 64), 12), top(L > 64, 12)]
    )
    p = P[sel][:, h]
    # Leave one azimuthal sector out. Profile source fraction on the other seven.
    # Evaluate sector probabilities conditionally on total observed charge.
    mix = np.sin(np.pi * (np.arange(12) + 0.5) / 24) ** 2

    for it in range(2):
        alt = base[h] / m
        ll = np.log1p(mix[None, :, None] * (p[:, None, :] / alt - 1.0))
        gain = ll @ (w[h, None] * V[h])
        total = gain.sum(2, keepdims=True)
        minus = total - gain
        best = minus.reshape(-1, 8).argmax(0)
        votes = gain.reshape(-1, 8)[best, np.arange(8)]
        # Use the actual held-out sector scores and a robust consistency test.
        a0, b0 = np.unravel_index(total[:, :, 0].argmax(), total.shape[:2])
        t = sel[a0]
        f = mix[b0]
        pred = p[a0] * f / (p[a0] * f + (1.0 - f) * alt)
        left = w.copy()
        left[h] *= 1.0 - pred
        if it == 0:
            base = (0.9 * (K @ left) + 0.1 * left.sum() / n) * (m / left.sum())
    z = np.zeros(n)
    z[h] = pred
    # Timing at the illuminated aperture. Most of the shift with emission depth
    # cancels on the cone. Centre the clock robustly on the proposed photons.
    xyz, _, _, ran, _, theta = water(beam)
    mid = 0.5 * L[t]
    g = np.interp(R[t] - mid, ran, theta)
    tof = (
        np.linalg.norm(xyz[ix] - [0.0, 0.0, mid], axis=1) * 1.388 + mid * 1.344 * np.cos(g)
    ) / 29.9792458
    dt = times - tof
    order = np.argsort(dt)
    w0 = z[ix] * W
    if w0.sum() < 1.0e-10:
        return
    dt -= dt[order[np.searchsorted(np.cumsum(w0[order]), 0.5 * w0.sum())]]
    ratio = np.exp(-0.5 * (dt / 1.7) ** 2) * 15.0 / (np.sqrt(2 * np.pi) * 1.7)
    # Timing is only used for rejecting implausible arrivals, since competing
    # prompt sources also have peaked time distributions.
    a = z[ix]
    ratio = np.minimum(1.0, ratio)
    post = ratio * a / np.maximum(1.0e-18, ratio * a + 1.0 - a)
    direct = post > 0.5
    mass = (post * W).sum()
    strong = len(np.unique(ids[direct]))
    if strong < minimum_pmts() or mass < 1.0e-7:
        return
    variation = abs((W * post) @ np.exp(1j * phi[ix])) / mass
    penalty = 3.0 * np.log(m)
    return post, dict(
        gain=float(2.0 * votes.sum()),
        sectors=int((votes > 0).sum()),
        stable=float(2.0 * (votes.sum() - votes.max())),
        penalty=float(penalty),
        pmts=strong,
        asym=float(variation),
        depth=float(L[t]),
        rng=float(R[t]),
    )


def alternatives(F, b, q, ids, test):
    if test is None or not b:
        return {}
    post, rec = test
    if rec["gain"] <= rec["penalty"] or rec["sectors"] < 4:
        return {}
    w = np.minimum(q, 2.0)
    u = w * post
    y = w @ F
    v = u @ F
    A = u.sum()
    overlap = 2.0 * v / np.maximum(1.0e-12, A + y)
    overlap[0] = 0.0
    j = int(overlap.argmax())
    if j == 0:
        return {}
    decisions = {}
    stable = rec["stable"] > rec["penalty"] and rec["sectors"] >= 6 and rec["asym"] < 0.5
    if j != b:
        decisions["retag"] = (F, j)
        if stable and overlap[j] > 2 * overlap[b]:
            decisions["confirm"] = (F, j)
    orig = F[:, b]

    def valid(G):
        return all(len(np.unique(ids[f > 1.0e-10])) >= minimum_pmts() for f in G[:, 1:].T)

    # If a single prior column is a poor account of the independent source, a
    # joint source hypothesis can coexist with all of the earlier ones.
    residual = F * (1.0 - post[:, None])
    if (
        stable
        and overlap[j] < 0.5
        and len(np.unique(ids[(residual[:, j] > 0.5)])) >= minimum_pmts()
    ):
        G = np.column_stack((residual, post))
        if valid(G):
            decisions["new"] = (G, F.shape[1])
    # Keep the prior group where it has a physical overlap. Add missing light
    # only where the new fit and the remainder of the detector agree strongly.
    if stable:
        if j != b and overlap[j] > 2 * overlap[b]:
            decisions["consensus"] = (F, j)
        elif "new" in decisions:
            decisions["consensus"] = decisions["new"]
        for name, signal in [
            ("replace", post),
            ("rescue", np.where(post > 0.95, np.maximum(orig, post), orig)),
            ("reject", np.where(post < 0.05, np.minimum(orig, post), orig)),
        ]:
            delta = signal - orig
            if np.max(abs(delta), initial=0.0) < 1.0e-10:
                continue
            z = np.maximum(delta, 0.0) / np.maximum(1.0e-12, 1.0 - orig)
            G = F * (1.0 - z[:, None])
            G[:, 0] += np.maximum(0.0, -delta)
            G[:, b] = signal
            if valid(G):
                decisions[name] = (G, b)
    return decisions
