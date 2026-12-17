"""Test local recovery of missing direct light from the unassigned column only.
The rest of the ring partition stays intact. This routine does not use truth.
"""

import numpy as np
from ..beam.beam_kink import water
from ..beam.incident_tail import attribution as patch
from functools import lru_cache


@lru_cache(2)
def neighbours(beam):
    from .. import detector_profile

    if detector_profile.is_data():
        from scipy.spatial import cKDTree

        pos = water(beam)[0]
        # physical neighbours on the surveyed detector (independent of the pulse field)
        return cKDTree(pos).query(pos, k=min(9, len(pos)))[1][:, 1:]
    from ..survey_lookup import lookup

    return lookup()["positions"]


def attribution(ids, q, times, F, tag, beam):
    if not tag or beam == "muon":
        return
    estimate = patch(ids, q, F, tag, beam)
    if estimate is None:
        return
    options, summary = estimate
    clean = options[2]
    original = F[:, tag]
    aff, L, R = summary
    pos, norm, rev, ran, var, theta = water(beam)
    loc = rev[ids]
    m = len(pos)
    x, y, z = pos.T
    r = np.hypot(x, y)
    t = np.arange(1.0, L, 2.0)[:, None]
    D = np.maximum(1.0e-3, np.hypot(r, z - t))
    uz = (z - t) / D
    G = np.interp(R - t, ran, theta)
    # The charged-particle flight time is the integral of n cos(theta)/c.
    invb = 1.344 * np.cos(G)
    tof = (2.0 * np.cumsum(invb, axis=0) - invb + 1.388 * D) / 29.9792458
    V = np.interp(R, ran, var) - np.interp(R - t, ran, var)
    width2 = (
        0.020**2 + (1.925**2 + 2.0**2) / D**2 + V * (1.0 + uz * t / D + (uz * t / D) ** 2 / 3.0)
    )
    gap = np.arctan2(r, z - t) - G
    hit = np.maximum(0.0, -((z - t) * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1])) / D**3
    H = np.sin(G) * hit * np.exp(-0.5 * gap**2 / width2) / np.sqrt(width2)
    prob = H.sum(0)
    Hdirect = prob / np.maximum(1.0e-22, prob.sum())
    pred = (tof * H).sum(0) / np.maximum(prob, 1.0e-22)
    residual = times - pred[loc]
    W = np.minimum(2.0, q)
    w0 = W * clean
    weight = w0 * (m * Hdirect[loc] > 1.0)
    if weight.sum() == 0:
        return np.stack([original, clean, clean, clean]), summary
    order = np.argsort(residual)
    offset = residual[order[np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())]]
    dt = residual - offset
    time_ok = np.exp(-0.5 * (dt / 1.7) ** 2)
    # Compare direct timing to a uniform 15 ns gate, and direct density to
    # a diffuse component normalized to the full prompt cluster.
    strength = Hdirect[loc] * w0.sum()
    signal = strength * time_ok / (1.7 * np.sqrt(2.0 * np.pi))
    background = max(1.0, W.sum() - w0.sum()) / (15.0 * m)
    p = signal / (signal + background)
    N = neighbours(beam)[loc]

    def sums(v):
        return np.bincount(loc, weights=v, minlength=m)[N].sum(1)

    # Exclude the current receiver from each spatial vote.
    own = sums(w0 * time_ok)
    rival = sums((1.0 - original) * W * time_ok)
    share = (own + 0.5) / (own + rival + 1.0)
    # The first two columns isolate the effect of retrieval with and without
    # background suppression. The last two test local voting and soft weights.
    plausible = (p > 0.5) & (share > 0.5) & (own >= 2.0)
    room = F[:, 0]
    values = np.stack(
        [
            original + room * plausible,
            clean + room * plausible,
            clean + room * plausible * (own > 3.0 * rival) * (p > 0.95),
            clean + room * p * share,
        ]
    )
    return values, summary
