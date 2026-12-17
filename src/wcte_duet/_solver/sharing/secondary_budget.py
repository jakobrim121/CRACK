"""Energy-conserving alternative to an arbitrarily short, straight electron.
Input lengths are cm, energies MeV, rates mean detected photoelectrons.
A first-order transport integral. Compare different energy splits without
assigning truth type to any hit. The profile includes unlit tubes.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..tracks.parallax_track import electron, chart, unit, weighted, SAT
from ..tracks.channel_track import strength
from ..light.photon_residue import X0, fields
from .pe_sharing import posterior, config


def fields_e(R, x, U, depth, L):
    # L is the range of the leading charge to a very low energy under
    # dE/dx = -2 MeV/cm - E/X0. At a wall only the luminous part counts.
    # For a short range, include finite scattering even if the preferred
    # opening angle has very little width.
    L = np.atleast_1d(L)
    depth = np.atleast_1d(depth)
    K = 2.0 * X0 * np.expm1(L / X0)
    core, travel = electron(R, U, depth, L, np.ones(len(L)))
    # If L is longer than the path in water, only energy radiated inside
    # the vessel can feed secondary electrons. Preserve the leading charge
    # term completely, use the softer transport table for the secondaries.
    rem = 2.0 * X0 * np.expm1(np.maximum(0.0, L - travel) / X0)
    radiated = np.maximum(0.0, K - rem - 2.0 * travel)
    s = depth + travel / 3.0
    halo = np.zeros_like(core)
    # Fold secondaries over the conversion displacement for a thin and
    # thick radiator. An 80 MeV template describes two 40 MeV electrons.
    for f, w in ((0.35, 0.55), (1.6, 0.45)):
        diffuse, _ = fields(x, R[5], R[4], U, s + f * X0, 80.0)
        halo += diffuse * w * (radiated[:, None] / 80.0)
    return core + halo, core, K, travel, radiated


def profile(R, x, U, weights, y, B, start=None):
    ix = weights > 1.0e-10
    if not ix.any():
        return
    w = weights[ix] / weights[ix].sum()
    U = np.asarray(U)
    if start is not None:
        U = np.vstack([start[1], U])
    z = U @ R[0][ix].T
    rho = np.sqrt(np.maximum(0.0, R[2][ix] ** 2 - z * z))
    pos = z - rho / np.tan(SAT)
    offset = np.maximum(0.0, weighted(pos, w, 0.10))
    span = np.clip(weighted(pos, w, 0.90) - offset, 2.0, 2.5 * X0)
    best = None

    def evaluate(u, d, L):
        nonlocal best
        obs, C, K, t, rad = fields_e(R, x, u, d, L)
        alt = np.vstack((obs, 2.0 * obs))
        ell, amp = strength(alt, y, B, 0.80, 1.20)
        h = ell.argmax()
        j = h % len(L)
        m = 1 + int(h >= len(L))
        if ell[h] > 0 and (best is None or ell[h] > best[0]):
            best = ell[h], u[j], d[j], L[j], m, amp[h], t[j], m * K[j], m * rad[j], amp[h] * alt[h]

    d = np.hstack([offset, np.zeros_like(offset), offset, offset, offset])
    l = np.hstack([span, span + offset, 0.5 * span, 0.25 * span, 1.5 * span])
    u = np.tile(U, (5, 1))
    if start is not None:
        u = np.vstack([u, start[1]])
        l = np.r_[l, start[3]]
        d = np.r_[d, start[2]]
    evaluate(u, d, np.clip(l, 1.0, 2.5 * X0))
    # Wide low-energy electron cones give a poor depth estimate from
    # angular quantiles. Seed their physical ranges independently.
    d = np.array([0.0, 0.25, 0.75, 1.5, 2.5]) * X0
    span = np.array([3.0, 6.0, 12.0, 24.0, 48.0])
    evaluate(
        np.repeat(U[-1:], len(span) * len(d), axis=0),
        np.repeat(d, len(span)),
        np.tile(span, len(d)),
    )
    if not best:
        return
    J = np.vstack((np.eye(4), -np.eye(4)))
    for step in (0.076, 0.040, 0.022, 0.011, 0.005, 0.0025):
        _, u, d, L, *_ = best
        ds = step * max(45.0, float(w @ R[2][ix]))
        evaluate(
            unit(u + step * J[:, :2] @ chart(u)),
            np.maximum(0.0, d + ds * J[:, 2]),
            np.clip(L + J[:, 3] * min(ds, 0.4 * L), 1.0, 2.5 * X0),
        )
    return best


def occupancy(i, q, share):
    # Conditional on observed gain, integrate over unknown PE count.
    # Given n photons and track fraction p, P(no PE from track)=(1-p)^n.
    # Suppress repeat identifiers by multiplying no-PE probabilities.
    p = np.clip(share, 0.0, 1.0)
    q = np.asarray(q)
    ix = (p > 1.0e-9) & (q > 0)
    i = i[ix]
    q = q[ix]
    p = p[ix]
    if not len(i):
        return 0.0, 0.0, 0.0
    n = q / config()["mean_charge_per_photon"]
    P = (1.0 - p) ** np.maximum(1.0, n)
    small = n < 13.0
    if small.any():
        a = posterior(q[small])
        P[small] = np.sum(a * (1.0 - p[small, None]) ** np.arange(1, a.shape[1] + 1), 1)
    ind = np.unique(i, return_inverse=True)[1].ravel()
    miss = np.ones(int(ind.max()) + 1)
    np.multiply.at(miss, ind, np.clip(P, 0.0, 1.0))
    hit = 1.0 - miss
    # Distribution below the support threshold, one distinct PMT per trial.
    minimum = minimum_pmts()
    if minimum > hit.size:
        return hit.sum(), np.sqrt(miss @ hit), 0.0
    v = np.zeros(minimum)
    v[0] = 1.0
    for z in hit:
        v[1:] = v[1:] * (1.0 - z) + v[:-1] * z
        v[0] *= 1.0 - z
    return hit.sum(), np.sqrt(miss @ hit), np.clip(1.0 - v.sum(), 0.0, 1.0)
