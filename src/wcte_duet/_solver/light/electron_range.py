"""Independent electron range check, from the creation point to Cherenkov threshold.

Compare the fraction of the observed light produced before reaching the
30 MeV analysis margin, integrating over competing path lengths.
"""

from ..sharing.electron_arc import Arc, X0, NG, C, GAIN, N, start, median, background
from ..tracks.hinge_rays import project
import numpy as np
from scipy.special import logsumexp

TH = 0.511 * (1.0 / np.sqrt(1.0 - N**-2) - 1.0)
MARGIN = X0 * np.log1p(30.0 / (TH + 2.0 * X0))


def evaluate(P, rev, ids, q, t, frac, t0, slope, L):
    X = P[:, :3]
    loc = rev[ids]
    y = np.bincount(loc, weights=q * frac / GAIN, minlength=len(X)).clip(max=15.0)
    w = np.minimum(q, 2.0) * frac
    Q = X[loc] - [0.0, 0.0, L]
    d = np.linalg.norm(Q, axis=1)
    dt = t - t0 - slope * L - NG * d / C
    wt = w * np.exp(-0.5 * (dt / 2.2) ** 2)
    if wt.sum() < 0.01:
        wt = w
    noise = background(X, y)
    boost = np.zeros(len(P))
    np.maximum.at(boost, loc, 1.55 * np.exp(-0.5 * (dt / 1.75) ** 2))
    idx = np.flatnonzero(y > 0.00001)
    candidates = {}
    for u in start(Q / d[:, None], wt):
        z = Q @ u
        h = np.sqrt(np.maximum(d * d - z * z, 0))
        path = median(z - h / np.sqrt(N * N - 1.0), wt)
        for length in [4.0, 8.0, MARGIN, 16.0, 20.0, 26.0, 35.0, 50.0, 70.0]:
            flight = np.clip(path - 0.5 * length, 0.0, 190.0)
            a = Arc(u, L, flight, length, threshold=TH)
            val = a.fit(P, idx, y, noise, boost[idx], 6)
            if length not in candidates or val > candidates[length][0]:
                candidates[length] = val, a
    outputs = []
    for _, a in candidates.values():
        val = a.fit(P, idx, y, noise, boost[idx], 12)
        # Partition a bin crossing the energy threshold by its visible length.
        # Do not assign late photons to the ring just because the first part is visible.
        a.optical(a.seed)
        from ..sharing.electron_arc import PORT, planes, wall

        a.rays[:, 8] = np.where(
            (((a.rays[:, :3] + PORT) @ planes.T - wall).max(1) > 1.0), 0.0, a.ds
        )
        scale = np.exp(0.38 * a.seed[-1])
        light = project(P, a.rays)[0] * scale
        assert np.allclose(a.prediction, light.sum(0))
        fraction = np.clip((a.extent - MARGIN) / a.ds - np.arange(len(light)), 0.0, 1.0)
        eligible = fraction @ light
        vis = frac * (boost * eligible / (noise + boost * a.prediction))[loc]
        outputs.append((val, a.extent, -np.expm1(-eligible).sum(), vis))
    score = np.array([v[0] for v in outputs]) / 1.2
    # Length sensitivity diagnostic with equal prior weight per trial.
    priors = np.exp(score - logsumexp(score))
    j = np.argmax(score)
    short = logsumexp(score[:3]) - np.log(3.0)
    long = logsumexp(score[3:]) - np.log(len(score) - 3.0)
    vis = np.column_stack([o[3] for o in outputs])
    expected = np.array([o[2] for o in outputs])
    return dict(
        gain=score[j],
        length=outputs[j][1],
        weak=short,
        strong=long,
        net=long - short,
        expected=priors @ expected,
        peak=expected[j],
    ), np.c_[vis @ priors, vis[:, j]]
