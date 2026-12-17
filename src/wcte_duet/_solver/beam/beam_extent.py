"""Conditional optical endpoint fit. Reuse the measured incident column.
All 1843 receiver positions enter the template normalization, including unlit tubes.
"""

from functools import lru_cache
import numpy as np
from .beam_profile import response


@lru_cache(2)
def library(beam):
    g, L, R, rev = response(beam)
    # A grid uniform in the incidence rate parameter, with endpoints avoided.
    f = np.sin(np.pi * (np.arange(7) + 0.5) / 14.0) ** 2
    n = len(g)
    # Log of density relative to uniform illumination. The contrast has an
    # analytic normalization because all template intensities sum to one.
    log = np.stack([np.log((1.0 - b) * n * g * g + b) for b in f], axis=2)
    values, idx = np.unique(L, return_inverse=True)
    return np.ascontiguousarray(log.reshape(n, -1)), L, values, idx, rev


def estimate(ids, q, F, tag, beam):
    if not tag or beam == "muon":
        return
    log, L, v, index, rev = library(beam)
    i = rev[ids]
    if np.any(i < 0):
        raise ValueError("unknown receiver")
    b = F[:, tag]
    W = np.stack(
        [
            np.bincount(i, weights=b * wt, minlength=len(log))
            for wt in (q, np.minimum(q, 2.0), np.ones_like(q))
        ]
    ).astype(np.float32)
    # Keep raw, capped and one-vote-per-digit fits separate. The latter two
    # serve as robustness checks against high-occupancy channels.
    score = (W @ log).reshape(3, len(L), -1).astype(float)
    out = {}
    for name, s in zip(("raw", "capped", "occupancy"), score):
        likelihood = np.exp(s - s.max()).sum(1)
        law = np.bincount(index, weights=likelihood)
        law /= law.sum()
        mass = np.convolve(law, np.ones(5), mode="same")
        cdf = np.cumsum(law)
        lower, median, upper = np.interp([0.16, 0.50, 0.84], np.r_[0, cdf], np.r_[v[0] - 2, v + 2])
        j = int(np.argmax(mass))
        out[name] = dict(
            mode=float(L[s.max(1).argmax()]),
            median=float(median),
            mean=float(law @ v),
            peak=float(v[j]),
            mass=float(mass[j]),
            lower=float(lower),
            upper=float(upper),
        )
    return out
