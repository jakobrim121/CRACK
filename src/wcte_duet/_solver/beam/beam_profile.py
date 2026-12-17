"""Independent optical estimate of the incident column and its visible extent.
The only event inputs are measured charge fractions, PMT IDs and beam species.
The source is constrained to the surveyed entry axis. No beam energy prior.
"""

from functools import lru_cache
from .. import detector_profile
import numpy as np
from ..beam_material import stopping, scattering_power
from .incident import channel_positions


@lru_cache(2)
def response(beam):
    mass = {"pion": 139.57039, "proton": 938.27208816}[beam]
    n = 1.344
    lower = mass * (1 / np.sqrt(1 - n**-2) - 1) + 30.0
    # A grid of residual water ranges, extended approximately logarithmically beyond the detector.
    Energy = np.geomspace(lower, 3000.0, 4097)
    mid = (Energy[1:] + Energy[:-1]) / 2
    dmm = np.diff(Energy) / stopping(mid, mass)
    distance_cm = np.r_[0, np.cumsum(dmm)] * 0.1
    variance = np.r_[0, np.cumsum(scattering_power(mid, mass) * dmm)]
    geom = detector_profile.tubes()
    ids = geom[:, 1].astype(int) * 100 + geom[:, 2].astype(int) - 1
    centers = channel_positions()[ids]
    axis = geom[:, 6:9]
    # Line integral of Frank-Tamm emission. Gaussian marginal over projected angular diffusion,
    # finite aperture and photocathode positions, including their correlation with the ray direction.
    X = np.arange(1.0, 290.0, 2.0)[:, None]
    ray = centers[None, :, :] - X[:, :, None] * np.array([0, 0, 1.0])
    D = np.maximum(0.01, np.linalg.norm(ray, axis=2))
    uz = ray[:, :, 2] / D
    oblique = np.maximum(0.0, -np.einsum("ijk,jk->ij", ray, axis) / D)
    acceptance = oblique / (D * D)
    angle = np.arccos(np.clip(uz, -1.0, 1.0))
    var0 = 0.020**2 + ((3.85 / 2) ** 2 + 2.0**2) / D**2
    factor = 1.0 + uz * X / D + (uz * X / D) ** 2 / 3.0
    trials = np.unique(
        np.clip(
            np.r_[np.arange(4, 304, 8), np.geomspace(305, max(305, distance_cm[-1]), 12)],
            0,
            distance_cm[-1],
        )
    )
    modes = []
    length = []
    reservoir = []
    for R in trials:
        remain = np.maximum(R - X, 0)
        E = np.interp(remain, distance_cm, Energy)
        beta2 = 1 - (mass / (E + mass)) ** 2
        opening = np.arccos(1.0 / (n * np.sqrt(beta2)))
        residual = np.interp(R, distance_cm, variance) - np.interp(remain, distance_cm, variance)
        var = var0 + residual * factor
        signal = (
            np.sin(opening)
            * np.exp(-0.5 * (angle - opening) ** 2 / var)
            * acceptance
            / np.sqrt(var)
        )
        # Each row is a competing finite trajectory. Quiet receivers enter the normalization.
        end = np.arange(1, min(len(X), int(R / 2)), 2)
        if not len(end):
            continue
        z = np.cumsum(signal[: end[-1] + 1], axis=0)[end]
        modes.extend(np.sqrt(z / np.maximum(z.sum(1)[:, None], 1.0e-30)))
        length.extend((end + 1) * 2.0)
        reservoir.extend([R] * len(end))
    rev = np.full(ids.max() + 1, -1)
    rev[ids] = np.arange(len(ids))
    return (
        np.ascontiguousarray(np.array(modes, dtype=np.float32).T),
        np.array(length),
        np.array(reservoir),
        rev,
    )


def profile(ids, q, F, particle):
    if particle not in ("pion", "proton") or F.shape[1] <= 1:
        return None
    templates, L, R, rev = response(particle)
    i = rev[ids]
    if np.any(i < 0):
        raise ValueError("out of detector")
    w = np.minimum(q, 2.0)[:, None] * F[:, 1:]
    # Pool repeats at a single receiver. Template affinity is at most one.
    field = np.zeros((len(templates), w.shape[1]))
    np.add.at(field, i, w)
    norm = field.sum(0)
    weight = np.sqrt(np.maximum(0.0, field) / np.maximum(norm, 1.0e-18)).astype(np.float32)
    all_scores = weight.T @ templates
    t = np.argmax(all_scores, axis=1)
    best = all_scores.max(1)
    return [best.tolist(), L[t].tolist(), R[t].tolist()]
