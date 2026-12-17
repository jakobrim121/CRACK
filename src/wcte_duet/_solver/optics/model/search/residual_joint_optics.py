"""Recover short rings by moving both the residual and the existing cones."""

import numpy as np

from .analog_optical import Analog, contain_finite, endpoint
from .chord_profile import profile
from .finite_residual_fit import optical_shape
from ..detector.wctering.likelihood.charge import MAX_OPENING_RAD
from ...counting import track_counting


def path_from_geometry(geometry, j):
    """Read a cone into the existing finite light coordinate system."""
    direction = np.asarray(geometry["axes"][j], dtype=float)
    direction /= np.linalg.norm(direction)
    lengths = geometry.get("lengths_mm", [None] * len(geometry["axes"]))
    p = np.r_[
        np.asarray(geometry["vertices"][j]) / 1000.0,
        direction,
        (lengths[j] or 60.0) / 1000.0,
        np.clip(np.deg2rad(geometry["openings_deg"][j]), 0.12, MAX_OPENING_RAD),
        np.log(np.deg2rad(np.clip(geometry["widths_deg"][j], 1.2, 16.0))),
    ]
    contain_finite(p)
    return p


def solve(event, prototype, paths, photons, budget):
    """Refine every axis and light yield together under one charge likelihood."""
    k = len(paths)
    seed = dict(
        vertices=1000.0 * paths[:, :3],
        axes=paths[:, 3:6].copy(),
        openings_deg=np.rad2deg(paths[:, 7]),
        widths_deg=np.rad2deg(np.exp(paths[:, 8])),
        weights=photons / photons.sum(),
    )
    try:
        model = Analog(event, seed, prototype.bg, "finite", 8)
    except (ValueError, AssertionError):
        return None
    model.x = np.r_[
        paths.ravel(), np.clip(np.log(photons[1:] / photons[0]), -8.0, 8.0), np.log(photons.sum())
    ]
    for j in range(k):
        model.bounds[9 * j + 8] = (np.log(np.deg2rad(1.2)), np.log(np.deg2rad(16.0)))
    x, calls = endpoint(model, budget)
    if x is None:
        return None
    paths = x[: 9 * k].reshape(k, 9)
    from scipy.special import softmax

    photons = np.exp(x[-1]) * softmax(np.r_[0.0, x[9 * k : -1]])
    basis = np.vstack([prototype.bg, *[optical_shape(prototype, p, 16)[0] for p in paths]])
    ll, photons, error = profile(basis, model.obs, model.ix, photons, budget=32)
    if error > 1e-5:
        return None
    high = np.vstack([prototype.bg, *[optical_shape(prototype, p, 32)[0] for p in paths]])
    total = photons @ high
    score = model.obs.score(total, model.ix)[0]
    error = abs(score - ll)
    if error >= 0.01:
        return None
    fractions = (photons[:, None] * high[:, model.ix] / total[model.ix]).T
    support = [
        float(np.sum(1.0 - model.obs.no_source(total[model.ix], f))) for f in fractions.T[1:]
    ]
    if min(support) < track_counting.get().min_track_pmts or set(fractions.argmax(1)) - {0} != set(
        range(1, k + 1)
    ):
        return None
    return dict(
        ll=float(score),
        paths=paths,
        photons=photons,
        fractions=fractions,
        shapes=high,
        observed_support=support,
        evaluations=calls,
        quadrature_ll_error=float(error),
    )
