"""Locate an unusually large bend inside an already tagged pion track.

This secondary measurement is deliberately separate from deciding the ring
count. Ambiguity between a short daughter track and ordinary deflection can
move the best vertex even when reassigning individual pulses is unreliable.
"""

import math

import numpy as np

from .timed_endpoint import (
    CHARGE_DISPERSION,
    INDEX_WIDTH,
    N,
    PHASE_INDEX,
    OpticalPath,
    evaluate,
    medium,
)
from wcte_duet.settings import minimum_pmts


class SectionPath(OpticalPath):
    """Independent angular coordinates with the covariance of scattering in water."""

    length_slot = 2
    iterations = 80

    def __init__(self, ids, q, times, share, length, extent):
        super().__init__("pion", ids, q, times, share, False)
        # Each unknown tangent describes the average over a section.
        # Integrate the light with at least two samples per section.
        m = self.sections = max(4, min(10, math.ceil(length / 8.0)))
        self.n = m * max(2, math.ceil(length / (m * 2.0)))
        self.u = (np.arange(self.n) + 0.5) / self.n
        self.section = np.arange(self.n) * m // self.n
        self.lever = np.clip(self.u[:, None] - np.arange(m) / m, 0.0, 1.0 / m)
        knots = np.maximum(0.5, extent - length * np.arange(m + 1) / m)
        dv = np.maximum(1.0e-7, -np.diff(np.interp(knots, self.range, self.scattering)))

        # Average the angular random walk over a section. The variance
        # contribution from that section is dv/3, its covariance with later
        # sections is dv/2. Beam divergence is common to all tangents.
        prior = np.r_[0.0, np.cumsum(dv)[:-1]]
        cov = (prior + 0.5 * dv)[np.minimum.outer(np.arange(m), np.arange(m))]
        cov[np.diag_indices(m)] -= dv / 6.0
        self.root = np.linalg.cholesky(cov + 0.02**2)
        theta = np.interp(extent - length * 0.5, self.range, self.angle)
        dispersion = INDEX_WIDTH / (PHASE_INDEX * max(0.3, math.tan(theta)))
        self.width = dispersion**2 + np.mean(np.minimum(dv, 0.01)) / 6.0
        # Spot (x,y), length, log residual range, angle offset, log yield,
        # log pedestal, time offset, then two angular coordinates per section.
        step = max(4.0, 0.12 * length)
        self.scale = np.r_[3.85, 3.85, step, 0.6, 0.008, 0.2, 1.0, 1.0, np.ones(2 * m)]
        self.prior = np.r_[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, np.ones(2 * m)]
        residual = np.log(max(0.5, extent - length))
        pedestal = np.log(0.10 * self.light.sum() / len(self.light))
        self.initial = np.r_[
            0.0, 0.0, length, residual, 0.0, 0.0, pedestal, self.clock, np.zeros(2 * m)
        ]
        self.bounds = (
            [(-2, 2)] * 2
            + [
                (
                    (max(0.75, length * 0.45) - length) / step,
                    (min(282.0, 1.5 * length + 8.0) - length) / step,
                ),
                (
                    max(-5.0, (np.log(0.3) - residual) / 0.6),
                    min(5.0, (np.log(1500.0) - residual) / 0.6),
                ),
                (-3.0, 3.0),
                (-2.0, 2.0),
                (-4.0, 2.3),
                (-4.0, 4.0),
            ]
            + [(-3.0, 3.0)] * (2 * m)
        )
        self.jac = np.zeros((self.n, 9, len(self.scale)))

    def rays(self, parameters):
        a = self.initial + self.scale * parameters
        length = a[2]
        raw = np.empty((self.sections, 3))
        raw[:, 2] = 1.0
        raw[:, :2] = self.root @ a[8:].reshape(-1, 2)
        size = np.linalg.norm(raw, axis=1)
        u = raw / size[:, None]
        # Differentiate the normalized tangents before integrating distance.
        du = (np.eye(3)[None, :, :] - u[:, :, None] * u[:, None, :]) / size[:, None, None]
        deriv = (du[:, :, :2][:, :, None, :] * self.root[:, None, :, None]).reshape(
            self.sections, 3, -1
        )
        offset = self.lever @ u
        start = np.r_[a[:2], 0.0]
        samples = np.empty((self.n, 9))
        samples[:, :3] = length * offset + start
        samples[:, 3:6] = u[self.section]
        jac = self.jac
        jac.fill(0.0)
        jac[:, 0, 0] = jac[:, 1, 1] = 1.0
        jac[:, :3, 2] = offset
        jac[:, :3, 8:] = length * (self.lever @ deriv.reshape(self.sections, -1)).reshape(
            self.n, 3, -1
        )
        jac[:, 3:6, 8:] = deriv[self.section]
        self.illuminate(samples, a)
        return samples, np.exp(a[6]), start + length * u.mean(axis=0)

    def rates(self, rays):
        rates = np.empty((2, len(self.pos)))
        evaluate(
            rays, self.pos, self.norm, self.light, self.obs, 0.0, self.var, self.width, True, rates
        )
        return rates


def _credible_support(q, probability, expected, other, index, minimum):
    """Require independent predicted, observed and majority-owned support."""
    if np.sum((expected[index] > other[index]) & (probability > 0.5)) < minimum:
        return False
    if (1.0 - np.exp(-expected)).sum() < minimum:
        return False
    # Probability of at least one photoelectron from this side of the turn.
    log_miss = np.log1p(-np.clip(probability, 0.0, 1.0 - 1.0e-14)) * np.maximum(q, 1.0)
    return -np.expm1(log_miss).sum() >= minimum


def _score(charge, predicted, arrival):
    return (charge * np.log(predicted) - predicted) / CHARGE_DISPERSION + np.minimum(
        1.0, charge / CHARGE_DISPERSION
    ) * np.log(arrival / predicted)


def _fit_turn(track, base, params):
    """Compare changes at each internal boundary with distributed scattering."""
    root = track.root
    cov = root @ root.T
    slopes = root @ params[8:].reshape(-1, 2)
    candidates = []
    for j in range(1, track.sections):
        # A sudden angular change affects every later tangent equally.
        shift = np.zeros(track.sections)
        shift[j:] = 0.20
        track.root = np.linalg.cholesky(cov + np.outer(shift, shift))
        start = params.copy()
        start[8:] = np.linalg.solve(track.root, slopes).ravel()
        fit, optimum = track.fit(start)
        # Correct for the extra allowed angular range in both projections.
        # This score does not have a calibrated probability interpretation.
        penalty = 2.0 * np.log(np.diag(track.root) / np.diag(root)).sum()
        gain = fit["score"] - base["score"] - penalty
        if math.isfinite(gain):
            candidates.append((gain, j, fit, optimum, track.root))
    track.root = root
    return max(candidates, key=lambda c: c[0], default=None)


def find_bend(ids, q, times, share, seeds, extent):
    """Prefer a contained bend only with independent evidence on both sides."""
    minimum = minimum_pmts()
    if extent < 8.0 or q @ share <= 30.0 or (share > 1.0e-10).sum() < 2 * minimum:
        return None
    smooth = []
    for seed in seeds:
        track = SectionPath(ids, q, times, share, seed["length"], seed["range"])
        _, initial = track.fit()
        track.timed = True
        base, params = track.fit(initial)
        if math.isfinite(base["score"]):
            smooth.append((base, params, track))
    if not smooth:
        return None
    base, params, track = max(smooth, key=lambda item: item[0]["score"])
    candidate = _fit_turn(track, base, params)
    # The tested boundary is chosen after looking at every section.
    # A uniform prior over boundaries contributes -log(m-1) to the
    # winning location's log score. Require the original evidence
    # margin even after this search penalty.
    threshold = 2.0 * np.log(19.0) + np.log(track.sections - 1)
    if candidate is None or candidate[0] <= threshold:
        return None
    natural, floor, _ = track.rays(params)
    gain, section, fit, solution, track.root = candidate
    rays, pedestal, _ = track.rays(solution)
    cut = section * len(rays) // track.sections
    step = fit["length"] / len(rays)
    # Require that the pion could still radiate 30 MeV above threshold.
    remaining = fit["residual"] + step * (len(rays) - cut)
    theta = np.interp(remaining, track.range, track.angle)
    beta = 1.0 / (PHASE_INDEX * math.cos(theta))
    gamma = 1.0 / math.sqrt(max(1.0e-8, 1.0 - beta**2))
    if 139.57039 * (gamma - 1.0 / math.sqrt(1.0 - N**-2)) < 30.0:
        return None

    pre, prompt_pre = track.rates(rays[:cut])
    post, prompt_post = track.rates(rays[cut:])
    arrival = prompt_pre + prompt_post + pedestal
    split = ((prompt_pre + 0.5 * pedestal) / arrival)[track.index]
    if not _credible_support(q, share * split, pre, post, track.index, minimum):
        return None
    if not _credible_support(q, share * (1.0 - split), post, pre, track.index, minimum):
        return None

    # Subtract the most favorable module's contribution at fixed optima.
    # This is deliberately stricter than asking only for a better fit.
    expected, prompt = track.rates(natural)
    improvement = _score(track.light, pre + post + pedestal, arrival) - _score(
        track.light, expected + floor, prompt + floor
    )
    lookup = medium("pion")[2]
    modules = np.empty(len(expected), np.int64)
    labels = np.flatnonzero(lookup >= 0)
    modules[lookup[labels]] = labels // 100
    score = gain - np.bincount(modules, weights=improvement).max(initial=0.0)
    if not score > threshold:
        return None

    entry = np.r_[fit["entry_x"], fit["entry_y"], 0.0]
    point = entry + step * rays[:cut, 3:6].sum(axis=0)
    cosine = rays[cut - 1, 3:6] @ rays[cut, 3:6]
    return dict(
        point=point,
        entry=entry,
        path_cm=step * cut,
        angle_deg=math.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))),
        score=score,
        converged=fit["converged"],
    )
