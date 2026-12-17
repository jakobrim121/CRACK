"""Fit the visible path and residual range from normalized light and timing.

The spatial probability is conditional on the observed light. Its gradient
includes the normalization over all live PMTs, including empty receivers.
Only import these kernels after selecting the detector and its live mask.
"""

import math
from functools import lru_cache

import numpy as np
from numba import njit

from ...integrity import verified_path
from ...momentum import Momentum
from ..views.cessation_view import library
from ..vertices.proton_trajectory import ProtonPath
from ..views.ranging_view import optics
from ..vertices.scatter_endpoint import SectionPath
from ..vertices.timed_endpoint import (
    APERTURE_VARIANCE,
    GROUP_INDEX,
    C,
    Emission,
    acceptance,
    distance_squared,
    medium,
)

_MASS = {"pion": 139.57039, "proton": 938.27208816}


@lru_cache(maxsize=1)
def _curve_table():
    """Relative efficiency versus incidence cosine for each hardware slot."""
    filename = verified_path("wcte_slot_efficiency.npz")
    with np.load(filename, allow_pickle=False) as data:
        table = data["relative_efficiency"]
        np.testing.assert_array_equal(data["slot"], np.arange(len(table)))
    if table.shape != (106, 201) or not np.all(np.isfinite(table) & (table > 0)):
        raise ValueError("Invalid efficiency table.")
    return np.ascontiguousarray(table, dtype=np.float64)


@lru_cache(maxsize=4)
def _response(species, correct):
    if not correct:
        return np.empty((0, 0))
    # The geometry lookup maps physical channel IDs to internal rows. Never
    # infer a physical slot from the row number in a partially live detector.
    _, _, lookup, *_ = medium(species)
    ids = np.flatnonzero(lookup >= 0)
    ordered = np.empty_like(ids)
    ordered[lookup[ids]] = ids
    np.testing.assert_array_equal(lookup[ordered], np.arange(len(ids)))
    return np.ascontiguousarray(_curve_table()[ordered // 100])


@njit(cache=True, inline="always")
def _acceptance(cosine, channel, curves):
    """Use a per-ray efficiency and the derivative of the same interpolation."""
    area, slope = acceptance(cosine)
    if not len(curves):
        return area, slope
    resolution = curves.shape[1] - 1
    u = min(1.0, max(0.0, cosine)) * resolution
    left = min(int(u), resolution - 1)
    base = curves[channel, left]
    difference = curves[channel, left + 1] - base
    factor = base + difference * (u - left)
    derivative = resolution * difference if 0.0 < cosine < 1.0 else 0.0
    return area * factor, slope * factor + area * derivative


@njit(cache=True)
def _conditioned_loss(
    rays, pos, norm, charge, observed_time, noise, variance, width, timed, curves, occupancy
):
    """Normalize the incident-light pattern over every active receiver.

    The spatial term uses p_i = rate_i / sum(rate), or a binary hit
    probability with free intensity in occupancy mode. The timing term is
    conditional on that PMT recording a hit. The fit never
    constrains overall brightness using the hypothesized momentum.
    """
    # Adapted from the Duet optical path integral. Accumulate the derivative
    # of the normalization along with the log-probability derivatives.
    normal_gradient = np.zeros_like(rays)
    total_rate = 0.0
    weight = charge.sum()
    g = np.zeros_like(rays)
    partials = np.empty_like(rays)
    values = np.empty((len(rays), 3))
    select = np.empty(len(rays), np.int64)
    val = 0.0
    pedestal_gradient = 0.0
    for i in range(len(pos)):
        spread = APERTURE_VARIANCE
        count = 0
        y = charge[i]
        rate_sum = noise
        timed_rate = noise
        for j in range(len(rays)):
            row = rays[j]
            x, yv, z = pos[i, 0] - row[0], pos[i, 1] - row[1], pos[i, 2] - row[2]
            distance2 = x * x + yv * yv + z * z
            if distance2 < 0.001:
                continue
            d = math.sqrt(distance2)
            x /= d
            yv /= d
            z /= d
            cos_angle = x * row[3] + yv * row[4] + z * row[5]
            if cos_angle < -0.2:
                continue
            theta = row[6]
            var = width + spread / distance2
            angular_error = math.acos(max(-1.0, min(1.0, cos_angle))) - theta
            if angular_error * angular_error > 45.0 * var:
                continue
            incidence = -(x * norm[i, 0] + yv * norm[i, 1] + z * norm[i, 2])
            a, da = _acceptance(incidence, i, curves)
            if a <= 1.0e-10:
                continue
            bright = (
                row[7]
                * a
                * math.sin(theta)
                * math.exp(-0.5 * angular_error * angular_error / var)
                / ((distance2 + 100.0) * math.sqrt(var))
            )
            rate_sum += bright
            timing = 1.0
            time_gradient = 0.0
            if timed and y > 0.0:
                residual = observed_time[i] - row[8] - GROUP_INDEX * d / C
                core = (
                    15.0
                    * math.exp(-0.5 * residual * residual / variance[i])
                    / math.sqrt(2 * math.pi * variance[i])
                )
                # A small broad component allows reflected or delayed light.
                timing = 0.95 * core + 0.05
                time_gradient = 0.95 * core * residual / (variance[i] * timing)
            timed_rate += bright * timing
            select[count] = j
            count += 1
            values[j, 0] = bright
            values[j, 1] = timing
            values[j, 2] = time_gradient
            angular_slope = (
                angular_error / var / math.sqrt(max(1.0e-10, 1.0 - cos_angle * cos_angle))
            )
            delta = (angular_error * angular_error / var - 1.0) / var
            radial = 2.0 * d / (distance2 + 100.0) + delta * spread / (d * distance2)
            for k in range(3):
                r = (pos[i, k] - row[k]) / d
                partials[j, k] = (
                    radial * r
                    - angular_slope * (row[k + 3] - cos_angle * r) / d
                    + da / a * (norm[i, k] + incidence * r) / d
                )
                partials[j, k + 3] = angular_slope * r
            partials[j, 6] = 1.0 / math.tan(theta) + angular_error / var
            partials[j, 7] = 1.0
            partials[j, 8] = 0.0
        total_rate += rate_sum
        rate = 0.0
        arrival = 0.0
        if occupancy:
            # A fired tube contributes once even if many photons arrive.
            # P(empty) = exp(-rate), P(hit) = 1 - exp(-rate).
            if y > 0:
                val -= math.log(-math.expm1(-rate_sum))
                if rate_sum < 50.0:
                    rate = -1.0 / math.expm1(rate_sum)
            else:
                val += rate_sum
                rate = 1.0
        elif y > 0:
            val -= y * math.log(rate_sum)
            rate -= y / rate_sum
        if timed and y > 0:
            w = min(1.0, y)
            val -= w * math.log(timed_rate / rate_sum)
            rate += w / rate_sum
            arrival = -w / timed_rate
        pedestal_gradient += rate + arrival
        for k in range(count):
            j = select[k]
            m, v, time_gradient = values[j]
            scale = m * (rate + v * arrival)
            for b in range(8):
                g[j, b] += scale * partials[j, b]
                normal_gradient[j, b] += m * partials[j, b]
            w = m * v * arrival * time_gradient
            g[j, 8] += w
            if w:
                d = math.sqrt(distance_squared(pos[i], rays[j]))
                for b in range(3):
                    g[j, b] -= GROUP_INDEX / C * w * (pos[i, b] - rays[j, b]) / d
    if not occupancy:
        val += weight * math.log(total_rate)
        g += (weight / total_rate) * normal_gradient
        pedestal_gradient += len(pos) * weight / total_rate
    return val, g, pedestal_gradient, noise * len(pos) / total_rate


class _NormalizedPath:
    """Use Duet's trajectory and time derivatives with a normalized density."""

    def prepare(self, q, share, curves, occupancy=False):
        self.occupancy = occupancy
        self.curves = curves
        self.light = np.bincount(self.index, weights=q * share, minlength=len(self.pos))
        k = self.length_slot
        # Keep the physical cone angle, remove the overall light parameter
        # and fit a positive, free diffuse intensity in arbitrary units.
        self.bounds[k + 2] = (0.0, 0.0)
        self.bounds[k + 3] = (0.0, 0.0)
        self.initial[k + 4] = -2.5
        self.bounds[k + 4] = (-18.0, 18.0)
        if occupancy:
            # Fit the mean number of arrivals from the fired and empty
            # tubes alone. The log-amplitude has no penalty or prior.
            self.scale[k + 3] = 1.0
            self.prior[k + 3] = 0.0
            self.bounds[k + 3] = (-18.0, 18.0)
            self.initial[k + 4] = math.log(0.1 * len(q) / len(self.pos))

    def value(self, params):
        rays, noise, _ = self.rays(params)
        # All emission cells have the same length. Their common brightness
        # cancels, so use convenient numerical units. Retain the variation
        # of the cone angle, sin(theta), acceptance and distance in the integral.
        rays[:, 7] = 1.0e5 / len(rays)
        self.jac[:, 7, :] = 0.0
        if self.occupancy:
            j = self.length_slot + 3
            rays[:, 7] *= math.exp(params[j])
            self.jac[:, 7, j] = 1.0
        loss, partials, dn, self.diffuse = _conditioned_loss(
            rays,
            self.pos,
            self.norm,
            self.light,
            self.obs,
            noise,
            self.var,
            self.width,
            self.timed,
            self.curves,
            self.occupancy,
        )
        grad = np.einsum("ijk,ij->k", self.jac, partials)
        grad[self.length_slot + 4] += dn * noise
        return (
            loss + 0.5 * self.prior @ (params * params),
            self.scale * grad + self.prior * params,
        )


class _PionTrack(_NormalizedPath, SectionPath):
    """Integrate one incident pion along a slowing, gently bending path.

    Duet's SectionPath supplies four to ten coupled directions. Their
    covariance comes from multiple scattering in water. These intervals
    are numerical integration regions and never create additional rings.
    """

    iterations = 155

    def __init__(self, ids, charge, time, share, length, extent):
        super().__init__(ids, charge, time, share, length, extent)
        k = self.length_slot
        # Allow a short path even when the initial guess was very long.
        # Conversely, leave at least 40 cm of room for a small starting
        # length to grow. A long seed retains Duet's original upper bound.
        step = self.scale[k]
        self.bounds[k] = ((0.75 - length) / step, max(self.bounds[k][1], (40.0 - length) / step))
        # The remaining visible range is positive. Start anywhere on the
        # same physical interval, independent of the first guess. The
        # conversion table is checked separately after the optimization.
        self.bounds[k + 1] = tuple(
            (np.log(cm) - self.initial[k + 1]) / self.scale[k + 1] for cm in (0.3, 1500.0)
        )

    def transfer(self, old, optimum):
        """Carry the spatial solution to the updated scattering model."""
        # The number and scales of the sections can change between fits.
        # Interpolate physical slopes, then use the new covariance to
        # express them in the independent coordinates used by SectionPath.
        physical = old.initial + old.scale * optimum
        slopes = old.root @ physical[8:].reshape(-1, 2)
        before = (np.arange(old.sections) + 0.5) / old.sections
        after = (np.arange(self.sections) + 0.5) / self.sections
        adjusted = np.column_stack([np.interp(after, before, slope) for slope in slopes.T])
        coordinates = np.linalg.solve(self.root, adjusted)
        return (np.r_[physical[:8], coordinates.ravel()] - self.initial) / self.scale


def _pion_track(ids, q, t, share, curves, seed, occupancy):
    """Fit shape first and recompute scattering before using time."""
    path = _PionTrack(ids, q, t, share, *seed)
    path.prepare(q, share, curves, occupancy)
    preliminary, state = path.fit()
    # Both angular diffusion and the number of integration cells depend
    # on distance. Use the track supported by the hits for the timed fit.
    length = preliminary["length"]
    extent = length + preliminary["residual"]
    updated = _PionTrack(ids, q, t, share, length, extent)
    updated.prepare(q, share, curves, occupancy)
    updated.timed = True
    fit, optimum = updated.fit(updated.transfer(path, state))
    updated.value(optimum)
    return fit, float(updated.diffuse)


class _Pion(_NormalizedPath, Emission):
    iterations = 95


class _Proton(_NormalizedPath, ProtonPath):
    iterations = 180


@lru_cache(maxsize=2)
def _conversion(species):
    """Invert the material range in water from Duet's Cherenkov threshold."""
    distances = optics(species)[0]
    mass = _MASS[species]
    threshold = mass * (1 / math.sqrt(1 - 1 / 1.344**2) - 1)
    kinetic = np.geomspace(threshold, 3000.0, len(distances))
    return distances, np.sqrt(kinetic * (kinetic + 2 * mass))


def _starts(species, ids, q, share):
    # Use only normalized spatial log probabilities from the grid. The
    # absolute predicted charge and the original light-yield test are unused.
    # This coarse survey grid ignores the optional slot curves. Each
    # subsequent continuous fit evaluates them at the changing incidence.
    _, logs, ranges, lengths, limits, _, lookup, wall = library(species)
    rows = lookup[ids]
    weights = np.column_stack([q * share, np.minimum(q, 1.0) * share])
    pooled = np.zeros((len(medium(species)[0]), 2), dtype=np.float32)
    pooled[rows] = weights
    scores = (logs @ pooled).reshape(-1, len(ranges), 2).max(axis=0)
    scores -= np.log(np.maximum(1.0, np.minimum(wall, ranges) / 3 - 1))[:, None]
    scores[limits] = -np.inf
    starts = []
    for j in np.argmax(scores, axis=0):
        length, extent = lengths[j], ranges[j]
        if all(abs(length - a) >= 6 or abs(extent - b) >= 12 for a, b in starts):
            starts.append((length, extent))
    return starts


def _fit_path(species, ids, q, t, share, curves, seed, occupancy, beam_sigma_rad):
    args = (ids, q, t, share, *seed)
    proton = species == "proton"
    model = _Proton(*args, beam_sigma_rad) if proton else _Pion("pion", *args)
    model.prepare(q, share, curves, occupancy)
    start = None
    if not proton:
        _, start = model.fit()
        model.timed = True
    fit, x = model.fit(start)
    model.value(x)
    return fit, float(model.diffuse)


def fit(species, ids, q, t, share, *, single, correct, all_prompt, occupancy, beam_sigma_mrad):
    """Estimate one incoming momentum using the frozen ring assignments."""
    lookup = medium(species)[2]
    if ids.min() < 0 or ids.max() >= len(lookup) or (lookup[ids] < 0).any():
        raise ValueError("PMT IDs do not match the detector survey.")
    # Unit mean relative charge on the selected light. No measured total
    # charge, expected photoelectron yield or empirical momentum scale enters.
    q = np.round(np.asarray(q, dtype=float) * (share.sum() / (q @ share)), 11)
    weight = q * share
    effective = float(weight.sum() ** 2 / (weight @ weight))
    curves = _response(species, bool(correct))
    seeds = _starts(species, ids, q, share)
    if single and species == "pion":
        candidates = (_pion_track(ids, q, t, share, curves, seed, occupancy) for seed in seeds)
    else:
        # Keep the existing proton and multi-ring models.
        candidates = (
            _fit_path(species, ids, q, t, share, curves, seed, occupancy, beam_sigma_mrad / 1000.0)
            for seed in seeds
        )
    fit, sky = max(candidates, key=lambda item: item[0]["score"])
    length, residual = float(fit["length"]), float(fit["residual"])
    distance, momentum = _conversion(species)
    if not math.isfinite(sky) or not 0 <= length + residual <= distance[-1]:
        return None
    p = float(np.interp(length + residual, distance, momentum))
    m = _MASS[species]
    ok = bool(fit["converged"])
    quality = bool(ok and effective >= 30 and length >= 5 and sky < 0.15)
    return Momentum(
        momentum_mev_c=p,
        kinetic_mev=math.hypot(p, m) - m,
        length_cm=length,
        residual_range_cm=residual,
        diffuse_fraction=sky,
        effective_pmts=effective,
        converged=ok,
        single_ring=bool(single),
        quality=quality,
        slot_efficiency=bool(correct),
        all_prompt=bool(all_prompt),
        occupancy=bool(occupancy),
    )
