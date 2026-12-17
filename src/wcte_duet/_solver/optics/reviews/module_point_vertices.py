"""Locate a prompt site from timing and charge ratios within each mPMT."""

from functools import lru_cache

import numpy as np
from numba import njit


@lru_cache(maxsize=1)
def surveyed_fields():
    from ..model.search.timed_charged_light import projected_aperture
    from ..model.detector.wctering.likelihood.geometry import BOX, NORMALS, UPPER, active_geometry
    from ..model.detector.wctering.seeding.coherent_timing import C, N_GROUP

    ids, pos, normals = active_geometry()
    modules, mapped = np.unique(ids // 100, return_inverse=True)
    sizes = np.bincount(mapped)
    axis = [np.arange(lo + 0.10, hi - 0.069, 0.215) for lo, hi in BOX]
    points = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3)
    points = points[(UPPER[None] - points @ NORMALS.T).min(1) >= 0.025]
    log_probability = np.empty((len(points), len(pos)), dtype=np.float32)
    flight_time = np.empty_like(log_probability)
    for start in range(0, len(points), 64):
        end = start + 64
        delta = pos[None] - 1000.0 * points[start:end, None]
        d2 = (delta * delta).sum(2)
        distance = np.sqrt(np.maximum(d2, 1.0))
        plane = -np.einsum("kij,ij->ki", delta, normals) / distance
        light = projected_aperture(plane) / (d2 + 1.0e4)
        total = np.asarray(
            [np.bincount(mapped, weights=weight, minlength=len(modules)) for weight in light]
        )
        conditional = light / np.maximum(1.0e-30, total[:, mapped])
        # A small uniform component accounts for approximate point emission
        # and scattered light within the hit footprint during nomination.
        log_probability[start:end] = np.log(0.96 * conditional + 0.04 / sizes[mapped])
        flight_time[start:end] = N_GROUP / C * distance
    return ids, points, log_probability, flight_time


@njit(cache=True)
def profile_clock(flight, time, weight, sigma):
    n = len(flight)
    timed = np.zeros(n)
    clocks = np.zeros(n)
    step = 0.45
    left = time.min() - 24.0
    bins = int(np.ceil((time.max() + 8.0 - left) / step))
    blur = np.exp(-0.5 * (np.arange(7) * step / 1.4) ** 2)
    for j in range(n):
        corrected = time - flight[j]
        pulse = np.zeros(bins)
        for i in range(len(time)):
            k = min(bins - 1, max(0, int((corrected[i] - left) / step)))
            pulse[k] += weight[i]
        peak = np.zeros_like(pulse)
        for i in range(bins):
            for q in range(max(0, i - 6), min(bins, i + 7)):
                peak[i] += pulse[q] * blur[abs(i - q)]
        k = int(np.argmax(peak))
        t0 = left + (k + 0.5) * step
        best = -np.inf
        for t in (t0 - step / 2.0, t0, t0 + step / 2.0):
            value = 0.0
            for i in range(len(time)):
                x = (t - corrected[i]) / sigma[i]
                value += weight[i] * np.log(0.027 + 0.73 * np.exp(-0.5 * x * x) / sigma[i])
            if value > best:
                best, clocks[j] = value, t
        timed[j] = best
    return timed, clocks


def measure(event, fraction):
    from ..model.search.selected_pulse import resolution

    ids, grid, log_shapes, paths = surveyed_fields()
    subset = np.flatnonzero(fraction > 1.0e-4)
    if len(subset) < 5:
        return None
    tubes = event.pmt_ids[subset]
    ix = np.searchsorted(ids, tubes)
    if np.any(ix == len(ids)) or not np.array_equal(ids[ix], tubes):
        return None
    w = np.minimum(event.charges_pe[subset], 2.0) * fraction[subset]
    if w.sum() < 5.0 or np.unique(tubes // 100).size < 3:
        return None
    time = event.times_ns - np.median(event.times_ns)
    t, clock = profile_clock(
        np.ascontiguousarray(paths[:, ix]), time[subset], w, resolution(event.charges_pe[subset])
    )
    shape = log_shapes[:, ix] @ w
    return grid, t, shape, clock


def nominate(event, fraction, *, count=3, angular_weight=1.0):
    trial = measure(event, fraction)
    if trial is None:
        return []
    grid, time, shape, clock = trial
    value = time + angular_weight * shape
    selected = []
    for j in np.argsort(-value):
        if all(np.linalg.norm(grid[j] - p) > 0.21 for p in selected):
            selected.append(grid[j])
        if len(selected) == count:
            break
    return selected
