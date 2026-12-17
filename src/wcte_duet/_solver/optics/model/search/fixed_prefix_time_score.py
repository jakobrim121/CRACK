"""Exact likelihood values for fixed leading emitters and a varying suffix."""

import math
from numba import njit
import numpy as np
from .gated_photon_time import wavefront, series


@njit(cache=True)
def leading_moments(hit, times, low, high, rates, centers, width):
    out = np.empty((len(hit), 3))
    uniform = 1.0 / (high - low)
    for i, index in enumerate(hit):
        total = rates[i, 0]
        a = uniform if index >= 0 else 1.0
        b = (high - times[index]) * uniform if index >= 0 else 0.0
        first = total * a
        rest = total * b
        for j in range(1, rates.shape[1]):
            rate = rates[i, j]
            center = centers[i, j - 1]
            total += rate
            if index >= 0:
                a, b, _ = wavefront(times[index] - center, width[i])
            else:
                _, a, _ = wavefront(low - center, width[i])
                _, b, _ = wavefront(high - center, width[i])
            first += rate * a
            rest += rate * b
        out[i, 0] = total
        out[i, 1] = first
        out[i, 2] = rest
    return out


@njit(cache=True)
def suffix_scores(hit, times, low, high, width, offsets, coeff, r, p2, prefix, new, centers):
    out = np.empty(len(hit))
    delta = 0.5 * (p2 - r**2)
    for i, index in enumerate(hit):
        total, first, rest = prefix[i]
        previous = math.nan
        a = 0.0
        b = 0.0
        for j in range(new.shape[1]):
            rate = new[i, j]
            center = centers[i, j]
            total += rate
            if rate == 0.0:
                continue
            if previous != center:
                if index >= 0:
                    a, b, _ = wavefront(times[index] - center, width[i])
                else:
                    _, a, _ = wavefront(low - center, width[i])
                    _, b, _ = wavefront(high - center, width[i])
            first += rate * a
            rest += rate * b
            previous = center
        if index >= 0:
            logged, _ = series(rest, coeff, offsets[index], offsets[index + 1], 1, False)
            out[i] = -total + math.log(max(first, 1.0e-300)) + logged
        else:
            zero = math.exp(-total)
            ed = math.exp(rest - total)
            mc = math.exp(r * first - total)
            value = (
                -math.expm1(min(first - total, 0.0))
                + mc
                - ed * math.expm1((r - 1.0) * rest)
                + delta * (first * first - rest * rest) * zero
            )
            out[i] = math.log(max(value, 1.0e-300))
    return out


def value_for_prefix(selection, rates, centers):
    from .selected_pulse import Selection

    if type(selection) is not Selection:

        def fallback(new, times):
            return selection.score(
                np.column_stack((rates, new)), np.column_stack((centers, times))
            )[0]

        return fallback
    s = selection
    o = s.obs
    prefix = leading_moments(s.hit, s.time, *s.gate, rates, centers, s.width)

    def run(new, times):
        return suffix_scores(
            s.hit,
            s.time,
            *s.gate,
            s.width,
            o.offsets,
            o.coefficients,
            o.r,
            o.p2,
            prefix,
            new,
            times,
        )

    return run


def values(selection, rates, times):
    from .selected_pulse import Selection

    if type(selection) is not Selection:
        return selection.score(rates, times)[0]
    return value_for_prefix(selection, rates[:, :1], times[:, :0])(rates[:, 1:], times)
