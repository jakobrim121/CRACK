"""Exact first-intensity derivative of an additional source at zero photon yield."""

import math
import numpy as np
from numba import njit
from .fixed_prefix_time_score import leading_moments
from .gated_photon_time import series, wavefront


@njit(cache=True)
def coefficients(hit, offsets, coeff, r, p2, prim):
    out = np.zeros((len(hit), 4))
    delta = 0.5 * (p2 - r * r)
    for i, index in enumerate(hit):
        total, left, right = prim[i]
        if index >= 0:
            out[i, 0] = 1.0 / max(left, 1.0e-300)
            _, out[i, 1] = series(right, coeff, offsets[index], offsets[index + 1], 1)
        else:
            zero = math.exp(-total)
            ec = math.exp(left - total)
            ed = math.exp(right - total)
            mc = math.exp(r * left - total)
            md = math.exp(r * right - total)
            correction = delta * (left * left - right * right) * zero
            missing = (
                -math.expm1(min(left - total, 0.0))
                + mc
                - ed * math.expm1((r - 1.0) * right)
                + correction
            )
            out[i, 0] = (
                -math.expm1((r - 1.0) * left) * ec
                - (-math.expm1((r - 1.0) * right) * ed)
                - correction
            )
            out[i, 1] = ec - r * mc - 2.0 * delta * left * zero
            out[i, 2] = ed - r * md - 2.0 * delta * right * zero
            out[i, 3] = 1.0 / max(missing, 1.0e-300)
    return out


@njit(cache=True)
def derivative(hit, time, lo, hi, width, phase, coef):
    slope = np.empty(len(hit))
    for i, j in enumerate(hit):
        t = phase[i]
        if j >= 0:
            a, b, _ = wavefront(time[j] - t, width[i])
            slope[i] = -1.0 + coef[i, 0] * a + coef[i, 1] * b
        else:
            a = wavefront(lo - t, width[i])[1]
            b = wavefront(hi - t, width[i])[1]
            slope[i] = (coef[i, 0] - coef[i, 1] * a + coef[i, 2] * b) * coef[i, 3]
    return slope


def probe(selection, rates, times):
    from .selected_pulse import Selection

    if type(selection) is not Selection:

        def baseline(phase):
            raw = np.column_stack((rates, np.zeros(len(rates))))
            return selection.score(raw, np.column_stack((times, phase)))[1][:, -1]

        return baseline
    s = selection
    o = s.obs
    prim = leading_moments(s.hit, s.time, *s.gate, rates, times, s.width)
    coef = coefficients(s.hit, o.offsets, o.coefficients, o.r, o.p2, prim)

    def evaluate(phase):
        return derivative(s.hit, s.time, *s.gate, s.width, phase, coef)

    return evaluate
