"""Check that an extra ring contributes independently timed photoelectrons."""

import math

import numpy as np
from numba import njit

from .gated_photon_time import gaussian, series, wavefront as time_density


@njit(cache=True)
def first_pulse_support(
    times,
    gate,
    expected,
    arrival,
    sigma,
    extra,
    offsets,
    coefficients,
    truncate_photons=False,
    excluded_mask=0,
    halo_mask=0,
    variance=None,
    excluded_columns=None,
):
    """P(at least one PE from a source | observed charge and first time)."""
    result = np.zeros(len(times))
    for i in range(len(times)):
        width = gate[1] - gate[0]
        first = expected[i, 0] / width
        remaining = first * (gate[1] - times[i])
        other_first, other_remaining = first, remaining
        excluded_index = 0
        for j in range(arrival.shape[1]):
            center, width = arrival[i, j], sigma[i]
            if variance is not None:
                width = math.sqrt(width**2 + variance[i, j])
            if j + 1 < 64 and halo_mask & (1 << (j + 1)):
                center += 1.5
                width = math.sqrt(width * width + 9.0)
                density, tail, _ = gaussian(times[i] - center, width)
            else:
                density, tail, _ = time_density(times[i] - center, width)
            if truncate_photons:
                # The charge amplitudes describe photons in the measured
                # window. Condition both the first and the remaining PEs
                # on that same window, separately for each source.
                if halo_mask & (1 << (j + 1)):
                    _, low, _ = gaussian(gate[0] - center, width)
                    _, high, _ = gaussian(gate[1] - center, width)
                else:
                    _, low, _ = time_density(gate[0] - center, width)
                    _, high, _ = time_density(gate[1] - center, width)
                accepted = max(low - high, 1e-12)
                density /= accepted
                tail = min(1.0, max(0.0, tail - high) / accepted)
            early = expected[i, j + 1] * density
            later = expected[i, j + 1] * tail
            first += early
            remaining += later
            if excluded_columns is None:
                excluded = j < 64 and (excluded_mask & (1 << j)) != 0
            else:
                excluded = (
                    excluded_index < len(excluded_columns) and excluded_columns[excluded_index] == j
                )
                if excluded:
                    excluded_index += 1
            if j != extra and not excluded:
                other_first += early
                other_remaining += later
        begin, end = offsets[i], offsets[i + 1]
        normal, _ = series(remaining, coefficients, begin, end, 1)
        without, _ = series(other_remaining, coefficients, begin, end, 1)
        # The n candidates for the earliest PE supply the factor n. For
        # the other n-1 PEs use the probability of arriving after it.
        # The measured gate cancels in this conditional probability.
        log_absent = math.log(max(other_first, 1e-300)) - math.log(max(first, 1e-300))
        result[i] = -math.expm1(min(0.0, log_absent + without - normal))
    return result
