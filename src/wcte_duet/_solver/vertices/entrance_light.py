"""Check a long fitted pion track for a much shorter flash at the entrance.

A bright outgoing particle can dominate the fitted incoming light. Estimate
an independent depth from all prompt pulses, including the unhit channels.
This check can supply an axial position even for a track below the ring
threshold. It never changes the classification, count, or assignments.
"""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..beam.beam_kink import water
from ..views.cessation_view import library
from ..views.radiance_view import GAIN

# Conservative selection on a 3 cm path grid. These are reconstruction
# choices, not physical limits. The score contrasts are not probabilities.
_MAX_SHORT_CM = 9.0
_LONG_CM = 21.0
_CONTRAST = np.log(19.0)
_MAX_OVERLAP = 0.20


def other_modules(positions, lookup):
    """Average nearby PMT light with the target module left out."""
    tubes = np.empty(len(positions), dtype=int)
    ids = np.flatnonzero(lookup >= 0)
    tubes[lookup[ids]] = ids

    # A pulse on one tube must not supply its own background estimate.
    # Use a smoothing radius comparable to the radius of a module.
    distance, near = cKDTree(positions).query(positions, k=65)
    weights = np.exp(-0.5 * (distance / 26.0) ** 2) * (tubes[near] // 100 != tubes[:, None] // 100)
    weights /= np.maximum(1.0e-8, weights.sum(1))[:, None]
    average = csr_matrix(
        (weights.ravel(), near.ravel(), 65 * np.arange(len(positions) + 1)),
        shape=(len(positions), len(positions)),
    )
    return average, tubes // 100


def substep_templates(light, length):
    """Add 1 cm and 2 cm exposures and a no-direct-light reference."""
    first = length == 3.0
    # Below one grid step the yield is nearly proportional to length.
    # The final template, with zero direct light, is the reference.
    light = np.vstack(
        (light, light[first] / 3.0, light[first] * (2.0 / 3.0), np.zeros(light.shape[1]))
    )
    length = np.r_[length, length[first] / 3.0, 2.0 * length[first] / 3.0, 0.0]
    return light, length


@lru_cache(maxsize=1)
def _templates():
    """Tabulate the direct beam light and its local average on other modules."""
    positions, _, lookup, *_ = water("pion")
    average, _ = other_modules(positions, lookup)

    # Use the same pion range table as the initial endpoint. Keep tracks
    # above the light margin, thinning nearly identical high-energy cones.
    light, _, extent, length, *_ = library("pion")
    eligible = np.flatnonzero((length <= 60.0) & (extent >= length + 11.5) & (length % 3.0 == 0.0))
    r = extent[eligible]
    bins = np.column_stack((length[eligible], np.floor(45.0 * np.log(r / (r + 12.0)))))
    chosen = eligible[np.unique(bins, axis=0, return_index=True)[1]]
    light = light[chosen].astype(float)
    length = length[chosen]
    light, length = substep_templates(light, length)
    return lookup, average, length, 0.9 * light, 0.9 * (average @ light.T).T


def estimate(ids, charges, beam, depth_cm):
    """Return an entrance depth only when two light profiles contradict the tag."""
    if depth_cm <= 10.0:
        return None
    lookup, average, length, signal, blurred = _templates()
    index = lookup[ids]
    y = np.bincount(index, weights=charges / GAIN, minlength=signal.shape[1])
    hit = np.flatnonzero(y > 0.0)
    floor = 0.02 * y.sum() / len(y)
    # For each hypothesis subtract its own contribution to the smoothed
    # field. Leave a nonzero floor for diffuse background.
    total = signal + np.maximum(floor, (average @ y)[None, :] - blurred)
    ratio = np.log(total[:, hit] / total[-1, hit])
    cost = total.sum(1) - total[-1].sum()
    score = y[hit] @ ratio.T - cost
    capped = np.minimum(y[hit], 3.0) @ ratio.T - cost
    best = int(np.argmax(score))
    robust = int(np.argmax(capped))
    if not (0.0 < length[best] <= _MAX_SHORT_CM and 0.0 < length[robust] <= _MAX_SHORT_CM):
        return None
    # Require an upstream shift larger than one PMT diameter.
    if depth_cm <= length[best] + 7.7 or score[best] <= _CONTRAST:
        return None
    long = length >= _LONG_CM
    gap = min(score[best] - score[long].max(), capped[robust] - capped[long].max())
    if gap <= _CONTRAST:
        return None

    assigned = np.bincount(index, weights=charges * beam / GAIN, minlength=len(y))[hit]
    proposal = y[hit] * signal[best, hit] / total[best, hit]
    overlap = (
        2.0 * np.minimum(assigned, proposal).sum() / max(1.0e-8, assigned.sum() + proposal.sum())
    )
    if overlap >= _MAX_OVERLAP:
        return None
    return dict(
        depth=float(length[robust]),
        uncapped=float(length[best]),
        overlap=float(overlap),
        contrast=float(gap),
    )
