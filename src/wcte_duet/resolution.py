"""Report how many distinct images the fitted charge patterns support.

Two proportional components can be equally good explanations of one
optical image. This test acts on measured prompt charge shares only.
It never discards the underlying particle hypothesis.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.special import xlogy

from .continuity import TIME_SCALE_NS

MIN_SHARED_MASS = 0.90
MAX_CONTRAST_BITS = 1.0


@dataclass(frozen=True)
class PairReview:
    """Diagnostic for a pair of one-based mixed columns with substantial overlap."""

    left: int
    right: int
    overlap: float
    contrast_bits: float
    delay_ns: float
    majority_pmts: int
    hadronic_match: float
    reason: str

    @property
    def unresolved(self) -> bool:
        return self.reason == "indistinguishable"


def _hadronic_match(pattern: NDArray, hadronic: NDArray, weight: NDArray) -> float:
    """Highest capped-charge Dice against any non-background hadronic component."""
    other = hadronic[:, 1:]
    common = weight @ np.minimum(pattern[:, None], other)
    total = weight @ pattern + weight @ other
    return float(np.max(2 * common / np.maximum(total, 1e-12), initial=0))


def assess_pairs(
    fractions: NDArray,
    tag: int,
    hadronic: NDArray,
    charges_pe: NDArray,
    times_ns: NDArray,
    *,
    joint_shower: bool,
) -> tuple[PairReview, ...]:
    """Conservatively identify proportional assignments with no independent support."""
    weight = np.minimum(charges_pe, 2.0)
    mass = weight @ fractions
    reviews = []
    for left, right in combinations(range(1, fractions.shape[1]), 2):
        if min(mass[left], mass[right]) <= 1e-9:
            continue
        a, b = fractions[:, left], fractions[:, right]
        u, v = weight * a / mass[left], weight * b / mass[right]
        overlap = float(np.minimum(u, v).sum())
        if overlap < 0.5:
            continue

        # How much spatial information is lost by using the same a:b ratio
        # on every PMT? This is a weighted Jensen-Shannon divergence times
        # total capped charge. It is a diagnostic, not a calibrated p-value.
        combined = np.maximum(a + b, 1e-16)
        total = mass[left] + mass[right]
        local = xlogy(a, (a / combined) * (total / mass[left]))
        local += xlogy(b, (b / combined) * (total / mass[right]))
        bits = max(0.0, float(weight @ local / np.log(2.0)))
        delay = abs(float((u - v) @ (times_ns - np.median(times_ns))))
        majority = int(np.count_nonzero(np.maximum(a, b) > 0.5))
        match = max(_hadronic_match(x, hadronic, weight) for x in (a, b))

        if tag in (left, right):
            reason = "incident candidate"
        elif match >= 0.5:
            reason = "hadronic support"
        elif not joint_shower:
            reason = "separate source hypotheses"
        elif overlap < MIN_SHARED_MASS or bits >= MAX_CONTRAST_BITS:
            reason = "distinct light patterns"
        elif majority:
            reason = "independently owned PMT"
        elif delay >= TIME_SCALE_NS / 2:
            reason = "timing separation"
        else:
            reason = "indistinguishable"
        reviews.append(PairReview(left, right, overlap, bits, delay, majority, match, reason))
    return tuple(reviews)


def image_groups(count: int, reviews: tuple[PairReview, ...]) -> tuple[tuple[int, ...], ...]:
    """Combine only mutually indistinguishable pairs. Keep the column lineage."""
    candidates = [r for r in reviews if r.unresolved]
    allowed = {(r.left, r.right) for r in candidates}
    groups = [(i,) for i in range(1, count + 1)]
    for pair in sorted(candidates, key=lambda r: (r.contrast_bits, r.left, r.right)):
        left = next(g for g in groups if pair.left in g)
        right = next(g for g in groups if pair.right in g)
        if left == right:
            continue
        # A~B and B~C alone are insufficient to collapse A and C.
        merged = tuple(sorted(left + right))
        if all(edge in allowed for edge in combinations(merged, 2)):
            groups.remove(left)
            groups.remove(right)
            groups.append(merged)
    return tuple(sorted(groups))
