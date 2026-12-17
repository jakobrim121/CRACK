"""Test a short deflection followed by a second resolved elastic turn."""

import numpy as np

from .elastic_changes import ElasticPath
from .local_interaction import direction_chart
from ..counting import track_counting


class ResolvedTurns(ElasticPath):
    """Fit the charge inside the two-turn hypothesis instead of letting it merge."""

    def full(self, coordinates):
        physical, jac, margins, derivatives = super().full(coordinates)
        starts = np.array([3, 12, 21])
        axes = np.stack([physical[a : a + 3] for a in starts])
        slopes = np.stack([jac[a : a + 3] for a in starts])
        cosine = np.einsum("ij,ij->i", axes[:-1], axes[1:])
        d_cosine = np.einsum("ijk,ij->ik", slopes[:-1], axes[1:]) + np.einsum(
            "ijk,ij->ik", slopes[1:], axes[:-1]
        )
        # A small numerical margin keeps accepted optimizer points strictly
        # on the resolved side of the public angle boundary.
        remaining = track_counting.get().merge_cosine - 1.0e-6 - cosine
        return physical, jac, np.r_[margins, remaining], np.vstack([derivatives, -d_cosine])


def short_starts(model, base, minimum_angle):
    from ..model.search.joined_segments import arc
    from .value_only_receiver import seed_log_likelihood

    total = base[9] * base[10]
    lengths = (0.022, 0.040, 0.065)
    phi = 2.0 * np.pi * np.arange(8) / 8.0
    offsets = np.column_stack([np.cos(phi), np.sin(phi)])
    records = []
    locations = np.linspace(0.2, 0.78, 9)
    for first in locations:
        front = arc(base[:12], 0.0, first)
        if front is None:
            continue
        for length in lengths:
            cut = first + length / total
            if cut >= 0.91:
                continue
            middle, last = arc(base[:12], first, cut), arc(base[:12], cut, 1.0)
            if middle is None or last is None:
                continue
            chart = direction_chart(middle[3:6])
            for turn in (1.50 * minimum_angle, 2.35 * minimum_angle):
                directions = np.cos(turn) * middle[3:6] + np.sin(turn) * (offsets @ chart)
                for axis in directions:
                    center = np.r_[axis, np.zeros(3), middle[9:12]]
                    candidate = np.r_[
                        base[:3],
                        front[3:6],
                        np.zeros(3),
                        front[9:12],
                        center,
                        last[3:6],
                        np.zeros(3),
                        last[9:12],
                        base[-2:],
                    ]
                    records.append((seed_log_likelihood(model, candidate), candidate))
    return sorted(records, key=lambda r: -r[0])
