"""Test whether a lower-count fit preserves two split parts of the same ring."""

from itertools import combinations, permutations

import numpy as np


def merge_assignments(prediction, lower):
    """Return each proposed pair and its forward, reverse and member retention."""
    previous = prediction["fractions"][:, 1:]
    new = lower[:, 1:]
    sizes = previous.shape[1], new.shape[1]
    if sizes not in ((2, 1), (3, 2)):
        raise ValueError("Expected deletion of one fitted ring by merging a pair")
    q = np.minimum(prediction["charges"], 2.0)
    original_mass = np.maximum(q @ previous, 1e-12)
    lower_mass = np.maximum(q @ new, 1e-12)
    result = []
    for pair in combinations(range(sizes[0]), 2):
        remaining = tuple(j for j in range(sizes[0]) if j not in pair)
        for order in permutations(range(sizes[1])):
            groups = (pair,) if not remaining else (pair, remaining)
            grouped = np.column_stack([previous[:, group].sum(1) for group in groups])
            overlap = q @ np.minimum(grouped, new[:, order])
            forward = float(np.min(overlap / lower_mass[list(order)]))
            reverse = float(np.min(overlap / np.maximum(q @ grouped, 1e-12)))
            member = min(
                float((q @ np.minimum(previous[:, j], new[:, k])) / original_mass[j])
                for group, k in zip(groups, order, strict=True)
                for j in group
            )
            result.append((pair, (forward, reverse, member)))
    return result
