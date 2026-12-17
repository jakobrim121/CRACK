"""Conservative transfer of measured light between complete detector fits."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Transfer:
    lower_is_first: bool
    new_members: tuple
    retained_pmts: tuple
    available_pmts: tuple
    lower_pmts: tuple

    def accept(self, minimum, require_retention=False):
        return all(v >= minimum for v in self.available_pmts) and (
            not require_retention or all(v >= minimum for v in self.retained_pmts)
        )


def compare_light(first, second, charge):
    """Compare detector partitions AFTER their usual integer PE decisions.

    The possible common support is an upper bound. It cannot establish
    the true origin of a photon on a shared PMT. The fit law still decides
    which geometry to use when the two multiplicities agree.
    """
    if first.shape == second.shape:
        return None
    assert first.shape[0] == second.shape[0] == len(charge)
    order = first.shape[1] < second.shape[1]
    low, high = (first, second) if order else (second, first)
    q = np.minimum(np.asarray(charge), 2.0)
    old = low[:, 1:].T
    new = high[:, 1:].T
    intersection = np.minimum(old[:, None, :], new[None, :, :]) @ q
    mass = (old @ q)[:, None] + (new @ q)[None, :]
    dice = np.divide(2.0 * intersection, mass, out=np.zeros_like(mass), where=mass > 0.0)
    i, j = linear_sum_assignment(-dice)
    extra = sorted(set(range(len(new))) - set(j))
    bg = low[:, 0]

    def support(x):
        return tuple(map(int, np.count_nonzero(x > 1.0e-10, axis=1)))

    return Transfer(
        order,
        tuple(extra),
        support(np.minimum(old[i], new[j])),
        support(np.minimum(new[extra], bg)),
        support(np.maximum(0.0, new[extra] + bg - 1.0)),
    )


def decision(first, second, charge, minimum, *, require_retention=False):
    """Return the index of the preferred detector prediction and the evidence."""
    t = compare_light(first, second, charge)
    if t is None:
        return 1, None
    keep = t.accept(minimum, require_retention)
    return int(t.lower_is_first == keep), t
