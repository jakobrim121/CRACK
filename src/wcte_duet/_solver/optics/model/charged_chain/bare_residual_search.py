"""Find a missed charged section before an electron can absorb its light.

The earlier residual scan started from a primary plus a free electron. That
is useful for rejecting soft background, but can hide a weak second hadron.
This complementary search starts from each fitted primary-only hypothesis.
It retains the old full bank and uses exactly the same final likelihood,
constraints and count rules. Residual scores propose starts only.
"""

import numpy as np
from scipy.optimize import brentq
from .chain_sources import paths, interactions
from ..bridge_soft_mesh.material import material, bounded_path


def repair_energy(model, x):
    """Raise incoming energy only when needed for a feasible starting point.

    The path length and spatial curve stay fixed. The old residual search simply
    discarded these starts. Here the unchanged recoil constraint determines the
    minimum permissible incoming range, as in the qualified optical-chain search.
    """
    x = x.copy()
    # The source already canonicalizes machine-roundoff at its closed table
    # boundary. Apply that identical rule before the recoil calculation too:
    # multiplying the largest allowed metre value by 1000 can exceed the
    # millimetre endpoint by one floating-point step.
    for leg, ((path, _), particle) in enumerate(zip(paths(x[: model.ng]), model.particles)):
        safe = bounded_path(path, material(particle)["maximum_range_mm"])
        start = 9 + 9 * leg
        x[start : start + 2] = safe[9:11]
    length = x[9] * x[10]

    def surplus(ran):
        x[9:11] = ran, length / ran
        return interactions(paths(x[: model.ng]), model.particles)[0][0]

    initial = x[9]
    initial_surplus = surplus(initial)
    assert np.isfinite(initial_surplus), (model.particles, x)
    if initial_surplus >= 1e-7:
        return x
    # Use the actual closed endpoint. Shrinking it by a relative epsilon can
    # move it BELOW a starting range already at that endpoint. Preserving a
    # full-length path there would then give fraction > 1 and negative residual
    # range. Such a start has no higher-energy repair; reject it directly.
    endpoint = np.r_[x[:9], model.bounds[9][1], 0.0, x[11]]
    maximum = bounded_path(endpoint, material(model.particles[0])["maximum_range_mm"])[9]
    if maximum <= initial:
        return None
    maximum_surplus = surplus(maximum)
    assert np.isfinite(maximum_surplus), (model.particles, x)
    if maximum_surplus < 1e-7:
        return None
    root = brentq(lambda r: surplus(r) - 1e-7, initial, maximum, xtol=1e-10)
    surplus(root)
    return x
