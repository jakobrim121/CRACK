"""Optional light-balance test for simulated negative pions in WCTE.

The existence of a capture at rest is not evidence for an in-flight
interaction. Compare residual light to a generous model of what a capture
could have produced. This finite grid is not a kinematic bound.
"""

import numpy as np
from numpy.typing import NDArray

from ._capture_grid import DEPTH_CM, MAXIMUM

# These response constants match the calculation used to generate the grid.
_GAIN = 1.05270897
_SHAPE = 5.113466869


def thresholds(depth_cm: float) -> tuple[float, float, float]:
    """Add two nominal fluctuations and a further 20% allowance on full PE."""
    i = int(np.argmin(np.abs(DEPTH_CM - depth_cm)))
    total, capped, occupancy = MAXIMUM[i]
    return (
        1.2 * (total + 2.0 * np.sqrt(_GAIN * (1.0 + 1.0 / _SHAPE) * total)),
        capped + 2.0 * np.sqrt(2.0 * capped),
        occupancy + 2.0 * np.sqrt(occupancy),
    )


def excess_light(ids: NDArray, charges: NDArray, beam: NDArray, optical_beam: NDArray) -> bool:
    """Check three measures of light remaining after both incident fits.

    The caller checks the survey, particle hypothesis, prompt selection,
    distinct channels, lack of a decay tag and absence of a standard tag.
    """
    # The least demanding tabulated comparison sets a safe early exit.
    if charges.sum() < MAXIMUM[:, 0].min():
        return False
    from ._solver.decay.pion_stop import profile, table

    ranges, _, _, correction = table()
    affinity, _, fitted_range = profile(ids, charges, np.column_stack((1.0 - beam, beam)), "pion")
    if affinity[0] < 0.5:
        return False
    depth = fitted_range[0] + correction - ranges[0]
    full_limit, capped_limit, support_limit = thresholds(depth)

    # The two readouts are alternatives on the same pulse. Reserve the larger
    # incoming share once. Discount a local burst for the full PE comparison.
    residual = 1.0 - np.maximum(beam, optical_beam)
    charge_per_module = np.bincount(ids // 100, weights=charges * residual)
    return bool(
        charges @ residual - charge_per_module.max() > full_limit
        and np.minimum(charges, 2.0) @ residual > capped_limit
        and residual.sum() > support_limit
    )
