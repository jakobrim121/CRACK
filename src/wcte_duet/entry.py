"""Check whether a proposed incoming track points toward the observed light."""

import numpy as np
from numpy.typing import NDArray

_WATER_INDEX = 1.344
_PHOTOCATHODE_RADIUS_CM = 3.85


def forward_fraction(xyz_cm: NDArray, charges_pe: NDArray, incoming: NDArray) -> float | None:
    """Fraction of capped incoming charge within the direct forward cone.

    Tube positions must be relative to the nominal beam entrance with +z
    along the beam. A straight relativistic track in water emits at most
    arccos(1/n) from +z. Emission farther along that track makes the angle
    seen from the entrance even smaller. Allow one photocathode radius
    at the distance of each tube. Reflections, beam divergence and particle
    deflections can send real prompt charge outside this idealized cone.

    Clip each measured pulse to 2 PE before sharing its charge among tracks.
    This limits the influence of isolated bright pulses on the diagnostic.
    Leave the physical charge estimate and partition unchanged.
    """
    weights = np.minimum(charges_pe, 2.0) * incoming
    total = weights.sum()
    if total <= 0:
        return None
    x, y, z = xyz_cm.T
    polar_angle = np.arctan2(np.hypot(x, y), z)
    distance = np.linalg.norm(xyz_cm, axis=1)
    tolerance = np.arctan2(_PHOTOCATHODE_RADIUS_CM, distance)
    excess = polar_angle - np.arccos(1.0 / _WATER_INDEX)
    return float(np.clip((weights @ (excess <= tolerance)) / total, 0.0, 1.0))
