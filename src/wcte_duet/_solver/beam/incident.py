"""Beam-column identification using only the aperture, PMT data and existing ring charge shares."""

import numpy as np
from functools import lru_cache
from .. import detector_profile


@lru_cache(2)
def channel_positions():
    # Native WCSim frame, beam-centred entrance along +z. Units cm.
    geo = detector_profile.tubes()
    ids = geo[:, 1].astype(int) * 100 + geo[:, 2].astype(int) - 1
    pos = np.full((max(ids) + 1, 3), np.nan)
    pos[ids] = geo[:, 3:6] - [0.0, -42.476249695, -134.8763]
    return pos
