"""Look for missed tracks after fitting the directional soft background.

The earlier residual search ran before fitting electron light, so its peaks
could describe that background or duplicate the dominant track. This search
uses the complete one-core model. Its score only proposes starting points;
the unchanged full physical likelihood decides every fitted result.
"""

import numpy as np


def axis_grid(count=768):
    index = np.arange(count) + 0.5
    z = 1 - 2 * index / count
    phi = index * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - z * z)
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi), z])
