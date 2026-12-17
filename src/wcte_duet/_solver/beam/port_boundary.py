"""Early-vertex refinement and a two-part tag check. All arguments are measured.
The prior widths are the same as the path parametrisation (3 cm and 30 mrad).
The first-pitch region is a search heuristic, not an axial resolution threshold.
"""

import numpy as np

PITCH = 7.9883


def region(r, point=2.0, direction=2.0, span=1.0, interior=True):
    aim = np.hypot(r["entry"] / 3.0, np.deg2rad(r["direction"]) / 0.030)
    return (
        aim < point
        and r["turn_score"] > np.log(19.0)
        and np.deg2rad(r["turn"]) >= direction * 0.030
        and r["depth"] <= span * PITCH
        and (not interior or 0.77 < r["amp"] < 1.25)
    )
