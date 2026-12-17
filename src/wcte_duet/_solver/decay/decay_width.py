"""Margins relative to the maximum pion decay opening.
All tests depend only on the measured turn and the fitted optical and diffusion widths.
"""

import numpy as np


def decisions(record, test, flags):
    if not record or not flags or not np.isfinite(flags["max_angle"]):
        return {}
    # Compare the measured turn and a one or two projected sigma interval
    # with the largest lab deflection compatible with the decay kinematics.
    t = test["turn"]
    sigma = np.hypot(test["sigma"], test["optical"])
    assert np.isclose(t**2 / sigma**2, record["sq"])
    slack = (flags["max_angle"] - t) / sigma
    margin = (1.0 - 1.0 / record["score"]) * t / sigma
    limit = record["sq"] < 3.0 * record["logn"]
    optic = record["gap"] < 3.0 * record["logn"]
    return {
        n: bool(z)
        for n, z in dict(
            insideW=limit and slack > 1.0,
            deepW=limit and slack > 2.0,
            nearW=limit and slack > 1.0 and margin < 1.0,
            edgeW=limit and slack > 1.0 and margin < 1.645,
            directW=optic and slack > 1.0,
            checkW=limit and slack > 1.0 and optic,
            robustW=limit and slack > 1.0 and margin < 1.0 and optic,
            weakW=limit and slack > 2.0 and margin < 1.0,
        ).items()
    }
