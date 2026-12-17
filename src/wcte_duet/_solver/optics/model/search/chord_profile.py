"""Profile light along one coherent trajectory before testing residual rings."""

import numpy as np
from wcte_duet._solver.analytic_minimum import minimize


def profile(shapes, obs, ix, start, budget=72):
    """Fit bounded photon intensities in linear coordinates at fixed geometry."""
    scale = max(obs.q.sum() / obs.gain, 1.0)
    maximum = 1e6 / scale

    def objective(a):
        ll, derivative = obs.score(scale * (a @ shapes), ix)
        return -ll / scale, shapes @ derivative

    result = minimize(
        objective,
        np.asarray(start) / scale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-10, maximum)] * len(shapes),
        options=dict(maxiter=budget, ftol=1e-12, gtol=1e-8),
    )
    value, gradient = objective(result.x)
    blocked = ((result.x <= 1.01e-10) & (gradient >= 0)) | ((result.x >= maximum) & (gradient <= 0))
    error = float(np.max(np.abs(gradient[~blocked]), initial=0.0))
    if error > 5e-6:
        # A nearly empty longitudinal bin can make L-BFGS-B stop on its
        # objective tolerance. Restart in the same positive intensity box.
        result = minimize(
            objective,
            result.x,
            jac=True,
            method="SLSQP",
            bounds=[(1e-10, maximum)] * len(shapes),
            options=dict(maxiter=100, ftol=1e-13),
        )
        value, gradient = objective(result.x)
        blocked = ((result.x <= 1.01e-10) & (gradient >= 0)) | (
            (result.x >= maximum) & (gradient <= 0)
        )
        error = float(np.max(np.abs(gradient[~blocked]), initial=0.0))
    return -value * scale, result.x * scale, error
