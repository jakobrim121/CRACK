"""Compare objective traces, including bounds and early-exit conditions."""

import numpy as np
import pytest
from scipy.optimize import minimize as reference


@pytest.mark.parametrize("size", [1, 3, 7, 15])
@pytest.mark.parametrize(
    "limits", [{}, {"maxls": 4, "ftol": 2.0e-8, "gtol": 8.0e-6}, {"maxiter": 3}, {"maxfun": 5}]
)
def test_paired_objective_matches_general_driver(size, limits):
    from wcte_duet._solver.analytic_minimum import minimize

    rng = np.random.default_rng(631 + size)
    a = rng.normal(size=(2 * size, size))
    d = rng.normal(size=2 * size)
    init = np.linspace(-1.0, 2.0, size)
    bounds = [(-0.5, 0.9)] * size

    def evaluate(solve):
        trace = []

        def loss(x):
            trace.append(x.copy())
            u = a @ x - d
            return 0.5 * (u @ u) + np.sum(np.exp(x)), a.T @ u + np.exp(x)

        result = solve(loss, init, method="L-BFGS-B", bounds=bounds, jac=True, options=limits)
        return result, trace

    base, points = evaluate(reference)
    test, q = evaluate(minimize)
    np.testing.assert_array_equal(points, q)
    for field in ["x", "jac", "fun", "nit", "nfev", "njev", "success", "status", "message"]:
        np.testing.assert_array_equal(test[field], base[field])
