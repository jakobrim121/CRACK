"""Tight driver for repeated small, bounded fits with analytic derivatives.

Each optical evaluation already computes the objective and gradient in a
single pass. Feed the pair directly to SciPy's L-BFGS-B routine. Retain the
same starting point, memory, line search, precision and stopping rules as
scipy.optimize.minimize. Never change a global SciPy binding.

Only the exact interface used by the pinned SciPy build is eligible. Other
versions, callbacks, finite differences and unfamiliar options use SciPy's
general driver. This internal helper only serves the selected optical fits.
"""

import numpy as np
import scipy
from scipy.optimize import OptimizeResult, minimize as general_minimize

if scipy.__version__ == "1.17.1":
    from scipy.optimize import _lbfgsb_py as library
else:
    library = None

_OPTIONS = frozenset(("maxiter", "ftol", "gtol", "maxls", "maxfun"))


def minimize(fun, x0, *args, method=None, jac=None, bounds=None, options=None, **kwargs):
    """Fast path for joint value/gradient objectives with strict box bounds."""
    options = options or {}

    def fallback():
        return general_minimize(
            fun, x0, *args, method=method, jac=jac, bounds=bounds, options=options, **kwargs
        )

    if (
        library is None
        or args
        or kwargs
        or method != "L-BFGS-B"
        or jac is not True
        or not isinstance(bounds, (list, tuple))
        or not _OPTIONS.issuperset(options)
    ):
        return fallback()
    start = np.asarray(x0)
    if start.dtype != np.float64 or start.ndim != 1 or not len(start):
        return fallback()
    box = np.asarray(bounds, dtype=float)
    if box.shape != (start.size, 2) or not np.isfinite(box).all() or np.any(box[:, 0] >= box[:, 1]):
        return fallback()
    lower, upper = np.ascontiguousarray(box.T)
    x = np.clip(start, lower, upper)
    return _iterate(fun, x, lower, upper, **options)


def _iterate(
    fun,
    x,
    lower,
    upper,
    *,
    maxiter=15000,
    maxfun=15000,
    ftol=2.220446049250313e-9,
    gtol=1.0e-5,
    maxls=20,
):
    """Drive the pinned binary's reverse-communication interface."""
    n = x.size
    memory = 10
    # The array dimensions and integer status codes follow setulb.
    # Bound code 2 means both ends are finite for every coordinate.
    bound = np.full(n, 2, dtype=np.int32)
    task = np.zeros(2, dtype=np.int32)
    line = np.zeros_like(task)
    work = np.zeros((2 * memory + 5) * n + (11 * memory + 8) * memory)
    integers = np.zeros(3 * n, dtype=np.int32)
    logical = np.zeros(4, dtype=np.int32)
    istate = np.zeros(44, dtype=np.int32)
    state = np.zeros(29)
    tolerance = ftol / np.finfo(float).eps
    calls = steps = 0
    value = np.array(0.0)
    gradient = np.zeros(n)
    old_x = None
    while True:
        library._lbfgsb.setulb(
            memory,
            x,
            lower,
            upper,
            bound,
            value,
            gradient,
            tolerance,
            gtol,
            work,
            integers,
            task,
            logical,
            istate,
            state,
            maxls,
            line,
        )
        if task[0] == 3:
            # Evaluate once for identical consecutive points, as in
            # SciPy's ScalarFunction. Keep the caller's arrays isolated.
            if old_x is None or not np.array_equal(old_x, x):
                old_x = x.copy()
                value, derivative = fun(x.copy())
                calls += 1
            gradient = np.array(derivative, dtype=float, order="C", copy=True)
        elif task[0] == 1:
            steps += 1
            if steps >= maxiter:
                task[:] = (5, 504)
            elif calls > maxfun:
                task[:] = (5, 502)
        else:
            break
    status = 0 if task[0] == 4 else (1 if calls > maxfun or steps >= maxiter else 2)
    message = library.status_messages[task[0]] + ": " + library.task_messages[task[1]]
    return OptimizeResult(
        x=x,
        fun=value,
        jac=gradient,
        nit=steps,
        nfev=calls,
        njev=calls,
        status=status,
        success=status == 0,
        message=message,
    )
