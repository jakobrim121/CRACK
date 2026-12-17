"""Estimate emitting lengths before starting the calibrated trajectory fit."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy.optimize import brentq

from ..charged_chain.chain_soft_search import canonical
from ..charged_chain.chain_sources import interactions, paths
from ..detector.wctering.likelihood.crossing import intervals


_FIXED_RECOIL = ContextVar("fixed_recoil", default=False)


@contextmanager
def fixed_recoil(enabled):
    token = _FIXED_RECOIL.set(enabled)
    try:
        yield
    finally:
        _FIXED_RECOIL.reset(token)


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    return np.interp(np.asarray(quantiles) * cdf[-1], cdf, values[order])


def allowed_chord(centre, direction):
    """Take the contiguous water interval closest to the optical centre."""
    try:
        water = intervals(centre, direction)
    except (ValueError, ArithmeticError):
        return None
    a, b = min(water, key=lambda p: max(p[0]["t"], -p[1]["t"], 0.0))
    return a["t"] + 1e-3, b["t"] - 1e-3


def recoil_start(model, x):
    """Raise incoming ranges just enough to make the same spatial path feasible."""
    x = canonical(model, x)
    if x is None or not np.all(np.isfinite(x)):
        return None
    for j in reversed(range(len(model.particles) - 1)):
        index = 9 + 9 * j
        length = x[index] * x[index + 1]
        cached = _FIXED_RECOIL.get()
        if cached:
            if cached == "local":
                from .seed_recoil_value import prepare
            else:
                from .recoil_repair import prepare

            evaluate = prepare(x[: model.ng], model.particles, j)

            def surplus(ran):
                x[index : index + 2] = ran, length / ran
                return evaluate(ran, x[index + 1])
        else:

            def surplus(ran):
                x[index : index + 2] = ran, length / ran
                return interactions(paths(x[: model.ng]), model.particles)[0][j] - 1e-7

        start = x[index]
        initial = surplus(start)
        if not np.isfinite(initial):
            return None
        if initial >= 0.0:
            continue
        high = model.bounds[index][1] * (1 - 1e-10)
        if high <= start:
            return None
        upper = surplus(high)
        if not np.isfinite(upper) or upper < 0.0:
            return None
        try:
            root = brentq(surplus, start, high, xtol=1e-9)
        except ValueError:
            # A trial can leave the calibrated range within the bracket.
            return None
        surplus(root)
    return x
