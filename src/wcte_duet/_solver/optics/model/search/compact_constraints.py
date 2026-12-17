"""Small fixed-size recoil and active-dome calculations on a single charged trajectory."""

from functools import lru_cache
import math
import numpy as np
from numba import njit


@lru_cache(maxsize=16)
def derivative(spline):
    return spline.derivative()


@njit(cache=True)
def recoil_gradients(x, a, b, na, nb, cosine, ea, eb, pa, pb, da, db, targets, residuals):
    momentum2 = max(pa * pa + pb * pb - 2.0 * pa * pb * cosine, 0.0)
    values = np.empty(len(targets))
    jac = np.zeros((len(targets), len(x)))
    for i in range(len(targets)):
        recoiling = math.sqrt(residuals[i] * residuals[i] + momentum2)
        den = max(recoiling, 1.0e-12)
        u = 1.0 - (pa - pb * cosine) * ea / (den * pa)
        v = -1.0 - (pb - pa * cosine) * eb / (den * pb)
        w = pa * pb / den
        for j in range(3):
            jac[i, 3 + j] = w * (b[j] - cosine * a[j]) / na / 1000.0
            jac[i, 6 + j] = w * (a[j] - cosine * b[j]) / nb / 1000.0
        jac[i, 9] = u * 1000.0 * (1.0 - x[10]) * da / 1000.0
        jac[i, 10] = -u * 1000.0 * x[9] * da / 1000.0
        jac[i, 11] = v * 1000.0 * db / 1000.0
        values[i] = (ea + targets[i] - eb - recoiling + 0.02) / 1000.0
    return values, jac


@njit(cache=True)
def interior_panels(cut, f, step):
    items = [0.0, 0.25, 0.5, 0.75, 1.0, cut]
    while 0.0 < step < 1.0:
        items.append(step)
        step *= 4.0
    if f > 0.0:
        for fraction in (0.5, 0.25, 0.1, 0.01, 0.001, 0.0001):
            u = (1.0 - fraction) / f
            if 0.0 < u < 1.0:
                items.append(u)
    return np.unique(np.array(items))
