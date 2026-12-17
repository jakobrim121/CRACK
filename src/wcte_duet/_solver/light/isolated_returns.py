"""Conditional evidence for optical returns in the remaining unreported pulse times."""

from functools import lru_cache
from scipy.special import ndtr, roots_legendre, logsumexp
from .supported_coherence import jitter, fit_point, C, N_GROUP
from .echo_selection import kernel
import numpy as np
from numba import njit


@lru_cache(1)
def optics():
    ids, mod, K = kernel()
    return {int(t): j for j, t in enumerate(ids)}, mod.ravel(), np.ascontiguousarray(K)


@njit(cache=True)
def convolve(R, t, g, marks, w, F, nmod, nt, lag):
    n = F.shape[1]
    pulses = np.zeros((nmod, nt, n))
    for i in range(len(t)):
        b = int(t[i])
        a = t[i] - b
        for j in range(n):
            q = F[i, j] * w[i]
            pulses[g[i], b, j] += (1.0 - a) * q
            pulses[g[i], b + 1, j] += a * q
    field = np.zeros((len(R), nt + lag, n))
    for m in range(nmod):
        for u in range(nt):
            for j in range(n):
                q = pulses[m, u, j]
                if q <= 0.0:
                    continue
                for i in range(len(R)):
                    for b in range(lag):
                        field[i, u + b, j] += q * marks[R[i], m, b]
    return field


def recover(Q, T, ids, X, updated, gate, npe, *, order_nodes=32, complete=False):
    """Return an updated copy of a one-source fit and the per-event timing evidence."""
    if updated.shape != (len(ids), 2):
        raise ValueError("One registered group required")
    lo, hi = gate
    w = np.minimum(Q, 2.0)
    bg = updated[:, 0]
    use = bg > 1.0e-10
    if not use.any():
        return updated, dict(n=0, mass=0.0, mean=None, gain=None)
    if hi <= lo or np.any((T < lo) | (T >= hi)):
        raise ValueError("Inconsistent prompt window")
    order, mod, K = optics()
    I = np.asarray([order[int(t)] for t in ids])
    clock = T - lo
    nt = int(np.ceil(hi - lo)) + 2
    lag = K.shape[2] if complete else min(nt, K.shape[2])
    field = convolve(I[use], clock, mod[I], K, w, updated, K.shape[1], nt, lag)
    # Retain the binned lag distribution. Convolve the emission and
    # receiving readout resolutions and normalize on the trigger gate.
    axis = np.arange(field.shape[1])
    sigma = np.sqrt(jitter(Q[use]) ** 2 + jitter(np.ones(int(use.sum()))) ** 2)
    span = hi - lo
    t = clock[use]
    q = w[use] * bg[use]
    dif = axis[None, :] - t[:, None]
    f = np.exp(-0.5 * (dif / sigma[:, None]) ** 2) / (np.sqrt(2.0 * np.pi) * sigma[:, None])
    G = ndtr((span - axis[None, :]) / sigma[:, None]) - ndtr(-axis[None, :] / sigma[:, None])
    V = np.einsum("it,itj->ij", f, field)
    mass = np.einsum("it,it->i", G, field.sum(2))
    W = np.maximum(1.0e-240, mass)
    # Estimate the measured unreported time profile with the same
    # jitter, leaving out the whole receiving module. One unit of
    # diffuse light keeps the predictive density positive.
    z = mod[I[use]]
    other = (z[:, None] != z[None, :]) * q[None, :]
    d = np.sqrt((sigma[:, None] ** 2 + sigma[None, :] ** 2) * 0.5)
    r = ndtr((span - t[None, :]) / d) - ndtr(-t[None, :] / d)
    e = np.exp(-0.5 * ((t[:, None] - t[None, :]) / d) ** 2) / (np.sqrt(2.0 * np.pi) * d * r)
    empirical = (1.0 / span + np.sum(other * e, axis=1)) / (1.0 + other.sum(1))
    h, p = roots_legendre(order_nodes)
    h = (0.5 + 0.5 * h)[:, None]
    logp = np.log(p * 0.5)
    # Right tail of the same predictive density after the measured trigger.
    tail = ndtr((span - axis[None, :]) / sigma[:, None]) - ndtr(
        (t[:, None] - axis[None, :]) / sigma[:, None]
    )
    later = np.einsum("it,itj->ij", tail, field) / W[:, None]
    pmore = ndtr((span - t[None, :]) / d) - ndtr((t[:, None] - t[None, :]) / d)
    later_bg = ((span - t) / span + np.sum(other * (pmore / r), axis=1)) / (1.0 + other.sum(1))
    signal = np.zeros(len(t))
    status = bg[use]
    for col in updated[:, 1:].T:
        y = col * w
        ok = y > 1.0e-10
        origin, _ = fit_point(X[ok], y[ok] / y[ok].sum(), T[ok])
        front = (
            origin[3] + (1000.0 * N_GROUP / C) * np.linalg.norm(X[use] - origin[:3], axis=1) - lo
        )

        def response(mu, sd):
            norm = ndtr((span - mu) / sd) - ndtr(-mu / sd)
            return np.exp(-0.5 * ((t - mu) / sd) ** 2) / (
                np.sqrt(2.0 * np.pi) * sd * np.maximum(norm, 1.0e-18)
            )

        clock_width = jitter(Q[use])
        signal += col[use] * (
            0.84 * response(front, clock_width)
            + 0.16 * response(front + 1.5, np.sqrt(9.0 + clock_width**2))
        )
    density = V / W[:, None]
    light = signal + status * ((1.0 - h) * empirical + h * density.sum(1))
    reference = signal + status * empirical
    ll = np.log(np.maximum(light, 1.0e-260) / np.maximum(reference, 1.0e-260)).sum(1) + logp
    gain = logsumexp(ll)
    posterior = np.exp(ll - gain)
    first = posterior @ (h * status / np.maximum(1.0e-270, light))
    residual = posterior @ ((light - signal) / np.maximum(1.0e-270, light))
    direct = density[:, 1] * first
    future = (1.0 - h) * later_bg + h * later.sum(1)
    weight = posterior @ (h / np.maximum(1.0e-270, future))
    delayed = later[:, 1] * weight
    count = (npe[use] - 1.0) * status
    prob = (direct + count * delayed) / np.maximum(1.0e-270, residual + count)
    if not np.isfinite(prob).all() or prob.max() > 1.0 + 1.0e-7:
        raise ArithmeticError("Invalid return probability")
    hit = np.where(use)[0][prob > 0.5]
    out = updated.copy()
    out[hit, 1] += bg[hit]
    out[hit, 0] = 0.0
    return out, dict(
        n=int(len(hit)),
        mass=float(w[hit] @ bg[hit]),
        mean=float(posterior @ h[:, 0]),
        gain=float(gain),
    )
