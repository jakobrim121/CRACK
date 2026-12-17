"""Incident and competing photon distributions at individual prompt PMTs.
Two independent latent intensities induce overdispersed count distributions.
The joint charge density is calibrated. Time is an order statistic.
"""

import numpy as np
from scipy.special import ndtr
from functools import lru_cache
from ..sharing.pe_sharing import config
from ..beam.conditional_path import measure as path
from ..beam.beam_kink import water
from ..views.network_view import neighbors
from ..views.radiance_view import GAIN


@lru_cache(3)
def grid(N):
    m, k = np.tril_indices(N + 1)
    m = m[1:]
    k = k[1:]
    x = k / m
    order = np.argsort(x)
    return m[order], k[order], (m - k)[order], x[order]


def response(Q, N):
    from scipy.special import gammaln

    conf = config()
    n = np.arange(1, N + 1)
    alpha = conf["gamma_shape_per_photon"]
    scale = conf["mean_charge_per_photon"] / alpha
    miss = conf["miss_one_photon"] ** n
    miss[1] = conf["miss_two_photons"]
    q = Q[:, None]
    k = alpha * n
    lh = (k - 1) * np.log(q) - q / scale - gammaln(k) - k * np.log(scale) + np.log1p(-miss)
    rho = np.interp(
        Q,
        conf["single_photon_charge_grid"],
        conf["single_photon_positive_density"],
        left=0.0,
        right=0.0,
    )
    with np.errstate(divide="ignore"):
        lh[:, 0] = np.log((1.0 - miss[0]) * rho)
    return lh


def photons(rate, var, N):
    # Gamma mixed Poisson, with the ordinary Poisson result at zero variance.
    v = np.maximum(0.0000001, rate[:, None])
    alpha = np.clip(v * v / np.maximum(1.0e-18, var[:, None]), 0.25, 1.0e8)
    k = np.arange(N)
    logp = np.log1p(k / alpha) - np.log(k + 1.0) + np.log(v) - np.log1p(v / alpha)
    return np.column_stack([np.zeros(len(rate)), np.cumsum(logp, axis=1)]) - alpha * np.log1p(
        v / alpha
    )


def pulse(t, center, width, lo, hi):
    def pair(offset, sigma):
        x = (t - center - offset) / sigma
        upper = ndtr((center + offset - t) / sigma) - ndtr((center + offset - hi) / sigma)
        mass = ndtr((center + offset - lo) / sigma) - ndtr((center + offset - hi) / sigma)
        return np.column_stack([np.exp(-0.5 * x * x) / (np.sqrt(2.0 * np.pi) * sigma), upper, mass])

    p = 0.84 * pair(0.0, width) + 0.16 * pair(1.5, np.hypot(width, 3.0))
    return p[:, 0] / np.maximum(1.0e-25, p[:, 2]), p[:, 1] / np.maximum(1.0e-25, p[:, 2]), p[:, 2]


def distribution(R, s, b, early=None):
    m, k, h, x = grid(R.shape[1])
    a = R[:, m - 1] + s[:, k] + b[:, h]
    if early is not None:
        # The observed arrival is the minimum of k beam and h other times.
        f, u, g, v = early
        u = np.maximum(1.0e-18, u[:, None])
        v = np.maximum(1.0e-18, v[:, None])
        a += (
            k * np.log(u)
            + h * np.log(v)
            + np.log(np.maximum(1.0e-40, k * (f[:, None] / u) + h * (g[:, None] / v)))
        )
    a -= a.max(1)[:, None]
    p = np.exp(a)
    p /= p.sum(1)[:, None]
    return p, x, m


def summary(R, s, b, early):
    p, x, m = distribution(R, s, b, early)
    cdf = np.cumsum(p, axis=1)
    med = x[(cdf >= 0.5).argmax(1)]
    mean = p @ x
    lo = x[(cdf >= 0.025).argmax(1)]
    hi = x[(cdf >= 0.975).argmax(1)]
    total = p[:, m > R.shape[1] - 2].sum(1)
    return mean, med, lo, hi, total


def measure(Z, beam, times):
    if beam not in ("proton", "pion") or not Z["beam_column"]:
        return
    res = path(Z, beam, times)
    if res is None:
        return
    store, X = res
    S, U, var, excess, other, own, local, low, high, u, sigma = X.T
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    B = g["fractions"][:, Z["beam_column"]]
    pos, _, rev, *_ = water(beam)
    i = rev[ids]
    K = neighbors(beam)
    ts = np.asarray(times)[g["input_indices"]]
    # Restrict discrete inference to dim, ambiguous pulses. All remaining
    # shares stay at their previous values. Retain either sign of a correction.
    mask = (q > 0.0) & (q < 10.0) & (U > 1.0e-4) & ((g["fractions"][:, 0] > 1.0e-8) | (B > 1.0e-8))
    if not mask.any():
        return
    hit = np.flatnonzero(mask)
    j = i[hit]
    # Other-PMT conditional mean and excess-variance estimate, adjusted
    # for gain noise. The receiving sensor never enters its own neighbourhood.
    n = len(pos)
    competing = np.bincount(i, weights=q * (1.0 - B) / GAIN, minlength=n)
    assert np.allclose((K @ competing)[i], other)
    H = K[j, :].toarray()[:, i]
    e = store["chosen"]["xyz"]
    origin = np.asarray(e) - np.asarray([0.0, -42.476249695, -134.8763])
    delay = np.linalg.norm(pos[i] - origin, axis=1) * 1.388 / 29.9792458
    shift = ts[None, :] - delay[None, :] + delay[hit, None]
    timeweight = H * (q * (1.0 - B))[None, :]
    m = timeweight.sum(1)
    mean = (timeweight * shift).sum(1) / np.maximum(1.0e-20, m)
    tvar = (timeweight * (shift - mean[:, None]) ** 2).sum(1) / np.maximum(1.0e-20, m)
    t = ts[hit]
    span = max(15.0, float(np.ptp(ts)))
    mid = 0.5 * (ts.max() + ts.min())
    l = mid - span / 2.0
    h = mid + span / 2.0
    clock = t - u[hit] * sigma[hit]
    f, ss, gated = pulse(t, clock, sigma[hit], l, h)
    f2, sc, bc = pulse(t, mean, np.sqrt(tvar + sigma[hit] ** 2), l, h)
    # Measured local light can be unrelated to the shower at the endpoint.
    # Share competition with a diffuse in-gate component when support is weak.
    global_bg = max(1.0 / n, competing.mean())
    occupancy = other[hit]
    eff = 1.0 / np.asarray(K[j].multiply(K[j]).sum(1)).ravel()
    rho = occupancy * eff / (1.0 + occupancy * eff)
    mix = rho * bc
    early = (f, ss, mix * f2 + (1.0 - mix) / span, mix * sc + (1.0 - mix) * (h - t) / span)
    intensity = U[hit] * gated
    v = (var[hit] + (0.15 * U[hit]) ** 2 + ((high[hit] - low[hit]) ** 2) / 12.0) * gated**2
    bg = 0.90 * occupancy + 0.10 * global_bg + 1.0 / n
    dispersion = 1.0 + 1.0 / 5.113466869
    spread = np.maximum(0.0, (K @ (competing**2))[j] - occupancy**2 - dispersion * occupancy)
    error = spread + dispersion * bg / eff
    # Independent control using the charge left after subtracting a predicted
    # single finite beam on neighbouring instruments.
    alt = 0.9 * excess[hit] + 0.1 * global_bg + 1.0 / n
    N = 22
    R = response(q[hit], N)
    std = photons(intensity, v, N)
    cluster = photons(bg, error, N)
    cases = [
        ("fixed", photons(intensity, np.zeros_like(v), N), photons(bg, np.zeros_like(v), N), early),
        ("counts", std, cluster, None),
        ("full", std, cluster, early),
        ("residual", std, photons(alt, alt * alt, N), early),
    ]
    cols = []
    names = []
    fallback = 0
    for key, a, z, timing in cases:
        mu, med, lo, hi, tail = summary(R, a, z, timing)
        safe = tail < 1.0e-7
        fallback += int((~safe).sum())
        for name, vv in [("mean", mu), ("median", med), ("low", lo), ("high", hi)]:
            vals = B.copy()
            vals[hit] = np.where(safe, vv, B[hit])
            names.append(key + "_" + name)
            cols.append(vals)
    Y = np.column_stack(cols)
    assert np.isfinite(Y).all() and Y.min() >= -1.0e-10 and Y.max() <= 1.0 + 1.0e-9
    return dict(
        modes=names,
        fallback=fallback,
        n=len(hit),
        total=len(q),
        beam_mass=store["beam_mass"],
        length=store["chosen"]["cm"],
    ), Y
