"""Compete finite, slowing tracks with displaced conversion cones in PE space.
A ray integral in angle handles a moving source crossing the PMT aperture.
Uses detector calibration constants from calibrated_response/response_parameters.json.
Distances cm, angles rad, kinetic energy MeV. No simulated records enter.
"""

from functools import lru_cache
import numpy as np
from scipy.special import ndtr, logsumexp
from .network_view import unit
from ..beam.beam_kink import water
from ..ring_geometry import N, H

COEF = 83139.16275188784 / 10.0
GAIN = 1.0527089682369137
PORT = np.array([0.0, -42.476249695, -134.8763])


def cap(mu):
    z = 34.597 / 53.0
    q = 1.0 - z * z
    t = np.sqrt(q)
    h = np.sqrt(np.maximum(0.0, q - mu * mu))
    mid = (np.arctan2(h, z) - z * h + mu * q * np.arctan2(h, -mu * z)) / (np.pi * q)
    return np.where(mu >= t, mu, np.where(mu <= -t, 0.0, np.maximum(0.0, mid)))


@lru_cache(2)
def material(beam):
    _, _, _, r, v, t = water(beam)
    return r, v, t, np.gradient(t, r)


def weighted(u, w, x):
    i = u.argsort(axis=-1)
    c = w[i].cumsum(-1)
    return np.take_along_axis(
        u, np.take_along_axis(i, np.minimum((c < x).sum(-1, keepdims=True), len(w) - 1), -1), -1
    )[..., 0]


def project(vertex, pos, norm, axes, w, sel, sp):
    # In a straight slowing trajectory the signed angular residual increases
    # monotonically with travelled distance. Integrate its local linearization
    # between the two end rays, keeping the 1/J Jacobian at the closest ray.
    R, V, T, dT = material(sp)
    r = pos - vertex
    D2 = (r * r).sum(1)

    u = axes @ r.T
    rr = np.sqrt(np.maximum(1.0e-8, D2 - u * u))
    a = np.arctan2(rr, u)
    t = np.stack([weighted(a[:, sel], w, p) for p in (0.84, 0.975)] + [np.full(len(axes), T[-1])])
    t = np.clip(t.ravel(), T[0], T[-1])[:, None]
    ran = np.interp(t, T, R)
    k = np.tile(np.arange(len(axes)), 3)
    gap = np.maximum(0.0, H - N @ (vertex + PORT))
    dot = axes @ N.T
    wall = np.min(np.divide(gap, dot, out=np.full_like(dot, 1.0e9), where=dot > 1.0e-8), axis=1)
    length = np.minimum(ran, wall[k, None])
    u = u[k]
    rr = rr[k]
    g0 = a[k] - t
    s0 = np.zeros_like(u)
    s1 = np.broadcast_to(length, u.shape)
    for _ in range(7):
        s = 0.5 * (s0 + s1)
        delta = np.arctan2(rr, u - s) - np.interp(ran - s, R, T)
        s0 = np.where(delta > 0, s0, s)
        s1 = np.where(delta > 0, s, s1)
    s = 0.5 * (s0 + s1)
    x = u - s
    L2 = np.maximum(0.01, rr**2 + x**2)
    inc = (s * (axes @ norm.T)[k] - np.sum(r * norm, axis=1)) / np.sqrt(L2)
    opening = np.interp(ran - s, R, T)
    J = rr / L2 + np.interp(ran - s, R, dT)
    # Calibration integrates the angular-normalized Frank-Tamm emission per mm.
    flux = COEF / (2 * np.pi) * np.sin(opening) * cap(inc) / (L2 + 100.0) / J
    ps = np.interp(ran, R, V) - np.interp(ran - s, R, V)
    spread = np.sqrt(
        0.020**2 + ((3.85 / 2) ** 2 + 2**2) / L2 + ps * (1.0 + s * x / L2 + (s * x / L2) ** 2 / 3.0)
    )
    means = []
    for ell in [
        weighted(s[:, sel], w, 0.50)[:, None],
        weighted(s[:, sel], w, 0.90)[:, None],
        length,
    ]:
        ge = np.arctan2(rr, u - ell) - np.interp(ran - ell, R, T)
        means.append(np.maximum(0.0, flux * (ndtr(ge / spread) - ndtr(g0 / spread))))
    return np.vstack(means)


def candidates(vertex, pos, norm, seed, y, B):
    sel = seed > 1.0e-10
    w = seed[sel]
    w = w / w.sum()
    u0 = unit(w @ unit(pos[sel] - vertex))
    m = seed.sum()
    a0 = np.arccos(1.0 / 1.344)

    def chart(z):
        a = unit(pos[sel] - z)
        h = w @ a
        A = a - h
        u = np.linalg.eigh((A.T * w) @ A)[1][:, 0]
        if u @ h < 0.0:
            u = -u
        return unit(np.array([unit(h), unit(h) + u, u]))

    axes = chart(vertex)
    H0 = np.vstack([project(vertex, pos, norm, axes, w, sel, sp) for sp in ("proton", "pion")])
    # The photon conversion alternatives can start away from the hadronic
    # vertex. Convolve the saturated opening with two angular diffusion widths.
    E0 = []
    cores = []
    for offset in (0.0, 18.04, 36.08, 72.16):
        z = vertex + offset * u0
        if offset and np.any(N @ (z + PORT) > H):
            continue
        d = pos - z
        D2 = np.maximum(1.0, (d * d).sum(1))
        r = d / np.sqrt(D2[:, None])
        inc = cap(-(norm * r).sum(1)) / (D2 + 100.0)
        g = np.arccos(np.clip(chart(z) @ r.T, -1.0, 1.0)) - a0

        def pdf(deg):
            var = 0.020**2 + np.deg2rad(deg) ** 2 + ((3.85 / 2) ** 2 + 2.0**2) / D2
            a = inc * np.exp(-0.5 * g * g / var) / np.sqrt(var)
            return a / np.maximum(1.0e-20, a.sum(1, keepdims=True))

        tail = pdf(22.0)
        for deg in (3.0, 7.0, 14.0):
            main = pdf(deg)
            for f in (0.25, 0.75):
                E0.append(f * main + (1.0 - f) * tail)
                cores.append(f * main)
    E0 = np.vstack(E0)
    cores = np.vstack(cores)
    hit = y > 1.0e-10

    def estimate(A, start):
        field = A[:, hit]
        sums = A.sum(1)
        r = field / B[hit]
        a = start.copy()
        for _ in range(10):
            z = a[:, None] * r
            a = (z / (1 + z) @ y[hit]) / np.maximum(sums, 1.0e-18)
        return a

    def odds(A, v):
        return np.log1p(v[:, None] * A[:, hit] / B[hit]) @ y[hit] - v * A.sum(1)

    free = estimate(H0, np.ones(len(H0)))
    bound = np.clip(free, 0.8, 1.2)
    strength = estimate(E0, np.full(len(E0), m))
    h = odds(H0, bound)
    rel = odds(H0, free)
    e = odds(E0, strength)
    # Echoes and quiet receivers are included through the common pedestal
    # and full-detector normalization. No individual PMT is cut by brightness.
    avg = lambda scores: float(logsumexp(scores) - np.log(len(scores)))
    support = max(1.0, m)
    info = dict(
        fixed=avg(h),
        unbounded=avg(rel) - 0.5 * np.log(support),
        shower=avg(e) - 0.5 * np.log(support),
        scale=float(free[h.argmax()]),
        scale_best=float(free[rel.argmax()]),
        start_cm=float(vertex[2]),
    )
    direct = (np.exp(h - logsumexp(h)) * bound) @ H0
    shell = (np.exp(e - logsumexp(e)) * strength) @ E0
    front = (np.exp(e - logsumexp(e)) * strength) @ cores
    return info, direct, shell, front
