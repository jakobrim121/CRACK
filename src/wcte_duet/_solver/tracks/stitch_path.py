"""Derived from unbroken.py. Keep the physical Jacobian for checking
the trajectory against the full compound charge at every receiver."""

from ..beam.beam_kink import water
from ..views.cessation_view import library
from ..views.ranging_view import optics
from ..views.radiance_view import cap, COEF, GAIN as GAIN, PORT
from ..views.network_view import neighbors
from functools import lru_cache
import numpy as np

DSP = 1.0 + 1.0 / 5.113466869


@lru_cache(2)
def grids(beam):
    B, _, R, L, limit, linked, rev, wall = library(beam)
    # Matched filter for a positive field. Do not reject a short beam just
    # because light from another source overfills the rest of the instrument.
    return np.sqrt(B), B.sum(1).astype(float), R, L, limit, rev, wall


def basis(beam, Y):
    v = neighbors(beam) @ Y
    return np.column_stack([np.full(len(Y), max(0.002, Y.mean())), v])


def initialize(Y, X, s):
    # Amplitude constraints reflect gain and total signal uncertainty.
    # The two nuisance terms are nonnegative, with a small diffuse floor.
    return np.r_[1.0, 0.05, np.clip(1.0 - s.sum() / max(1.0, Y.sum()), 0.0, 0.90)]


def block(beam, L, R):
    pos, norm, rev, *_ = water(beam)
    ran, var, theta = optics(beam)
    n = len(pos)
    d = max(2, min(14, int(np.ceil(L / 9.0))))
    k = max(d, int(np.ceil(L / 3.0)))
    ds = L / k
    t = (np.arange(k)[:, None] + 0.5) * ds
    x, y, z = pos.T
    rho = np.maximum(1.0e-8, np.hypot(x, y))
    az = np.c_[x / rho, y / rho]
    v = z - t
    D2 = np.maximum(0.01, v * v + rho**2)
    D = np.sqrt(D2)
    a = v / D2
    th = np.interp(R - t, ran, theta)
    loss = np.interp(R, ran, var) - np.interp(R - np.arange(d + 1) * L / d, ran, var)
    vstep = np.maximum(np.diff(loss), 1.0e-10)
    time = (np.arange(d) + 0.5) * L / d
    A = np.c_[np.zeros(k), np.ones(k), t >= time]
    B = np.c_[np.ones(k), t, np.maximum(t - time, 0.0)]
    scale = np.r_[np.repeat(np.r_[3.0, 0.030, np.sqrt(vstep)], 2), 0.008]
    V = (
        0.020**2
        + (1.925**2 + 2.0**2) / D2
        + 0.25 * vstep[np.minimum((t * d / L).astype(int), d - 1)]
    )
    iv = 1.0 / V
    delta = np.arctan2(rho, v) - th
    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    flux = ds * COEF * cap(inc) * np.sin(th) * np.sqrt(iv) / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))

    def field(h):
        b = (h[:-1] * scale[:-1]).reshape(-1, 2)
        gap = delta - (A @ b) @ az.T - a * ((B @ b) @ az.T) - h[-1] * scale[-1]
        F = flux * np.exp(-0.5 * gap**2 * iv)
        return F.sum(0), F, gap

    def jac(F, gap):
        U = F * gap * iv
        S = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.sum(0))) * scale
        return J

    def track(h, F):
        b = (h[:-1] * scale[:-1]).reshape(-1, 2)
        tangent = A @ b
        axis = np.column_stack((tangent, np.ones(k)))
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        start = np.r_[b[0], 0.0]
        xyz = start + ds * (np.cumsum(axis, axis=0) - 0.5 * axis)
        dr2 = (pos * pos).sum(1) + (xyz * xyz).sum(1)[:, None] - 2.0 * xyz @ pos.T
        inv = 1.344 * np.cos(th.ravel())
        tt = (
            ds * (np.cumsum(inv) - 0.5 * inv)[:, None] + 1.388 * np.sqrt(np.maximum(0.0, dr2))
        ) / 29.9792458
        avg = (F * tt).sum(0) / np.maximum(1.0e-20, F.sum(0))
        end = start + PORT + ds * axis.sum(0)
        return dict(
            xyz=end.tolist(),
            tangent=axis[-1].tolist(),
            initial=axis[0].tolist(),
            open_in=float(th[0, 0] + h[-1] * scale[-1]),
            open_end=float(th[-1, 0] + h[-1] * scale[-1]),
            pos=b[0].tolist(),
            largest_step=float(np.max(np.linalg.norm(b[2:], axis=1))),
        ), avg

    # Each extra step can alter angle and speed. The response is left
    # in rate units, including empty PMTs and the light yield.
    def derivatives(F, gap):
        U = F * gap * iv
        slope = np.gradient(theta, ran)
        r = np.interp(R - t.ravel(), ran, slope)[:, None] / np.maximum(
            1.0e-10, np.interp(R - time, ran, slope)
        )
        edge = -(U.T @ ((t >= time) * np.clip(r, 0.25, 3.0)))
        G = jac(F, gap)[:, 4:-1] / scale[None, 4:-1]
        return np.column_stack([G, edge]), time, t.ravel()

    return len(scale), field, jac, track, derivatives


def solve(beam, Y, X, L, R, *, ambient=False):
    if ambient:
        d = 0

        def field(h):
            return np.zeros_like(Y), None, None

        def jac(F, g):
            return np.empty((len(Y), 0))
    else:
        d, field, jac, track, derivatives = block(beam, L, R)
    h = np.zeros(d)
    S, F, g = field(h)
    u = initialize(Y, X, S)
    w = np.r_[h, u]
    low = np.r_[np.full(d, -np.inf), 0.80, 0.008, 0.0]
    high = np.r_[np.full(d, np.inf), 1.20, 1.0, 1.5]
    reg = np.r_[np.ones(d), 1.0 / 0.15**2, 0.0, 0.0]
    bias = np.r_[np.zeros(d), 1.0, 0.0, 0.0]

    def target(w, prev=None):
        S, F, g = field(w[:d]) if prev is None else prev
        m = S * w[d] + X @ w[-2:]
        score = (Y @ np.log(m) - m.sum()) / DSP - 0.5 * reg @ ((w - bias) ** 2)
        return score, m, S, F, g

    def curvature(w, state):
        val, m, S, F, g = state
        J = np.column_stack([jac(F, g) * w[d], S, X])
        H = np.diag(reg + 1.0e-6) + (J.T / (m * DSP)) @ J
        G = J.T @ (Y / m - 1.0) / DSP - reg * (w - bias)
        return H, G

    state = target(w, (S, F, g))
    for i in range(10):
        H, G = curvature(w, state)
        free = ~(((w <= low) & (G <= 0)) | ((w >= high) & (G >= 0)))
        step = np.zeros_like(w)
        step[free] = np.linalg.solve(H[np.ix_(free, free)], G[free])
        if step @ G < 0.01:
            break
        for rate in (1.0, 0.5, 0.25, 0.125, 0.0625):
            cand = np.clip(w + rate * step, low, high)
            if d and np.linalg.norm(cand[2:4] * 0.030) > 0.18:
                continue
            test = target(cand)
            if test[0] > state[0]:
                w, state = cand, test
                break
        else:
            break
    H, G = curvature(w, state)
    mode, m, S, F, g = state
    # Laplace volume for the random trajectory and calibration only. Profile
    # ambient components, shared across all three models.
    logdet = np.linalg.slogdet(H[: d + 1, : d + 1])[1] - np.log(reg[d])
    S = S * w[d]
    proj = np.divide(S, m)
    quiet = Y <= 0
    info = dict(
        length=float(L),
        rg=float(R),
        score=float(mode - 0.5 * logdet),
        mode=float(mode),
        logdet=float(logdet),
        cost=float(w[:d] @ w[:d]),
        amp=float(w[d]),
        sky=float(w[d + 1]),
        local=float(w[d + 2]),
        quiet=float(S[quiet].sum()),
        expect=float(S.sum()),
        equiv=float(proj @ Y),
        iterations=i + 1,
    )
    if ambient:
        return info
    t, arrive = track(w[:d], F)

    def evidence():
        J = np.column_stack([jac(F, g) * w[d], S / w[d], X])
        Z, x, time = derivatives(F * w[d], g)
        return J, Z, x, time, w, reg, bias, F * w[d]

    return dict(info, **t), S, m, arrive, evidence
