"""Compare an interrupted beam with a slowing, scattered path to exit or threshold.
An endpoint is a separate observable. Neither a second ring nor a hadronic label follows.
"""

from ..views.radiance_view import PORT, cap, COEF
from ..beam_material import stopping, scattering_power
from ..beam.beam_kink import water
from functools import lru_cache
import numpy as np


@lru_cache(2)
def optics(beam):
    mass = {"proton": 938.27208816, "pion": 139.57039}[beam]
    threshold = mass * (1 / np.sqrt(1 - 1.344**-2) - 1)
    E = np.geomspace(threshold, 3000.0, 4097)
    mid = (E[1:] + E[:-1]) / 2.0
    dx = np.diff(E) / stopping(mid, mass)
    L = np.r_[0.0, np.cumsum(dx)] / 10.0
    V = np.r_[0.0, np.cumsum(scattering_power(mid, mass) * dx)]
    T = np.arccos(np.clip(1.0 / (1.344 * np.sqrt(1 - (mass / (mass + E)) ** 2)), 0.0, 1.0))
    return L, V, T


def solve(beam, Y, L, R, arrays=False):
    pos, norm, rev, *_ = water(beam)
    ran, var, theta = optics(beam)
    d = max(2, min(12, int(np.ceil(L / 10.0))))
    k = max(d, int(np.ceil(L / 3.0)))
    ds = L / k
    t = (np.arange(k)[:, None] + 0.5) * ds
    x, y, z = pos.T
    rho = np.maximum(0.01, np.hypot(x, y))
    az = np.c_[x / rho, y / rho]
    v = z - t
    D2 = v * v + rho**2
    D = np.sqrt(D2)
    a = v / D2
    th = np.interp(R - t, ran, theta)
    loss = np.interp(R, ran, var) - np.interp(R - np.arange(d + 1) * L / d, ran, var)
    vstep = np.maximum(np.diff(loss), 1.0e-10)
    time = (np.arange(d) + 0.5) * L / d
    A = np.c_[np.zeros(k), np.ones(k), t >= time]
    B = np.c_[np.ones(k), t, np.maximum(t - time, 0.0)]
    # No opening-angle jump in the smooth natural-stopping hypothesis.
    s = np.r_[4.0, 0.045, np.sqrt(vstep)]
    sc = np.r_[np.repeat(s, 2), 0.008]
    eye = np.eye(len(sc))
    V = (
        0.020**2
        + (1.925**2 + 2.0**2) / D2
        + 0.25 * vstep[np.minimum((t * d / L).astype(int), d - 1)]
    )
    iv = 1.0 / V
    delta = np.arctan2(rho, v) - th
    inc = -(v * norm[:, 2] + x * norm[:, 0] + y * norm[:, 1]) / D
    flux = ds * COEF * cap(inc) * np.sin(th) * np.sqrt(iv) / ((2.0 * np.pi) ** 1.5 * (D2 + 100.0))
    obs = Y.sum()
    n = len(z)
    flat = (obs / n) * np.array([0.01, 0.05, 0.10, 0.25, 0.50])
    dsp = 1 + 1.0 / 5.113466869

    def f(h):
        beta = (h[:-1] * sc[:-1]).reshape(-1, 2)
        gap = delta - (A @ beta) @ az.T - a * ((B @ beta) @ az.T) - h[-1] * sc[-1]
        F = flux * np.exp(-0.5 * gap * gap * iv)
        m = F.sum(0)
        u = np.clip((obs - flat * n) / max(0.0001, m.sum()), 0.8, 1.2)
        M = m[None, :] * u[:, None] + flat[:, None]
        ll = np.log(M) @ Y - M.sum(1)
        j = int(np.argmax(ll))
        return float(ll[j] / dsp - 0.5 * h @ h), M[j], F * u[j], gap, u[j], flat[j]

    def grad(h, out):
        l, M, F, g, _, _ = out
        U = F * g * iv
        S = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.sum(0))) * sc
        H = eye + (J.T / (M * dsp)) @ J
        G = J.T @ (Y / M - 1.0) / dsp - h
        return H, G

    h = np.zeros(len(sc))
    out = f(h)
    for _ in range(7):
        H, g = grad(h, out)
        step = np.linalg.solve(H, g)
        if step @ g < 0.05:
            break
        for rate in (1.0, 0.5, 0.25, 0.125):
            new = h + step * rate
            test = f(new)
            if test[0] > out[0]:
                h, out = new, test
                break
        else:
            break
    H, g = grad(h, out)
    value = out[0] - 0.5 * np.linalg.slogdet(H)[1]
    beta = (h[:-1] * sc[:-1]).reshape(-1, 2)
    vec = A @ beta
    axis = np.column_stack((vec, np.ones(k)))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    end = PORT + np.r_[beta[0], 0.0] + ds * axis.sum(0)
    note = dict(
        tangent=axis[-1].tolist(),
        opening=float(np.interp(R - L, ran, theta) + h[-1] * sc[-1]),
        cm=L,
        rg=R,
        xyz=end.tolist(),
        score=value,
        mode=out[0],
        penalty=float(h @ h),
        slope=float(np.linalg.norm(vec[-1])),
        amp=out[4],
        diff=out[5] * n / obs,
        light=out[2].sum(),
        clock=out[1].sum(),
    )
    return (note, out[2].sum(0), out[1]) if arrays else note
