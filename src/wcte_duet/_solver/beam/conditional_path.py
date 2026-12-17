"""Smooth charged-particle prediction with per-receiver influence and pulse arrival.
Use the fitted incident charge only to estimate the latent path. Expose the expected
light before assignment, including quiet detectors in both optimization and curvature.
"""

from wcte_duet.settings import minimum_pmts
from ..views.radiance_view import PORT, cap, COEF, GAIN
from ..beam_material import stopping, scattering_power
from .beam_kink import water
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

    def grad(h, out, raw=False):
        l, M, F, g, _, _ = out
        U = F * g * iv
        S = A.T @ U + B.T @ (U * a)
        J = np.column_stack(((S.T[:, :, None] * az[:, None, :]).reshape(n, -1), U.sum(0))) * sc
        if raw:
            return J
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

    J = grad(h, out, True)
    cov = np.linalg.inv(H)
    # Fisher approximation to deletion of this channel from the smooth-path fit.
    signal = out[2].sum(0)
    mean = out[1]
    variance = np.sum((J @ cov) * J, axis=1)
    leverage = np.clip(variance / (dsp * mean), 0.0, 1.0 - 1.0e-8)
    step = leverage * (Y - mean) / (1.0 - leverage)
    pred = np.maximum(0.0, signal - step)
    # Integrate direct arrival times along the finite slowing path. Substeps are centered.
    points = beta[0].tolist() + [0.0]
    center = points + ds * (np.cumsum(axis, axis=0) - 0.5 * axis)
    D = np.sqrt(
        np.maximum(
            0.0, (pos * pos).sum(1) + (center * center).sum(1)[:, None] - 2.0 * center @ pos.T
        )
    )
    inv = 1.344 * np.cos(th.ravel())
    tt = (ds * (np.cumsum(inv) - 0.5 * inv)[:, None] + 1.388 * D) / 29.9792458
    avg = (out[2] * tt).sum(0) / np.maximum(signal, 1.0e-30)
    late = (out[2] * (tt - avg) ** 2).sum(0) / np.maximum(signal, 1.0e-30)
    return note, signal, pred, variance, avg, late


from .beam_profile import profile
from ..views.network_view import neighbors


def measure(result, beam, times):
    b = result["beam_column"]
    if not b or beam == "muon":
        return None
    g = result["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    f = g["fractions"]
    ts = np.asarray(times)[g["input_indices"]]
    primary = f[:, b]
    if len(np.unique(ids[primary > 1.0e-10])) < minimum_pmts():
        return
    pos, _, rev, ran, v, t = water(beam)
    i = rev[ids]
    n = len(pos)

    def pool(y):
        return np.bincount(i, weights=y, minlength=n)

    measured = pool(q / GAIN)
    own = pool(primary * q / GAIN)
    if own.sum() < 5:
        return
    inc, L, R = profile(ids, q, f[:, [0, b]], beam)
    L, R = L[0], R[0]
    grid = optics(beam)
    rg = R + np.interp(t[0], grid[2], grid[0])
    edge = result.get("first_vertex") or result.get("candidate")
    end = np.linalg.norm(np.asarray(edge["vertex_cm"]) - PORT) if edge else L
    end = float(max(1.0, min(rg, end)))
    candidates = [(L, rg), (end, rg)]
    # Independently test the measured opening at the vertex when present.
    if edge and edge.get("theta_in_deg") and end > 1.0:
        rem = np.interp(np.radians(edge["theta_in_deg"]), grid[2], grid[0])
        candidates.append((end, end + rem))
    # Include the unseen last, nearly subthreshold part as an alternate physical range.
    if abs(R - L) < 6.0:
        candidates.append((min(rg, 288.0), rg))
    tested = []
    for l, r in candidates:
        if any(abs(l - a[0]["cm"]) < 1.0 and abs(r - a[0]["rg"]) < 2.0 for a in tested):
            continue
        tested.append(solve(beam, own, l, r))
    best = max(tested, key=lambda a: a[0]["score"])
    note, S, U, var, arrival, late = best
    # Same charge samples may appear at a repeated receiver. Keep original digit order.
    w = primary * np.minimum(q, 2.0) * (S[i] / (S[i] + 0.5))
    if not w.sum():
        return

    def median(z, y):
        order = np.argsort(z)
        return z[order[np.searchsorted(np.cumsum(y[order]), 0.5 * y.sum())]]

    raw = ts - arrival[i]
    offset = median(raw, w)
    dt = raw - offset
    jitter = (1.5**2 + 2.1**2 / np.maximum(0.25, q)) / 2.355**2 + late[i]
    rms = median(np.abs(dt), w) / 0.67448975
    extra = np.clip(rms**2 - median(jitter, w), 0.0, 1.0)
    sig = np.sqrt(jitter + extra)
    u = dt / sig
    # Smooth only the local unexplained PE. The receiver itself is omitted.
    kernel = neighbors(beam)
    excess = kernel @ np.maximum(0.0, measured - U)
    alt = kernel @ np.maximum(0.0, measured - own)
    broad = kernel @ own
    local = kernel @ S
    low = np.min(np.array([a[1] for a in tested]), axis=0)
    high = np.max(np.array([a[1] for a in tested]), axis=0)
    out = np.column_stack(
        [a[i] for a in [S, U, var, excess, alt, broad, local, low, high]] + [u, sig]
    )
    assert out.shape == (len(f), 11) and np.isfinite(out).all()
    meta = dict(
        length=L,
        ref=R,
        beam_mass=own.sum(),
        observed=measured.sum(),
        active=bool(edge),
        chosen=note,
        amplitude=inc[0],
        timeshift=offset,
        rms=rms,
        extra=extra,
        hyp=len(tested),
        alternative=end,
    )
    return meta, out
