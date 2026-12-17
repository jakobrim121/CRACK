"""Fit a beam independently of all ring assignments in an occupied detector.
Compare a natural range or exit to an interrupted flight. The same ambient
and neighbouring light components compete in every hypothesis. Units cm, rad.
"""

from .beam_kink import water
from ..views.cessation_view import library
from ..views.ranging_view import optics
from ..views.radiance_view import cap, COEF, GAIN, PORT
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


@lru_cache(maxsize=1)
def _proton_light():
    """Neighbor light from each proton hypothesis on the existing range grid."""
    direct = library("proton")[0]
    return np.asarray((neighbors("proton") @ direct.T).T, order="C", dtype=np.float32)


def proton_moment(observed, local):
    """Summarize the proton grid before choosing either path or tagging the event.

    Subtract each path's predicted contribution from the local light estimate.
    The Poisson weight includes silent tubes. Capping the observed PE reduces
    the leverage of bright secondaries. Average over the existing grid, with
    no trajectory optimization or assumptions about the assigned beam ring.
    """
    direct, _, extent, length, *_ = library("proton")
    pe = observed.astype(np.float32)
    hit = np.flatnonzero(pe > 0)
    floor = max(0.002, 0.02 * pe.mean())
    local = local.astype(np.float32)
    null = np.maximum(floor, local)
    expected = np.maximum(floor, local - _proton_light())
    expected += direct
    relative = np.log(expected[:, hit] / null[hit])
    score = relative @ np.minimum(pe[hit], 3.0) - (expected.sum(1) - null.sum())
    # The subtraction only stabilizes the exponential. Keep all lengths.
    gain = score.max()
    weights = np.exp(score - gain)
    weights /= weights.sum()
    mean = weights @ length
    return dict(
        depth=float(mean),
        spread=float(np.sqrt(weights @ (length - mean) ** 2)),
        remaining=float(weights @ (extent - length)),
        gain=float(gain),
    )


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

    return len(scale), field, jac, track


def solve(beam, Y, X, L, R, *, ambient=False):
    if ambient:
        d = 0

        def field(h):
            return np.zeros_like(Y), None, None

        def jac(F, g):
            return np.empty((len(Y), 0))
    else:
        d, field, jac, track = block(beam, L, R)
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
    return dict(info, **t), S, m, arrive


def _measure(Z, beam, times):
    if beam not in ("pion", "proton"):
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    if len(ids) < 1 or q.sum() <= 0:
        return
    D, e, R, L, limit, rev, wall = grids(beam)
    ix = rev[ids]
    assert min(ix) >= 0
    Y = np.bincount(ix, weights=q / GAIN, minlength=D.shape[1])
    X = basis(beam, Y)
    # One summary of the same PMTs and paths, independent of future tags.
    moment = proton_moment(Y, X[:, 1]) if beam == "proton" else None
    # Matched square-root filter with and without subtraction of neighbouring
    # light. Normalize the coarse matched amplitude between 80 and 120 percent.
    a = D @ np.sqrt(np.column_stack((Y, np.maximum(0.0, Y - X[:, 1])))).astype(np.float32)
    c = np.clip(a / np.maximum(0.01, e[:, None]), np.sqrt(0.80), np.sqrt(1.20))
    score = 2.0 * a * c - e[:, None] * c * c

    def select(whole):
        ok = limit == whole
        rank = np.where(ok[:, None], score, -np.inf)
        inds = [int(rank[:, 0].argmax())]
        for o in [1, 0]:
            for j in np.argsort(-rank[:, o])[:80]:
                if not ok[j]:
                    break
                if any(abs(R[j] - R[i]) < 11.0 and abs(L[j] - L[i]) < 8.0 for i in inds):
                    continue
                inds.append(int(j))
                break

        def trial(l, r):
            return solve(beam, Y, X, l, r)

        fits = [trial(L[i], R[i]) for i in inds]
        key = lambda z: z[0]["score"]
        b = max(fits, key=key)[0]
        l, r = b["length"], b["rg"]
        for t in [-3.0, 3.0]:
            rr = r + t
            ll = min(wall, rr) if whole else l
            if 2.0 <= ll <= rr <= R.max() and (whole or ll < min(wall, rr) - 1.0):
                fits.append(trial(ll, rr))
        if not whole:
            b = max(fits, key=key)[0]
            l, r = b["length"], b["rg"]
            for dl in [-1.5, 1.5]:
                if 1.0 <= l + dl < min(wall, r) - 0.5:
                    fits.append(trial(l + dl, r))
        return max(fits, key=key)

    null = solve(beam, Y, X, 0, 0, ambient=True)
    n, S, A, t1 = select(True)
    p, U, B, t2 = select(False)
    ll = Y * np.log(B / A) - B + A
    diff = np.maximum(0.0, S - U)
    w = diff / np.maximum(0.02, S)
    gap = float(w @ (0.8 * S - Y) / np.sqrt(1.0 + DSP * ((w * w) @ (0.8 * S))))
    penalty = np.log(max(2.0, min(p["rg"], wall) / 3.0))
    wq = Y * np.log(np.maximum(0.01, A) / np.maximum(0.01, B))
    nt = n["score"] - null["score"]
    pt = p["score"] - null["score"]
    note = dict(
        full=n,
        cut=p,
        ambient=null,
        delta=pt - nt - penalty,
        penalty=penalty,
        deficit=gap,
        diff=float(diff.sum()),
        loss_quiet=float(ll[Y == 0].sum() / DSP),
        observed=float(Y.sum()),
        gain_pmt=float(ll.max() / DSP),
        max_signal=float(wq.max() / DSP),
    )
    if moment is not None:
        note["charge_moment"] = moment
    values = np.column_stack([s[ix] for s in (S, A, U, B, t1, t2)])
    assert np.isfinite(values).all()
    return note, values


# Reuse the optical calculation in independent tests of one event. The solver
# above accesses only the ordered PMT identifiers and charges, plus species.
from contextlib import contextmanager
from contextvars import ContextVar

_current = ContextVar("unbroken_event", default=None)


@contextmanager
def one_event():
    token = _current.set({})
    try:
        yield
    finally:
        _current.reset(token)


def measure(Z, beam, times):
    store = _current.get()
    if store is None or beam not in ("proton", "pion"):
        return _measure(Z, beam, times)

    def ordered(x):
        a = np.asarray(x)
        return a.dtype.str, a.shape, a.tobytes()

    g = Z["groups"]
    k = (beam, ordered(g["pmt_ids"]), ordered(g["charges"]))
    if k not in store:
        store[k] = _measure(Z, beam, times)
    return store[k]
