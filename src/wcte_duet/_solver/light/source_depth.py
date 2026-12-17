"""Assess whether charge assigned to another group occurs at the same
emission depths as the beam. Fit a common port track with each of three
sets of modules omitted in turn. The test is conditional on an existing
partition. The original group finder has seen all PMTs.
"""

import numpy as np
from functools import lru_cache
from ..beam.unbroken import DSP, GAIN, block, grids, initialize, neighbors, water
from ..tracks.edge_track import module
from ..tracks.parallax_track import contrast
from .pulse_law import Receivers

PITCH = 7.9883


# Same angular scattering and optical response as unbroken.solve.
# Omit complete mPMTs from both the value and derivatives. Return the
# depth-resolved light in addition to the combined expectation.
def withheld(beam, Y, X, L, R, train):
    ambient = False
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
        score = ((Y * train) @ np.log(m) - train @ m) / DSP - 0.5 * reg @ ((w - bias) ** 2)
        return score, m, S, F, g

    def curvature(w, state):
        val, m, S, F, g = state
        J = np.column_stack([jac(F, g) * w[d], S, X])
        H = np.diag(reg + 1.0e-6) + (J.T * (train / (m * DSP))) @ J
        G = J.T @ (train * (Y / m - 1.0)) / DSP - reg * (w - bias)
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
    return dict(info, **t), S, m, arrive, F * w[d]


@lru_cache(2)
def exposure(beam):
    G = grids(beam)[0]
    m = module(beam) % 3
    return (G * G) @ np.stack([m != i for i in range(3)], 1).astype("f")


def proposal(beam, Y, X, keep, fold):
    G, e, R, L, limit, rev, wall = grids(beam)
    sq = np.sqrt(np.maximum(0.0, Y) * keep).astype("f")
    response = G @ sq
    normal = exposure(beam)[:, fold]
    a = np.clip(response / np.maximum(0.001, normal), np.sqrt(0.8), np.sqrt(1.2))
    powers = 2.0 * response * a - normal * a * a
    trial = []
    for j in np.argsort(-powers)[:50]:
        if L[j] < 5.0:
            continue
        if all(abs(R[j] - R[k]) >= 11.0 or abs(L[j] - L[k]) >= 8.0 for k in trial):
            trial.append(j)
        if len(trial) >= 2:
            break
    if not trial:
        return
    options = [withheld(beam, Y, X, L[j], R[j], keep) for j in trial]
    key = lambda z: z[0]["score"]
    best = max(options, key=key)[0]
    l, r = best["length"], best["rg"]
    for delta in (-4.0, 4.0):
        if r + delta >= l:
            options.append(withheld(beam, Y, X, l, r + delta, keep))
        if 3.0 <= l + delta <= min(wall, r):
            options.append(withheld(beam, Y, X, l + delta, r, keep))
    return max(options, key=key)


def test(beam, g, times, F, b, j):
    q = g["charges"]
    w = np.minimum(q, 2.0)
    p, n, rev, *_ = water(beam)
    i = rev[g["pmt_ids"]]
    t = np.asarray(times)[g["input_indices"]]

    def pool(v):
        return np.bincount(i, weights=v, minlength=len(p))

    x = F[:, b]
    z = F[:, j]
    combined = x + z
    if min(w @ x, w @ z) < 10.0 or w @ combined < 55.0:
        return
    Y = pool(q * combined / GAIN)
    raw = pool(q / GAIN)

    A = pool(q * z / GAIN)
    left = pool(w * x)
    right = pool(w * z)
    mod = module(beam)
    # Interlace physical modules across folds. All sensors from an
    # individual mPMT share a fold regardless of their response.
    K = neighbors(beam)
    S = np.zeros_like(Y)
    B = S.copy()
    T = S.copy()
    hist = np.zeros((len(Y), 48))
    length = []
    rg = []
    turn = []
    cost = []
    for f in range(3):
        hold = mod % 3 == f
        train = (~hold).astype(float)
        y = Y * train
        gain = max(0.1, train.mean())
        X = np.column_stack(
            (np.full(len(y), max(0.002, y.mean() / gain)), (K @ y) / np.maximum(0.25, K @ train))
        )
        best = proposal(beam, y, X, train, f)
        if best is None:
            return
        r, H, M, dt, D = best
        S[hold] = H[hold]
        B[hold] = M[hold] - H[hold]
        T[hold] = dt[hold]
        distance = (np.arange(len(D)) + 0.5) * (r["length"] / len(D))
        idx = np.minimum(47, (distance / PITCH).astype(int))
        # Every column is an interval of one nominal PMT pitch.
        for k in np.unique(idx):
            hist[hold, k] = D[idx == k][:, hold].sum(0)
        length.append(r["length"])
        rg.append(r["rg"])
        turn.append(r["largest_step"])
        cost.append(r["cost"])
    assert np.allclose(hist.sum(1), S)
    S = np.maximum(S, 0.0)
    B = np.maximum(B, 0.0001)
    # Common path versus broad ambient light. Also demand that prediction
    # works on observed charge over all groups with an independent pedestal.
    M = S + B
    W = np.maximum(0.0, raw - Y)
    wide = 0.75 * (K @ W) + (0.25 * W.sum() + 1.0) / len(y)
    support = hist / M[:, None]
    L = left @ support
    R = right @ support
    if min(L.sum(), R.sum()) < 5.0:
        return
    a = L / L.sum()
    h = R / R.sum()
    observed = np.minimum(left, right).sum()
    norm = np.minimum(a, h).sum()
    reverse = (np.cumsum(h) - 0.5 * h) @ a
    distance = PITCH * np.abs(a.cumsum() - h.cumsum()).sum()
    cdf = (np.abs(a.cumsum() - h.cumsum())).max()
    bias = PITCH * np.arange(len(a)) @ (h - a)

    def fraction(z):
        return float(z @ (S / M) / z.sum())

    def error(v):
        # Neighbour smoothing allows mild geometry mismatch and does
        # not use any simulated labels. Bound the deficit in a given
        # grouping by the full raw pulse on that tube.
        proj = np.minimum(1.0, S / (B + 0.5 * (K @ Y) + 0.01))
        return float(v @ proj / v.sum())

    def sharing(v):
        # Charge-weighted agreement with the withheld prediction in
        # module space includes the dark tubes in an illuminated cell.
        iy = np.bincount(mod, weights=v)
        expect = np.bincount(mod, weights=S)
        return np.minimum(iy / max(0.01, iy.sum()), expect / max(0.01, expect.sum())).sum()

    dt = t - T[i]

    def clock(v):
        z = w * v * (S / M)[i]
        order = dt.argsort()
        mid = dt[order[min(len(order) - 1, np.searchsorted(z[order].cumsum(), z.sum() / 2.0))]]
        return mid, np.sqrt(z @ np.minimum(25.0, (dt - mid) ** 2) / z.sum())

    t0, r0 = clock(x)
    t1, r1 = clock(z)
    r = dict(
        tag=b,
        j=j,
        groups=F.shape[1] - 1,
        left=left.sum(),
        right=right.sum(),
        share=observed,
        earlier=reverse,
        common=norm,
        drift=distance,
        ks=cdf,
        bias=bias,
        first=fraction(left),
        next=fraction(right),
        onfirst=error(left),
        onnext=error(right),
        modules=sharing(Y),
        delay=t1 - t0,
        time0=r0,
        time1=r1,
        maxturn=np.degrees(max(turn)),
        cost=max(cost),
        length=np.median(length),
        spread=np.ptp(length),
        rangewidth=np.ptp(rg),
        expected=S.sum(),
        observed=Y.sum(),
        extra=A.sum(),
        visible=(L + R).sum(),
    )

    def score(name, v):
        val, held, pull = contrast(v, Y, mod)
        r.update({name: val, name + "_held": held, name + "_pull": pull})

    law = Receivers(raw * GAIN)
    pulse, area = law.split(B + wide, M + wide)
    sm = K @ S
    p2, a2 = law.split(B + sm + wide, M + wide)
    score("predict", (Y * np.log(M / B) - S) / DSP)
    score("pulse", pulse)
    score("area", area)
    score("sharp", p2)
    score("edges", a2)
    # Test the need for extra light in the secondary footprint beyond
    # that predicted by the beam, comparing measured and expected charge
    # where a second component could contribute.
    change = K @ A

    def gain(rate, y):
        return (y * np.log1p(change / rate) - change) / DSP

    score("additional", gain(M, Y))
    score("extra_raw", gain(M + wide, raw))
    return r
