"""Forward test of reconstructed overlap at the depth resolution of each
event. Given one plausible charged path, split its emitted light at every
possible boundary. Compare the observed interleaving with that expected
for two sequential segments optically smeared by the same apparatus.
No truth or event-key inputs.
"""

import numpy as np
from ..light.source_depth import (
    DSP,
    GAIN,
    PITCH,
    Receivers,
    contrast,
    module,
    neighbors,
    proposal,
    water,
)
from ..selection.depth_rules import decisions as eligible
from scipy.special import xlogy


def interleaving(folds, left, right, mod):
    # Each withheld module is assigned a continuous path fraction from
    # the other two folds. A column interval is exactly 1/64 of that path.
    step = 64
    design = np.zeros((step, len(left)))
    for hold, D in folds:
        n = len(D)
        q = np.clip((np.arange(step + 1) / step)[:, None] * n - np.arange(n)[None, :], 0.0, 1.0)
        design[:, hold] = np.diff(q, axis=0) @ D
    total = design.sum(0)
    use = left + right

    # The existing assignment is uncertain. Allow either side one
    # equivalent exceptional PMT per module in the membership score.
    def boundaries(prefix, a, b):
        weight = a + b
        f = np.clip(a.sum() / weight.sum(), 0.01, 0.99)
        lam = 1.0 / 19.0
        frac = (design / np.maximum(1.0e-10, total)).cumsum(0)[:-1]
        frac = lam * f + (1.0 - lam) * frac
        frac = np.clip(frac, 1.0e-6, 1.0 - 1.0e-6)
        ll = a * np.log(f / frac) + b * np.log((1.0 - f) / (1.0 - frac))
        # Each PMT contributes its capped light. Compare folds only after
        # constructing predictions, and retain a separate module contrast.
        m = ll.sum(1).argmin()
        diff = ll[m]
        M = np.bincount(mod, weights=diff)
        expected = (a + b) * (
            xlogy(frac[m], frac[m] / f) + xlogy(1.0 - frac[m], (1.0 - frac[m]) / (1.0 - f))
        )
        # A second boundary is fixed by the observed total of each arm.
        w = weight / weight.sum()
        j = np.argmin(np.abs(frac @ w - f))
        z = frac[j]
        leftpred = design @ (z * w / np.maximum(1.0e-10, total))
        rightpred = design @ ((1.0 - z) * w / np.maximum(1.0e-10, total))
        overlap = np.minimum(
            leftpred / max(1.0e-10, leftpred.sum()), rightpred / max(1.0e-10, rightpred.sum())
        ).sum()
        return {
            prefix + "evidence": diff.sum(),
            prefix + "held": diff.sum() - M.max(),
            prefix + "pull": diff.sum() / np.sqrt(1.0 + M @ M),
            prefix + "information": expected.sum(),
            prefix + "balanced": ll[j].sum(),
            prefix + "smear": overlap,
            prefix + "at": float(m + 1) / step,
        }

    support = design / np.maximum(0.001, total)
    a = left @ support.T
    b = right @ support.T
    a /= max(0.001, a.sum())
    b /= max(0.001, b.sum())
    note = dict(
        fine=np.minimum(a, b).sum(),
        order=(np.cumsum(b) - 0.5 * b) @ a,
        fine_distance=np.abs(a.cumsum() - b.cumsum()).sum() / step,
    )
    for prefix, level in [
        ("digit_", 1.0),
        ("cell_", 1.0 / np.maximum(1.0, np.bincount(mod, weights=use)[mod])),
    ]:
        note.update(boundaries(prefix, left * level, right * level))
        note.update(boundaries(prefix + "back_", right * level, left * level))
    return note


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
    folds = []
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
        folds.append((hold, D[:, hold]))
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
    if eligible(r):
        r.update(interleaving(folds, left * (S / M), right * (S / M), mod))
    return r


def measure(Z, beam, times, F, b):
    if beam == "muon" or not b or not 3 <= F.shape[1] <= 5:
        return
    g = Z["groups"]
    rows = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        r = test(beam, g, times, F, b, j)
        if r:
            rows.append(r)
    if rows:
        return dict(tag=b, rows=rows), None
