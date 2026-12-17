"""At the entrance ask whether two assignments are optically a single
slowing beam. Compare against a localized angular and one-sided speed
change after projecting out the nuisance trajectory, gain and diffuse light.
The independent check uses all prompt charges and includes silent tubes.
"""

import numpy as np
from scipy.special import logsumexp, log_ndtr
from .stitch_path import grids, basis, solve, neighbors, DSP, GAIN
from ..light.pulse_law import Receivers
from .edge_track import module
from ..beam.unbroken import measure as incoming
from .parallax_track import contrast

PITCH = 7.9883


def odds(K, g, s, loss):
    A = np.eye(len(s)) + K * s[:, None] * s[None, :]
    P = np.linalg.inv(A)
    a = s * g
    M = P @ a
    value = 0.5 * (M @ a - np.linalg.slogdet(A)[1])
    if loss:
        value += np.log(2.0) + log_ndtr(M[-1] / np.sqrt(P[-1, -1]))
    return value


def change(J, Z, nodes, time, w, reg, bias, V, length, wall, r, rate, F1, F2):
    prec = 1.0 / (DSP * rate)
    cross = (J.T * prec) @ Z
    H = np.diag(reg + 1.0e-6) + (J.T * prec) @ J
    gain = Z.T @ r - cross.T @ np.linalg.solve(H, J.T @ r - reg * (w - bias))
    K = (Z.T * prec) @ Z - cross.T @ np.linalg.solve(H, cross)
    # The full-rate check includes the foreground conditional likelihood
    # of the measured column membership at each possible division.
    cum = V.cumsum(0)[np.searchsorted(time, nodes) - 1]
    frac = np.clip(cum / np.maximum(0.0001, V.sum(0)), 0.0, 1.0)
    left = frac @ F1
    right = frac @ F2
    a = left / F1.sum()
    b = right / F2.sum()
    quality = 0.5 * (a + 1.0 - b)
    reverse = 0.5 * (1.0 - a + b)
    out = []
    for j, t in enumerate(nodes):
        if min(t, length - t) < 2.0:
            continue
        ix = [2 * j, 2 * j + 1, 2 * len(nodes) + j]
        m = K[np.ix_(ix, ix)]
        v = gain[ix]
        slope = np.clip(np.arctan2(PITCH, max(1.0, wall - t)), 0.02, 0.14)
        sig = np.array([slope, slope, 0.04])
        a0 = odds(m[:2, :2], v[:2], sig[:2], False)
        a1 = odds(m, v, sig, True)
        a2 = odds(m[2:, 2:], v[2:], sig[2:], True)
        score = logsumexp([a0, a1, a2]) - np.log(3.0)
        out.append((score, t, a0, a1, a2, quality[j], reverse[j]))
    if not out:
        return
    values = np.array(out)
    T = values[:, 0]
    j = T.argmax()
    p = values[:, 5].argmax()
    return dict(
        logbf=logsumexp(T) - np.log(len(T)),
        peak=T[j],
        depth=values[j, 1],
        angle=values[j, 2],
        loss=values[j, 4],
        assignment=values[j, 5],
        assigned=values[p, 1],
        fixed=T[p],
        best=values[p, 5],
        reverse=values[:, 6].max(),
    )


def measure(Z, beam, times, F, b, I=None, t=None):
    if beam == "muon" or not b or F.shape[1] < 3:
        return
    note = incoming(Z, beam, times)
    if not note:
        return
    meta, prior = note
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    w = np.minimum(q, 2.0)
    obs = np.asarray(times)[g["input_indices"]]
    U, e, R, L, limit, rev, wall = grids(beam)
    idx = rev[ids]
    K = neighbors(beam)
    mod = module(beam)

    def pool(x):
        return np.bincount(idx, weights=x, minlength=U.shape[1])

    raw = pool(q / GAIN)
    a = F[:, b]
    A = pool(w * a)
    template = np.maximum(
        prior[:, 0] / np.maximum(0.001, prior[:, 1]), prior[:, 2] / np.maximum(0.001, prior[:, 3])
    )
    law = Receivers(raw * GAIN)
    rows = []
    values = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        y = F[:, j]
        joint = a + y
        if min(w @ y, w @ a) < 9.0 or w @ joint < 40.0:
            continue
        hit = (w * y) @ template / max(0.01, w @ y)
        if hit < 0.30:
            continue
        Y = pool(q * joint / GAIN)
        X = basis(beam, Y)
        B = pool(w * y)
        # No part of the history from a simulated track enters the test.
        ranks = U @ np.sqrt(Y).astype("f")
        step = np.clip(ranks / np.maximum(0.01, e), np.sqrt(0.8), np.sqrt(1.2))
        ranks = 2 * ranks * step - e * step**2
        starts = []
        fits = []

        def test(l, r):
            if not 5.0 <= l <= min(wall, r) or r > R.max():
                return
            if any(abs(l - u) < 0.25 and abs(r - v) < 0.25 for u, v in starts):
                return
            starts.append((l, r))
            fits.append(solve(beam, Y, X, l, r))

        for k in np.argsort(-ranks)[:60]:
            if any(abs(R[k] - v) < 11.0 and abs(L[k] - u) < 8.0 for u, v in starts):
                continue
            test(L[k], R[k])
            if len(starts) == 3:
                break
        for key in ("full", "cut"):
            v = meta[key]
            test(v["length"], v["rg"])
        if not fits:
            continue
        rank = lambda z: z[0]["score"]
        h = max(fits, key=rank)[0]
        for k in (-3.0, 3.0):
            test(h["length"] + k, max(h["rg"], h["length"] + k))
            test(h["length"], h["rg"] + k)
        h, S, M, arr, details = max(fits, key=rank)
        V = S / M
        rr = h["length"]
        x0, x1 = A @ V / A.sum(), B @ V / B.sum()
        if min(x0, x1) < 0.35:
            continue
        other = np.maximum(0.0, raw - Y)
        pedestal = 0.4 * other + 0.5 * (K @ other) + 0.1 * other.mean()
        mu = M + pedestal
        X0 = details()
        c = change(*X0, rr, wall, (Y / M - 1.0) / DSP, M, A, B)
        if not c:
            continue
        l, grad = law.pulse(mu)
        d = change(*X0, rr, wall, grad, mu, A, B)
        alt = solve(beam, Y, X, 0.0, 0.0, ambient=True)
        u = X @ np.array([alt["sky"], alt["local"]]) + pedestal
        w0, oc = law.split(u, mu)
        z = dict(
            j=j,
            m=F.shape[1] - 1,
            b=b,
            prior=hit,
            length=rr,
            rg=h["rg"],
            before=x0,
            next=x1,
            left=A.sum(),
            right=B.sum(),
            predicted=S.sum(),
            cost=h["cost"],
            amp=h["amp"],
            excess=(Y @ V - 1.2 * S.sum()) / np.sqrt(1.0 + DSP * S.sum()),
            missing=(0.8 * S.sum() - Y @ V) / np.sqrt(1.0 + DSP * S.sum()),
            shape=2.0 * np.sqrt(S * Y).sum() / (Y.sum() + S.sum()),
            prob=h["score"] - alt["score"],
            coverage=Y @ V / max(0.01, raw @ V),
            near=rr / max(0.01, h["rg"]),
            **c,
        )
        z.update({"all_" + k: v for k, v in d.items()})
        for name, testval in [("pe", w0), ("area", oc), ("charge", w0 - oc)]:
            gain, held, pull = contrast(testval, raw, mod)
            z.update({name: gain, name + "_held": held, name + "_pull": pull})

        def clock(x):
            dt = obs - arr[idx]
            wt = x * w * V[idx]
            order = dt.argsort()
            mid = dt[order[np.searchsorted(wt[order].cumsum(), 0.5 * wt.sum())]]
            return mid, np.sqrt(wt @ np.minimum(25.0, (dt - mid) ** 2) / max(0.01, wt.sum()))

        t0, r0 = clock(a)
        t1, r1 = clock(y)
        z.update(delay=t1 - t0, rms=max(r0, r1))
        # Compare the assignment of the earliest pitch to the two columns.
        ds = X0[3]
        light = X0[-1]
        G = light[ds <= max(8.0, ds[0])].sum(0) / M
        z["entry_b"] = A @ G
        z["entry_j"] = B @ G
        z["entry_all"] = pool(w) @ G
        z["entry_predicted"] = light[ds <= max(8.0, ds[0])].sum()
        rows.append(z)
        values.append(V[idx])
    if rows:
        return dict(rows=rows, tag=b), np.column_stack(values)
