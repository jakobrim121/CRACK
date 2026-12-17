"""Compare two measured outgoing partitions with a single finite charged
track. Centimetres and radians internally. Test whether the two sets of
pulses originate from separate intervals on the best common path. The
comparison uses measured light only and leaves the incoming assignment alone.
"""

from itertools import combinations
import numpy as np
from .relay_track import vertices, incoming, origin_fit, water, GAIN, neighbors, rays, module
from .tail_edge import edge, eligible
from .parallax_track import contrast
from ..light.pulse_law import Receivers
from ..light.margin_circle import DSP
from ..sharing.secondary_budget import occupancy


def interlace(D, left, right, mod):
    # Integrate the common light on both sides of every split depth.
    # The cumulative integral can shift slightly under changes to the
    # angular variance. Bound it by the response at the final length.
    den = D[-1]
    f = np.minimum(1.0, np.maximum(0.0, D[:-1] / np.maximum(1.0e-10, den)))
    f = np.maximum.accumulate(f, axis=0)
    mid = np.diff(np.vstack([np.zeros(len(den)), f, np.ones(len(den))]), axis=0)
    l = left / max(0.01, left.sum())
    r = right / max(0.01, right.sum())
    u = mid @ l
    v = mid @ r
    data = dict(
        common=np.minimum(u, v).sum(),
        drift=np.abs(u.cumsum() - v.cumsum()).sum() / len(mid),
        order=(v.cumsum() - 0.5 * v) @ u,
        ks=np.abs(u.cumsum() - v.cumsum()).max(),
    )
    for prefix, w in [
        ("digit", 1.0),
        ("cell", 1.0 / np.maximum(1.0, np.bincount(mod, weights=left + right)[mod])),
    ]:

        def one(l, r):
            a, b = l * w, r * w
            prob = np.clip(a.sum() / max(0.0001, a.sum() + b.sum()), 0.001, 0.999)
            z = (18.0 * f + prob) / 19.0
            return a * np.log(prob / z) + b * np.log((1.0 - prob) / (1.0 - z))

        val = np.vstack([one(left, right), one(right, left)])
        z = val[val.sum(1).argmin()]
        data[prefix], data[prefix + "_held"], data[prefix + "_pull"] = contrast(
            z, left + right, mod
        )
    return data


def measure(Z, beam, times, F, b, I=None):
    if beam == "muon" or not b or F.shape[1] < 4:
        return
    g = Z["groups"]
    q = g["charges"]
    w = np.minimum(q, 2.0)
    ids = g["pmt_ids"]
    p, n, rev, *_ = water(beam)
    i = rev[ids]
    K = neighbors(beam)
    mod = module(beam)

    def add(t):
        return np.bincount(i, weights=t, minlength=len(p))

    known = add(q * (1.0 - F[:, 0]) / GAIN)
    entry = incoming(Z, beam, times)
    if not entry:
        return
    origins = vertices(Z, beam, entry[0]["cut"], ids, F, b, q, i, known, p, n, K)
    if not origins:
        return
    geometry = {j: rays(p, n, x) for x, parent, ki, axis, j, L, support in origins}
    raw = add(q / GAIN)
    law = Receivers(raw * GAIN)
    ts = np.asarray(times)[g["input_indices"]]

    def fit(cols):
        shares = F[:, cols].sum(1)
        m = add(q * shares / GAIN)
        weight = add(w * shares)
        if weight.sum() < 8.0:
            return
        B = 0.35 * (K @ (K @ m)) + 0.03 * (K @ known) + (0.15 * m.sum() + 1.0) / len(p)
        fits = []
        for h, R in geometry.items():
            if h in cols:
                continue
            trial = origin_fit(R, weight, m, B)
            if trial and np.isfinite(trial[0]):
                fits.append((trial, h))
        if not fits:
            return
        (ll, u, a, L, sp, amp), h = max(fits, key=lambda z: z[0][0])
        if L <= 1.0e-5:
            return
        R = geometry[h]
        S = edge(R, u, a, L, sp)[0][0] * amp
        visible = min(eligible(a, sp), L)
        H = edge(R, u, a, visible, sp)[0][0] * amp
        return dict(
            m=m, w=weight, B=B, S=S, H=H, R=R, u=u, a=a, L=L, sp=sp, amp=amp, ll=ll, parent=h
        )

    cache = {j: fit([j]) for j in range(1, F.shape[1]) if j != b}
    rows = []
    for j, k in combinations(cache, 2):
        a1 = cache[j]
        a2 = cache[k]
        if not a1 or not a2:
            continue
        c = fit([j, k])
        if not c:
            continue
        Y = c["m"]
        B = c["B"]
        S = c["S"]
        M = B + S
        x = a1["w"]
        y = a2["w"]
        A = a1["S"] + a2["S"]
        wide = np.maximum(0.0, raw - Y)
        W = 0.75 * (K @ wide) + (0.25 * wide.sum() + 1.0) / len(Y)
        R = c["R"]
        s = c["L"]
        D = (
            edge(
                R,
                np.repeat(c["u"][None, :], 32, axis=0),
                c["a"],
                np.linspace(s / 32.0, s, 32),
                c["sp"],
            )[0]
            * c["amp"]
        )
        P = S / M
        l = x * P
        r = y * P
        if min(l.sum(), r.sum()) < 1.0:
            continue
        t = ts - R[2][i] * 1.388 / 29.9792458
        seq = t.argsort()

        def timeof(col):
            w0 = F[:, col] * w * P[i]
            mid = t[seq[np.searchsorted(w0[seq].cumsum(), w0.sum() * 0.5)]]
            return mid, np.sqrt(w0 @ np.minimum(25.0, (t - mid) ** 2) / w0.sum())

        t1, r1 = timeof(j)
        t2, r2 = timeof(k)

        def overlap(a, v):
            m = np.bincount(mod, weights=a)
            z = np.bincount(mod, weights=v)
            return np.minimum(m / max(0.001, m.sum()), z / max(0.001, z.sum())).sum()

        diag = interlace(D, l, r, mod)
        diag.update(
            j=j,
            k=k,
            tag=b,
            groups=F.shape[1] - 1,
            parent=c["parent"],
            length=s,
            sp=c["sp"],
            axis=c["u"].tolist(),
            op=np.degrees(c["a"]),
            turn=np.degrees(np.arccos(np.clip(a1["u"] @ a2["u"], -1.0, 1.0))),
            support=min(l.sum() / x.sum(), r.sum() / y.sum()),
            total=(l.sum() + r.sum()) / (x.sum() + y.sum()),
            core=min(x @ (c["H"] / M) / x.sum(), y @ (c["H"] / M) / y.sum()),
            size=min(x.sum(), y.sum()),
            balance=min(x.sum(), y.sum()) / (x.sum() + y.sum()),
            shared=overlap(x, y),
            similarity=overlap(S, Y),
            separate=overlap(A, Y),
            score=c["ll"],
            one=a1["ll"],
            two=a2["ll"],
            energy=Y.sum(),
            predicted=S.sum(),
            both=A.sum(),
            delay=abs(t1 - t2),
            time=max(r1, r2),
            left=occupancy(i, q, F[:, j])[2],
            right=occupancy(i, q, F[:, k])[2],
            pull=(Y @ P - S.sum()) / np.sqrt(1.0 + DSP * S.sum()),
        )

        def check(name, z):
            diag[name], diag[name + "_held"], diag[name + "_pull"] = contrast(z, Y, mod)

        def comp(C, D, y):
            return (y * np.log(C / D) - (C - D)) / DSP

        check("predict", comp(M, B, Y))
        check("joint", comp(M, B + A, Y))
        check("all", comp(M + W, B + A + W, raw))
        for key, d in [("pulse", B + A + W), ("baseline", B + W)]:
            val, shape = law.split(d, M + W)
            check(key, val)
            check(key + "_area", shape)
        rows.append(diag)
    if rows:
        return dict(rows=rows, tag=b), None
