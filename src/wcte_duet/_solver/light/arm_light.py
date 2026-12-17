"""Measured pulse ownership in the foreground tracks. Condition on the
incoming charge assignment. Use the neighbouring tubes to estimate a smooth
unexplained component and the finite cone to estimate secondary light.
No use of truth, event number, source or nominal energy.
"""

from ..tracks.relay_track import vertices, incoming, origin_fit, water, GAIN, neighbors, rays
from ..tracks.tail_edge import edge, eligible
import numpy as np


def measure(Z, beam, times, F, b, I=None):
    if beam == "muon" or not b or F.shape[1] < 3:
        return
    g = Z["groups"]
    q = g["charges"]
    w = np.minimum(q, 2.0)
    p, n, rev, *_ = water(beam)
    ix = rev[g["pmt_ids"]]
    K = neighbors(beam)

    def add(t):
        return np.bincount(ix, weights=t, minlength=len(p))

    known = add(q * (1.0 - F[:, 0]) / GAIN)
    entry = incoming(Z, beam, times)
    if not entry:
        return
    origins = vertices(Z, beam, entry[0]["cut"], g["pmt_ids"], F, b, q, ix, known, p, n, K)
    if not origins:
        return
    pool = add(q * (1.0 - F[:, b]) / GAIN)
    rows = []
    rates = []
    raw = np.asarray(times)[g["input_indices"]]
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        m = add(q * F[:, j] / GAIN)
        weight = add(w * F[:, j])
        if weight.sum() < 8.0:
            continue
        B = 0.35 * (K @ (K @ m)) + 0.03 * (K @ known) + (0.15 * m.sum() + 1.0) / len(p)
        fits = []
        for x, parent, ki, axis, j0, L, support in origins:
            if j0 == j:
                continue
            R = rays(p, n, x)
            result = origin_fit(R, weight, m, B)
            if result and np.isfinite(result[0]):
                fits.append((result, R, j0))
        if not fits:
            continue
        (ll, u, a, s, sp, amp), R, parent = max(fits, key=lambda h: h[0][0])
        if s <= 0.0:
            continue
        visible = max(0.0, min(s, eligible(a, sp)))
        S, _, _, _, _, smear = edge(R, u, a, s, sp)
        C, _, _, _, _, spread = edge(R, u, a, visible, sp)
        fg = C[0] * amp
        full = S[0] * amp
        ac = spread(0.035)[0] * amp
        allwide = smear(0.035)[0] * amp
        support = float(m @ (fg / (full + B)) / max(0.01, m.sum()))
        dt = raw - R[2][ix] * 1.388 / 29.9792458
        order = dt.argsort()
        z = w * F[:, j]
        t0 = dt[order[np.searchsorted(z[order].cumsum(), 0.5 * z.sum())]]
        t = np.exp(-0.5 * ((dt - t0) / 2.0) ** 2)

        # Smooth the unexplained prompt background. Include light in the
        # subthreshold tail as a competitor for the same tubes.
        def posterior(c, h):
            bg = 0.5 * (K @ (K @ pool)) + 0.02 * (K @ known) + (0.08 * pool.sum() + 1.0) / len(p)
            for _ in range(5):
                rest = pool * bg / (bg + h)
                bg = (
                    0.75 * (K @ (K @ rest))
                    + 0.02 * (K @ known)
                    + (0.18 * rest.sum() + 1.0) / len(p)
                )
            return (np.minimum(c, h) / (h + bg))[ix]

        local = (K @ weight) / np.maximum(0.02, K @ add(w * (1.0 - F[:, b])))
        lv = np.clip(local[ix], 0.0, 1.0)
        rates.extend([posterior(fg, full), posterior(ac, allwide), lv, t])
        rows.append(
            dict(
                j=j,
                parent=parent,
                sp=sp,
                score=ll,
                angle=np.degrees(a),
                length=s,
                visible=visible,
                coverage=support,
                mass=z.sum(),
                total=m.sum(),
                light=fg.sum(),
                full=full.sum(),
                scale=amp,
            )
        )
    if not rates:
        return
    return dict(tag=b, rows=rows), np.column_stack(rates)
