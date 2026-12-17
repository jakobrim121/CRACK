"""Propagate measured secondary tracks, then search unused prompt light for
the next visible segment. Centimetres, radians and MeV. The extra observation
is a finite cone emitted at an inferred vertex, not at a fixed beam origin.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from ..light.ripple_cone import (
    DSP,
    GAIN,
    M,
    PORT,
    ceiling,
    condition,
    contrast,
    edge,
    hit_support,
    incoming,
    lookup,
    maxima,
    module,
    neighbors,
    null_rate,
    occupancy,
    rays,
    search,
    unit,
    water,
    weighted,
)
from ..light.surface_test import fit as origin_fit
from ..ring_geometry import N, H
from .held_track import seeds as circles


def vertices(Z, beam, cut, ids, F, b, q, ix, known, p, n, K):
    guess = Z.get("candidate") or Z.get("first_vertex")
    x = np.asarray(guess["vertex_cm"] if guess else cut["xyz"], float) - PORT
    if np.max(N @ (x + PORT) - H) > 0.00001:
        return []
    axis = unit(np.array(cut["tangent"]))
    shift = axis @ (x + PORT - np.asarray(cut["xyz"]))
    r, k, _ = lookup(M[beam])
    ki = float(np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, k))
    v = [(x, beam, ki, axis, b, 0.0, 1.0)]
    R = rays(p, n, x)

    def add(a):
        return np.bincount(ix, weights=a, minlength=len(p))

    for j in range(1, F.shape[1]):
        if j == b:
            continue
        mass = add(q * F[:, j] / GAIN)
        w = add(np.minimum(2.0, q) * F[:, j])
        if w.sum() < 8.0:
            continue
        B = 0.35 * (K @ (K @ mass)) + 0.03 * (K @ known) + (0.15 * mass.sum() + 1.0) / len(p)
        trial = origin_fit(R, w, mass, B)
        if not trial:
            continue
        score, u, a, L, sp, amp = trial
        if not np.isfinite(L) or L < 2.0:
            continue
        start = 1.0 / (1.344 * np.cos(a))
        e = M[sp] * (1.0 / np.sqrt(max(1.0e-9, 1.0 - start**2)) - 1.0)
        r, k, _ = lookup(M[sp])
        remaining = np.interp(np.interp(e, k, r) - L, r, k)
        S = edge(R, u, a, L, sp)[0][0] * amp
        support = mass @ (S / (S + B)) / max(0.01, mass.sum())
        end = x + u * L
        if np.max(N @ (end + PORT) - H) > 0.00001:
            continue
        v.append((end, sp, remaining, u, j, float(L), float(support)))
    return v


def by_column(R, Y, ids, grey, w, n):
    out = []
    for s in Y.T:
        weight = np.bincount(ids, weights=s * w, minlength=n)
        if weight.sum() < 8.0:
            continue
        ix = weight > 1.0e-6
        if ix.sum() < 8:
            continue
        wt = weight[ix] / weight[ix].sum()
        c = circles(R[0], ix, wt)
        if c is None:
            continue
        a = np.arccos(np.clip(c @ R[1][ix].T, -1.0, 1.0))
        op = weighted(a, wt, 0.80)
        for j in (1, 2, 4):
            if 0.12 <= op[j] <= 0.85:
                out.append((np.sqrt(weight.sum()), c[j], op[j]))
    return out


def measure(Z, beam, times, F, b, I=None):
    if beam == "muon" or not b or not 3 <= F.shape[1] <= 5:
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    w = np.minimum(q, 2.0)
    grey = F[:, 0]
    if grey @ w < 12.0 or len(np.unique(ids[grey > 1.0e-8])) < minimum_pmts():
        return
    p, n, rev, *_ = water(beam)
    ix = rev[ids]
    K = neighbors(beam)
    mod = module(beam)

    def add(t):
        return np.bincount(ix, weights=t, minlength=len(p))

    y = add(q * grey / GAIN)
    known = add(q * (1.0 - grey) / GAIN)
    h = hit_support(ix, q, grey, len(p))
    if h.sum() < 14.0 or occupancy(ix, q, grey)[2] < 0.5:
        return
    entry = incoming(Z, beam, times)
    if not entry:
        return
    origins = vertices(Z, beam, entry[0]["cut"], ids, F, b, q, ix, known, p, n, K)
    if not origins:
        return
    x0 = origins[0][0]
    times0 = np.asarray(times)[g["input_indices"]]
    mid0 = times0 - np.linalg.norm(p[ix] - x0, axis=1) * (1.388 / 29.9792458)
    order = mid0.argsort()
    a = w * F[:, b]
    if a.sum() < 1.0:
        return
    mid = mid0[order[np.searchsorted(a[order].cumsum(), 0.5 * a.sum())]]
    B = 0.5 * (K @ (K @ y)) + 0.045 * (K @ known) + (0.12 * y.sum() + 1.0) / len(y)
    P = null_rate(K, h, known)
    extra = np.empty((len(w), 0)) if I is None else I[:, 1:]
    residual = extra * np.minimum(1.0, grey / np.maximum(0.00001, extra.sum(1)))[:, None]
    candidates = []
    before = h - condition(h, P, mod)[0]
    null = np.clip(before, 1.0e-10, 1.0 - 1.0e-10)

    def tryone(x, parent, ki, axis, j, L, support):
        R = rays(p, n, x)
        dt = times0 - mid - (R[2][ix] * 1.388 + 1.15 * L) / 29.9792458
        seed = (
            h
            * add(grey * w * (0.25 + 0.75 * np.exp(-0.5 * (dt / 1.8) ** 2)))
            / np.maximum(0.01, add(w * grey))
        )
        pool = maxima(R, mod, h, P)[:4]
        ready = by_column(R, residual, ix, grey, w, len(p))
        if ready:
            pool.append(max(ready, key=lambda z: z[0]))
        # At a later origin, keep the energy information but allow
        # uncertainty in the path length and upstream mass. A suppressed
        # secondary estimate may be the wrong parent, so also test using
        # the measured upper energy of the primary interaction.
        upper = ki
        if j != b:
            upper = max(
                ki,
                origins[0][2]
                if parent == beam
                else origins[0][2]
                + (M[beam] if beam == "pion" else 0.0)
                - (M[parent] if parent == "pion" else 0.0),
            )
        lower = lookup(M[parent])[1][0] + 30.0
        if upper < lower:
            return
        for idx, (score, u, op) in enumerate(pool):
            scans = [(score, u, op + d) for d in (-0.035, 0.005, 0.044)]
            sol = search(R, x, parent, axis, upper, h, P, seed, y, B, scans)
            if not sol:
                continue
            r, C, S, nuisance = sol
            pred = np.clip(h - condition(h, P + S, mod)[0], 1.0e-10, 1.0 - 1.0e-10)
            log = h * np.log(pred / null) + (1.0 - h) * np.log((1.0 - pred) / (1.0 - null))
            r["local"], r["local_held"], r["local_pull"] = contrast(log, h, mod)
            Q = B.copy()
            for _ in range(6):
                rest = y * Q / (Q + S)
                Q = 0.5 * (K @ (K @ rest)) + 0.10 * B + (0.12 * rest.sum() + 1.0) / len(rest)
            signal = C / (Q + S)
            Y = grey * signal[ix]
            q0 = w * Y
            count = q0.sum()
            if count < 6.0 or len(np.unique(ids[Y > 1.0e-10])) < minimum_pmts():
                continue
            expectation, sigma, prob = occupancy(ix, q, Y)
            m = add(q0) / count

            def share(k):
                mass = add(w * F[:, k])
                mass /= max(0.001, mass.sum())
                return np.minimum(
                    np.bincount(mod, weights=mass), np.bincount(mod, weights=m)
                ).sum(), mass @ (S / (S + B))

            shares = [share(k) for k in range(1, F.shape[1])]
            limit = float(
                ceiling(ki, axis @ np.array(r["axis"]), M[parent], M[r["sp"]], 16.0 * 938.27208816)
            )
            r.update(
                parent=j,
                species=parent,
                propagated=L,
                parent_coverage=support,
                remaining=ki,
                allowed=limit,
                vertex=(x + PORT).tolist(),
                primary=j == b,
                initial=idx,
                groups=F.shape[1] - 1,
                tag=b,
                qualify=prob,
                expect=expectation,
                mass=count,
                time=q0 @ np.clip(dt, -5.0, 5.0) / count,
                rms=np.sqrt(q0 @ np.minimum(12.0, dt * dt) / count),
                known=q0 @ ((K @ known)[ix]) / count,
                pe_observed=y.sum(),
                pe_assigned=y @ signal,
                pull_pe=(y @ signal - C.sum()) / np.sqrt(1.0 + DSP * C.sum()),
                overlap=max(s[0] for s in shares),
                reuse=max(s[1] for s in shares),
            )
            candidates.append((r, Y))

    for args in origins:
        tryone(*args)
    if not candidates:
        return
    for j, (r, Y) in enumerate(candidates):
        r.update(channel=j, trials=len(candidates))
    return dict(rows=[r for r, g in candidates], tag=b, origins=len(origins)), np.column_stack(
        [g for r, g in candidates]
    )
