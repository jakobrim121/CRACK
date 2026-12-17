"""Radial finite-track templates at a fixed production vertex.

Use the probability of an empty tube as well as the charge of lit tubes
during direction selection. This is a composite ranking criterion. The two
statistics of a PMT are correlated and are never independent observations.
Use a radial PMT orientation only in the fast grid scan, and recompute
each finalist with its surveyed position and normal.
"""

from wcte_duet.settings import minimum_pmts
import numpy as np
from functools import lru_cache
from .ripple_cone import (
    DSP,
    GAIN,
    H,
    M,
    PORT,
    ceiling,
    condition,
    contrast,
    edge,
    eligible,
    hit_support,
    incoming,
    lookup,
    module,
    neighbors,
    null_rate,
    occupancy,
    rays,
    search,
    theta,
    unit,
    views,
    water,
)
from ..views.radiance_view import cap
from ..ring_geometry import N

STEP = 0.010
NB = 96


@lru_cache(1)
def library():
    angles = (np.arange(NB) + 0.5) * STEP
    distance = 2.5 + 5.0 * np.arange(80)
    d = np.repeat(distance, NB)
    a = np.tile(angles, len(distance))
    v = np.column_stack((np.sin(a), np.zeros(len(a)), np.cos(a)))
    r = d[:, None] * v
    R = (r, v, d, d, -v, r, np.full(len(N), 500.0))
    u = np.array([0.0, 0.0, 1.0])
    records = []
    for sp, kin in [
        ("pion", [92.0, 110.0, 145.0, 200.0, 335.0]),
        ("proton", [530.0, 610.0, 760.0, 970.0]),
    ]:
        for energy in kin:
            if energy <= lookup(M[sp])[1][0] + 30.0:
                continue
            op = theta(M[sp], energy)
            for L in (6.0, 20.0):
                if L > 10.0 and eligible(op, sp) < 6.0:
                    continue
                T = edge(R, u, op, L, sp, extra=0.019)[0][0]
                assert np.all(np.isfinite(T)) and T.min() >= 0.0
                records.append((sp, energy, op, L, T.astype("f")))
    return records


def grid_search(R, beam, axis, ki, h, P, y, B):
    r, v, d, inc, n, p, c = R
    U = views()
    m = len(U)
    D = np.minimum(79, (d / 5.0).astype(np.int32)) * NB
    normal = cap(inc / d).astype("f")
    vx = v.T.astype("f")
    items = []
    for off in range(0, m, 512):
        z = U[off : off + 512].astype("f") @ vx
        ii, jj = np.where(z > np.cos(STEP * NB))
        bins = np.minimum(
            NB - 1, (np.arccos(np.clip(z[ii, jj], -1.0, 1.0)) / STEP).astype(np.int32)
        )
        items.append((ii.astype(np.int32) + off, jj.astype(np.int32), D[jj] + bins))
    a, j, bins = [np.concatenate(z) for z in zip(*items)]
    eff = normal[j]
    ix = np.flatnonzero((y[j] > 1.0e-8) | (h[j] > 1.0e-8))
    loc = a[ix]
    src = j[ix]
    # Absolute light from the analytic track. Broad nuisance light is
    # diluted by module averaging. The same null applies to all templates.
    pe = y[src].astype("f") / DSP
    wt = h[src].astype("f")
    inv = (1.0 / np.maximum(0.001, B[src])).astype("f")
    beta = (1.0 / np.expm1(0.93 * np.clip(P[src], 0.001, 20.0))).astype("f")
    loss = (eff * (1.0 / DSP + 0.93 * (1.0 - h[j]))).astype("f")
    records = []
    proj = U @ axis
    for sp, k, op, L, radial in library():
        bound = ceiling(ki, proj, M[beam], M[sp], 16.0 * 938.27208816)
        ok = bound >= max(lookup(M[sp])[1][0] + 30.0, k - 40.0)
        if not ok.any():
            continue
        T = radial[bins]
        exposure = np.bincount(a, weights=loss * T, minlength=m)
        signal = T[ix] * eff[ix]
        detected = pe * np.log1p(inv * signal) + wt * np.log1p(-beta * np.expm1(-0.93 * signal))
        score = 0.5 * (np.bincount(loc, weights=detected, minlength=m) - exposure)
        score[~ok] = -1.0e10
        # Distinct maxima at each radius. Preserve alternative energy
        # hypotheses rather than letting just the strongest light dominate.
        for k0 in range(3):
            i = score.argmax()
            if score[i] <= 0.0:
                break
            records.append((float(score[i]), i, sp, op, L, k0))
            score[(U @ U[i]) > 0.993] = -1.0e10
    return records


def begin(R, beam, axis, ki, h, P, y, B):
    rows = grid_search(R, beam, axis, ki, h, P, y, B)
    U = views()
    pool = []
    for value, i, sp, op, L, order in sorted(rows, key=lambda v: (v[-1], -v[0])):
        if any(U[i] @ u > 0.997 and abs(op - t) < 0.058 for v, u, t in pool):
            continue
        pool.append((value, U[i], op))
    return pool[:16]


def survey(R, x, beam, axis, ki, h, P, seed, y, B):
    pool = begin(R, beam, axis, ki, h, P, y, B)
    mod = module(beam)
    rows = []
    local = h - condition(h, P, mod)[0]
    for value, u, op in pool:
        # The direct fit scans path lengths and radii measured from a
        # typical mid-path direction. Translate the outer radius accordingly.
        candidate = search(
            R,
            x,
            beam,
            axis,
            ki,
            h,
            P,
            seed,
            y,
            B,
            [(np.sqrt(2.0 * value), u, op + d) for d in (-0.048, -0.014, 0.018)],
        )
        if candidate is None:
            continue
        r, C, S, E = candidate
        mass = S / S.sum()
        if any(np.minimum(mass, v).sum() > 0.87 for _, _, _, v in rows):
            continue
        pred = np.clip(h - condition(h, P + S, mod)[0], 1.0e-10, 1.0 - 1.0e-10)
        null = np.clip(local, 1.0e-10, 1.0 - 1.0e-10)
        log = h * np.log(pred / null) + (1.0 - h) * np.log((1.0 - pred) / (1.0 - null))
        r["local"], r["local_held"], r["local_pull"] = contrast(log, h, mod)
        r.update(grid=value, initial_axis=u.tolist(), initial_op=np.degrees(op))
        profiles = []
        for alternatives in [np.zeros_like(S), E]:
            Q = B.copy()
            for repeat in range(6):
                rest = y * Q / (Q + S + alternatives)
                Q = (
                    0.5 * (neighbors(beam) @ (neighbors(beam) @ rest))
                    + 0.10 * B
                    + (0.12 * rest.sum() + 1.0) / len(rest)
                )
            profiles.append(C / (Q + S + alternatives))
        rows.append((r, np.column_stack([C / (P + S), profiles[1], profiles[0]]), S, mass))
        if len(rows) >= 8:
            break
    for j, (r, prof, S, mass) in enumerate(rows):
        r.update(channel=j, directions=len(rows))
    return [(r, prof, S) for r, prof, S, mass in rows]


def measure(Z, beam, times, F, b):
    if beam == "muon" or not b or F.shape[1] > 4:
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    q = g["charges"]
    grey = F[:, 0]
    w = np.minimum(q, 2.0)
    if (grey @ w) < 15.0 or len(np.unique(ids[grey > 1.0e-9])) < minimum_pmts():
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    axis = unit(np.array(cut["tangent"]))
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.00001:
        return
    shift = axis @ (x + PORT - np.array(cut["xyz"]))
    r, k, _ = lookup(M[beam])
    ki = float(np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, k))
    if ki < k[0] + 30.0:
        return
    p, n, rev, *_ = water(beam)
    i = rev[ids]
    mod = module(beam)
    R = rays(p, n, x)
    K = neighbors(beam)

    def add(s):
        return np.bincount(i, weights=s, minlength=len(p))

    y = add(q * grey / GAIN)
    if np.minimum(1.0, y).sum() < minimum_pmts():
        return
    known = add(q * (1.0 - grey) / GAIN)
    B = 0.5 * (K @ (K @ y)) + 0.045 * (K @ known) + (0.12 * y.sum() + 1.0) / len(y)
    t = np.asarray(times)[g["input_indices"]] - R[2][i] * (1.388 / 29.9792458)
    live = w * F[:, b]
    order = t.argsort()
    mid = t[order[np.searchsorted(live[order].cumsum(), 0.5 * live.sum())]]
    dt = t - mid
    wt = 0.25 + 0.75 * np.exp(-0.5 * (dt / 1.8) ** 2)
    tmap = hit_support(i, q, grey, len(y))
    P = null_rate(K, tmap, known)
    seed = add(grey * w * wt) / np.maximum(0.01, add(grey * w))
    seed *= tmap
    pool = survey(R, x, beam, axis, ki, tmap, P, seed, y, B)
    if not pool:
        return
    rows = []
    data = []
    for note, profiles, S in pool:
        Y = grey[:, None] * profiles[i]
        after = profiles[:, 2]
        c = w * Y[:, 2]
        m = max(0.001, c.sum())
        note.update(
            tag=b,
            groups=F.shape[1] - 1,
            shift=shift,
            vertex=(x + PORT).tolist(),
            with_vertex=bool(vertex),
            active=bool(Z.get("candidate")),
            time=c @ np.clip(dt, -5.0, 5.0) / m,
            rms=np.sqrt(c @ np.minimum(12.0, dt * dt) / m),
            mass=m,
            known=c @ ((K @ known)[i]) / m,
            pe_observed=y.sum(),
            pe_assigned=y @ after,
            pull_pe=(y @ after - note["light"]) / np.sqrt(1.0 + DSP * note["light"]),
        )
        assert Y.min(initial=0.0) >= -1.0e-10 and np.max(Y - grey[:, None]) < 1.0e-8
        expect, sigma, prob = occupancy(i, q, Y[:, 2])
        note.update(expect=expect, sigma=sigma, qualify=prob)
        mass = add(c) / m
        overlap = []
        reuse = []
        for j in range(1, F.shape[1]):
            h = add(w * F[:, j])
            h /= max(0.0001, h.sum())
            a = np.minimum(np.bincount(mod, weights=mass), np.bincount(mod, weights=h)).sum()
            if j == b:
                note["incident_overlap"] = a
            else:
                overlap.append(a)
                reuse.append(h @ (S / (S + B)))
        note.update(overlap=max([0.0] + overlap), fraction=max([0.0] + reuse))
        rows.append(note)
        data.append(Y)
    return dict(tag=b, groups=F.shape[1] - 1, rows=rows), np.column_stack(data)
