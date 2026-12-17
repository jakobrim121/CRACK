"""Individual transverse-scattering paths for a charged daughter and a
displaced electron core. A diffuse electromagnetic cascade is a third option.
The same light, floor, water geometry and vertex uncertainty are used in all.
"""

import numpy as np
from .parallax_track import (
    photon,
    hadron,
    shower,
    incoming,
    seeds,
    rays,
    water,
    lookup,
    neighbors,
    module,
    contrast,
)
from .parallax_track import M, PORT, GAIN, COEF, DSP, X0, SAT, H, N, chart, cap
from .path_duel import tables, radiant
from .linked_bend import Light


class Arm(Light):
    """Linearize the angular residual, retaining nonlinear PE intensities.
    The daughter direction, starting position and transverse deviations are
    correlated across all receivers. Width includes unresolved within-step
    diffusion only. The propagated kicks account for the rest.
    """

    def __init__(self, R, x, u, L, sp, k, shift, brightness, y, X, average=False):
        self.y, self.X = y, X
        p = R[5]
        n = R[4]
        d = max(2, min(16, int(np.ceil(L / 6.0))))
        ell = L / d
        t = (np.arange(2 * d) + 0.5) * ell * 0.5
        knots = (np.arange(d) + 0.5) * ell
        if sp == "electron":
            op = np.full(len(t), SAT)
            # Effective leading-electron momentum. Bracket coherent and
            # strongly scattered paths using the fitted energy budget.
            dt = ell / X0
            step = dt * (13.6 / np.maximum(8.0, k - 2.0 * knots)) ** 2
        else:
            m = M[sp]
            ran, K, var, theta = tables(m)
            r = radiant(k, m)
            step = np.maximum(1.0e-10, -np.diff(np.interp(r - ell * np.arange(d + 1), ran, var)))
            op = np.interp(r - t, ran, theta)
        self.scale = np.r_[3.0, 3.0, 5.0, 0.055, 0.055, 0.008, np.repeat(np.sqrt(step), 2)]
        self.prior = np.zeros_like(self.scale)
        b = chart(u)
        center = x + u * (t[:, None] + shift)
        rr = np.maximum(
            0.01, (p * p).sum(1) + (center * center).sum(1)[:, None] - 2.0 * center @ p.T
        )
        c = (p @ u - (center @ u)[:, None]) / np.sqrt(rr)
        gap = np.arccos(np.clip(c, -1.0, 1.0)) - op[:, None]
        w = 0.020**2 + 0.25 * step.repeat(2)[:, None] + (1.925**2 + 2.0**2) / rr
        if average:
            # Alternative ensemble of unresolved paths. Integrate each
            # projected step variance, including the position-direction
            # covariance, then omit the already integrated kick parameters.
            flight = (p @ u - (center @ u)[:, None]) / rr
            delta = t[:, None] - knots
            for l in range(d):
                v = delta[:, l]
                w += step[l] * (v >= 0.0)[:, None] * (1.0 + v[:, None] * flight) ** 2
            self.scale = self.scale[:6]
            self.prior = self.prior[:6]
        i, j = np.nonzero(abs(gap) < 0.16 + 6.0 * np.sqrt(w))
        self.i, self.j = i, j
        r = np.sqrt(rr[i, j])
        iv = self.iv = 1.0 / w[i, j]
        self.g = gap[i, j]
        ray = (p[j] - center[i]) / r[:, None]
        front = -(ray * n[j]).sum(1)
        self.coeff = (
            brightness
            * ell
            * 0.5
            * COEF
            * cap(front)
            * np.sin(op[i])
            * np.sqrt(iv)
            / ((2.0 * np.pi) ** 1.5 * (r * r + 100.0))
        )
        st = np.sqrt(np.maximum(1.0e-8, 1.0 - c[i, j, None] ** 2))
        turn = (ray - c[i, j, None] * u) @ b.T / st
        disp = (c[i, j, None] * ray - u) / (st * r[:, None])
        perp = disp @ b.T
        T = t[i, None]
        dz = T - knots
        ang = (
            turn[:, None, :] * (dz >= 0.0)[:, :, None]
            + perp[:, None, :] * np.maximum(0.0, dz)[:, :, None]
        )
        self.E = np.column_stack(
            (perp, disp @ u, turn + (T + shift) * perp, np.ones(len(i)), ang.reshape(len(i), 2 * d))
        )
        if average:
            self.E = self.E[:, :6]
        self.t = t


def maxlight(R, x, u, sp, k, L, shift, amp, y, X, average=False):
    c = R[-1]
    wall = np.min(np.divide(c, N @ u, out=np.full_like(c, 1.0e8), where=N @ u > 1.0e-10))
    if sp in M:
        L = min(L, radiant(k, M[sp]))
    L = min(wall - shift, L)
    if L < 1.0 or k <= 0.0:
        return
    f = Arm(R, x, u, L, sp, k, shift, amp, y, X, average)
    if not len(f.i):
        return
    q = f.optimize(f.scale)
    d = len(f.scale)
    s = f.bin(q["mu"])
    t = f.t[f.i]
    obs = y * s / q["v"]
    if sp in M:
        m = M[sp]
        cut = radiant(k, m) - radiant(tables(m)[1][0] + 30.0, m)
        elig = f.bin(q["mu"] * (t <= cut))
        ok = y * elig / q["v"]
    else:
        ok = obs
    info = dict(
        sp=sp,
        average=average,
        len=L,
        e=k,
        amp=q["w"][d] * amp,
        light=s.sum(),
        first=np.minimum(1.0, ok).sum(),
        sky=q["w"][-2],
        ambient=q["w"][-1],
        score=q["score"],
        peak=q["peak"],
        move=np.linalg.norm(q["x"][:3]),
        turn=np.linalg.norm(q["x"][3:5]),
        cost=q["w"][:d] @ q["w"][:d],
        shift=shift,
    )
    return info, q["v"], s, obs


def analyze(R, x, mod, seed, y, B, signal, beam, ki, axis):
    w = seed > 1.0e-9
    if w.sum() < 15 or seed.sum() < 30.0:
        return
    U = seeds(R[0], w, seed[w] / seed.sum())
    if U is None:
        return
    trial = hadron(R, U, seed, beam, ki, axis, y, B)
    if trial is None:
        return
    lh, u, hydrogen, frac, L, sp, amp, k, lim, op, S = trial
    V = np.vstack((U, u))
    other = photon(R, V, seed, y, B)
    sh = shower(R, V, x, y, B)
    if not other or not sh:
        return
    le, v, D, s, g, scale, E = other
    lp, z, flight, energy, a, compact, A = sh
    X = np.column_stack([np.full(len(y), max(0.001, y.mean())), B])
    # Permit terminating before the analysis margin and proceeding down
    # through it to the optical threshold. Explore shorter and longer paths.
    capL = radiant(k, M[sp])
    steps = sorted(set([min(capL, max(2.0, L + t)) for t in (-0.20 * L, 0.0, 0.25 * L)] + [capL]))

    def select(seq):
        good = [r for r in seq if r]
        if good:
            return max(good, key=lambda r: r[0]["score"])

    h = select(maxlight(R, x, u, sp, k, t, 0.0, 1.0, y, X) for t in steps)
    if not h:
        return
    # Deliberately include an energetic, weakly diffusing electron even
    # if a less energetic core is preferred by the average range.
    hi = ki + (M[beam] if beam == "pion" else 0.0)
    ec = min(hi, 2.0 * X0 * np.expm1(min(4.0, s / X0)))
    e = select(
        maxlight(R, x, v, "electron", k1, min(s * length, 0.5 * k1), D, b, y, X)
        for k1 in [hi, max(ec, 0.5 * hi)]
        for length in [0.80, 1.0, 1.25, 1.5]
        for b in sorted({1.0, max(0.33, min(2.0, round(scale / length * 2.0) * 0.5))})
    )
    if not e:
        return
    h0, e0 = h, e
    # Independent propagation and envelope alternatives face the same
    # angular, vertex, normalization and ambient terms in the comparison.
    h = select([h0] + [maxlight(R, x, u, sp, k, l, 0.0, 1.0, y, X, True) for l in steps])
    e = select(
        [e0]
        + [
            maxlight(R, x, v, "electron", k1, min(s * ratio, 0.5 * k1), D, b, y, X, True)
            for k1 in [hi, max(ec, 0.5 * hi)]
            for ratio in [1.0, 1.25]
            for b in sorted({1.0, max(0.33, min(2.0, round(scale / ratio * 2.0) * 0.5))})
        ]
    )
    ph, vh, H0, obs = h
    pe, ve, E0, _ = e
    rates = dict(
        path_only=h0[0]["score"] - e0[0]["score"],
        hadron=lh,
        em=le,
        shower=lp,
        preference=lh - le,
        original=lh - lp,
        apparent=g,
        primary=ki,
        limit=lim,
        before=L,
        op=np.degrees(op),
        angle=np.degrees(np.arccos(np.clip(u @ axis, -1.0, 1.0))),
        axis=u.tolist(),
        photon=v.tolist(),
        depth=D,
        scale=scale,
        dist=s,
        material=sp,
        light=signal.sum(),
        total=seed.sum(),
        heldout=pe["shift"],
        difference=ph["score"] - pe["score"],
        maximum=ph["peak"] - pe["peak"],
        extent=ph["len"] * np.sin(op),
        change=ph["len"] - L,
    )
    rates.update({"h_" + c: z for c, z in ph.items()})
    rates.update({"e_" + c: z for c, z in pe.items()})
    overlap = np.minimum(obs, signal)
    rates.update(
        sites=np.minimum(1.0, overlap).sum(),
        covered=overlap.sum() / max(0.001, signal.sum()),
        purity=overlap.sum() / max(0.001, obs.sum()),
    )

    def log(u, v):
        return (y * np.log(u / v) - u + v) / DSP

    def internal(h):
        return signal * np.log(0.98 * h / max(0.01, h.sum()) + 0.02 / len(y)) / DSP

    pair = log(vh, ve)
    baseline = log(vh, B)
    for key, r in [
        ("track", pair),
        ("need", baseline),
        ("shape", internal(H0) - internal(E0)),
        ("template", log(vh, B + A)),
        ("old", log(vh, B + E)),
        ("existing", log(vh, B + S)),
        ("shower_shape", internal(H0) - internal(A)),
    ]:
        amount, held, pull = contrast(r, y, mod)
        rates[key] = amount
        rates[key + "_held"] = held
        rates[key + "_pull"] = pull
    return rates


def measure(Z, beam, times):
    if beam == "muon" or not Z["secondary_evidence"]:
        return
    W = Z["baseline"]
    g = W["groups"]
    F = g["fractions"]
    b = W["beam_column"]
    if not b:
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    p, n, rev, *_ = water(beam)
    ids = g["pmt_ids"]
    q = g["charges"]
    ix = rev[ids]
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    axis = np.array(cut["tangent"])
    shift = axis @ (x + PORT - np.array(cut["xyz"]))
    r, E, _ = lookup(M[beam])
    ki = np.interp(cut["rg"] - max(0.0, cut["length"] + shift), r, E)
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)

    def pool(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    y = pool(q * np.maximum(0.0, 1.0 - F[:, b]) / GAIN)
    rows = []
    for link in Z["secondary_evidence"]:
        j = link["j"]
        signal = pool(q * F[:, j] / GAIN)
        seed = pool(np.minimum(2.0, q) * F[:, j])
        other = np.maximum(0.0, y - signal)
        background = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / len(y)
        z = analyze(R, x, mod, seed, y, background, signal, beam, ki, axis)
        if z:
            rows.append(dict(j=j, linked=link["path"], immediate=link["immediate"], **z))
    if rows:
        return dict(rows=rows, shift=shift), None
