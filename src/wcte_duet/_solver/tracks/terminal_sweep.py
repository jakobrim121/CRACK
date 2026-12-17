"""Find a further cone from the fitted end of the second charged segment.
Fit no labelled third group. Accumulate residual cone votes with local
acceptance and complete the likelihood on every surveyed tube.
"""

from wcte_duet.settings import minimum_pmts
from functools import lru_cache
import numpy as np
from ..beam.mass_bend import M, margin, kinetic, radiant, prongs, water, PORT, GAIN
from .linked_bend import DSP, N, H
from .channel_track import hadron, shower, shared, edge, unit, ceiling, P
from ..views.network_view import neighbors
from .edge_track import rays, module
from ..ring_geometry import assess
from .path_duel import theta
from .held_track import seeds
from scipy.ndimage import gaussian_filter1d


@lru_cache(1)
def sphere(N=3072):
    z = (np.arange(N) + 0.5) * 2.0 / N - 1.0
    phi = np.arange(N) * (np.pi * (3.0 - np.sqrt(5.0)))
    s = np.sqrt(1.0 - z * z)
    return np.c_[s * np.cos(phi), s * np.sin(phi), z]


def vote(R, seed, bg):
    # Difference of observed and expected annular occupation.
    # Suppress directions which place all support on one side of a cone.
    _, r, d, *_ = R
    U = sphere()
    T = 0.035
    best = np.empty(len(U))
    radii = np.empty(len(U))
    for lo in range(0, len(U), 192):
        V = U[lo : lo + 192]
        n = len(V)
        dot = V @ r.T
        bins = np.minimum(27, (np.arccos(np.clip(dot, -1.0, 1.0)) / T).astype(int))
        idx = (bins + np.arange(n)[:, None] * 28).ravel()

        def collect(w):
            val = np.bincount(idx, weights=np.tile(w, n), minlength=n * 28).reshape(n, 28)
            val[:, 27] = 0.0
            return gaussian_filter1d(val, 1.18, axis=1, mode="constant") * 3.0

        c = collect(seed)
        b = collect(bg)
        valid = np.maximum(0.0, c - b)
        gain = (b + valid) * np.log1p(valid / (b + 0.7)) - valid
        g = gain[:, 3:22]
        j = g.argmax(axis=1) + 3
        best[lo : lo + n] = gain[np.arange(n), j]
        radii[lo : lo + n] = (j + 0.5) * T
    choices = []
    for i in np.argsort(-best)[:100]:
        u = U[i]
        op = radii[i]
        if any(u @ d > 0.997 for _, d in choices):
            continue
        dot = np.clip(r @ u, -1.0, 1.0)
        phi = np.arccos(dot)
        hits = seed * np.exp(-0.5 * ((phi - op) / 0.051) ** 2)
        e = hits @ unit(r - dot[:, None] * u) / max(1.0e-8, hits.sum())
        val = best[i] * (1.0 - 0.72 * min(1.0, e @ e))
        choices.append((val, u))
    return np.stack([u for _, u in sorted(choices, key=lambda k: -k[0])[:6]])


def examine(g, F, b, j, beam, model, axis, times):
    p, n, rev, *_ = water(beam)
    ix = rev[g["pmt_ids"]]
    K = neighbors(beam)
    q = g["charges"]
    mod = module(beam)

    def add(w):
        return np.bincount(ix, weights=w, minlength=len(p))

    grey = F[:, 0]
    seed = add(grey * np.minimum(q, 2.0))
    if np.minimum(seed, 1.0).sum() < minimum_pmts():
        return
    y = add(grey * q / GAIN)
    known = add((1.0 - grey) * q / GAIN)
    spill = K @ known
    bg0 = K @ y
    B = 0.36 * bg0 + 0.035 * spill + (0.09 * y.sum() + 1.0) / len(p)
    parent = model["sp"]
    m = M[parent]
    L = model["L"]
    l = model["l"]
    u, z = axis["u"], axis["z"]
    rng = radiant(model["ko"], m)
    v = L * u
    if l < 4.0 or np.max((PORT + v) @ N.T - H) > 0.0:
        return
    # Nominal end and two neighboring sites. These are fixed before
    # locating a daughter. Reject non-radiating endpoints.
    options = []
    for shift in (0.0, -7.9883, 7.9883):
        s = l + shift
        loc = v + s * z
        if min(s, rng - s) < 2.0 or np.max(N @ (loc + PORT) - H) > -0.1:
            continue
        ki = kinetic(rng - s, m)
        if (
            max(ceiling(ki, 1.0, m, m2, 16.0 * P) - kinetic(margin(m2), m2) for m2 in M.values())
            <= 0.0
        ):
            continue
        R = rays(p, n, loc)
        U = vote(R, seed, K @ seed)
        a = seed > 1.0e-6
        prior = seeds(R[0], a, seed[a] / seed[a].sum())
        if prior is not None:
            U = np.vstack((U, prior[:3]))
        h = hadron(R, U, seed, parent, ki, z, y, B)
        if h is not None:
            options.append((h[0] - 0.5 * (shift / 7.9883) ** 2, h, R, U, loc, s, ki))
    if not options:
        return
    top, h, R, U, loc, s, ki = max(options, key=lambda r: r[0])
    ll, d, hyd, frac, dist, sp, amp, ko, lim, op, direct = h
    if ll < np.log(19.0) or dist < 1.0:
        return
    # Competing electron pairs: allow conversion after either interaction.
    V = np.vstack([U[:4], d])
    one = shower(R, V, loc, y, B)
    R0 = rays(p, n, v)
    W = vote(R0, seed, K @ seed)
    first = shower(R0, W[:4], v, y, B)
    cases = [a for a in (first, one) if a is not None]
    winner = max(cases, key=lambda k: k[0]) if cases else None
    est = winner[-1] if winner is not None else np.zeros(len(p))
    extra = shower(R, V, loc, y, B + est)
    if extra is not None:
        a, e = shared(extra[-1], est, y, B, True)
        null = a + e
    else:
        null = est
    D, E = shared(direct, est, y, B, False)
    alternative = E + D

    def delta(v, w):
        return (y * np.log((B + v) / (B + w)) - v + w) / DSP

    def held(v):
        return float(v.sum() - np.bincount(mod, weights=v).max())

    gain = delta(alternative, null)
    test = delta(alternative, E)
    _, g0, width, _, _, band = edge(R, d, op, dist, sp)
    cloud = band(np.deg2rad(8.0))[0]
    sharp = delta(alternative, E + cloud * D.sum() / max(1.0e-10, cloud.sum()))
    # A straight continuation is also possible, e.g. an optical tail
    # beyond the assigned endpoint of the second arm.
    A, _, _, _, _, _ = edge(R, z, theta(m, ki), np.array([1.0e4]), parent)
    tail, light = shared(A[0], est, y, B, False)
    curving = delta(alternative, tail + light)
    w = D / (B + alternative)
    f = grey * w[ix]
    t = np.asarray(times)[g["input_indices"]]

    # Offset removed with a robust time location from the incoming charge.
    # Use ray distance minus particle time for an approximate first check.
    def beta(m, k):
        return np.sqrt(k * (k + 2.0 * m)) / (k + m)

    c = 29.9792458
    nominal = (L / beta(M[beam], model["ki"]) + s / beta(m, ki)) / c
    prep = np.linalg.norm(p[ix], axis=1) * 1.388 / c
    observation = t - prep
    W0 = F[:, b] * np.minimum(q, 2.0)
    u0 = np.argsort(observation)
    md = observation[u0[np.searchsorted(W0[u0].cumsum(), 0.5 * W0.sum())]]
    dt = t - md - nominal - np.linalg.norm(p[ix] - loc, axis=1) * 1.388 / c
    weight = np.minimum(q, 2.0) * f
    geo = assess(loc + PORT, z, d, np.degrees(theta(m, ki)), np.degrees(op), disks=False)
    signed = weight @ dt / max(1.0e-6, weight.sum())
    clock = weight @ np.minimum(9.0, dt**2) / max(1.0e-6, weight.sum())
    nsites = np.minimum(1.0, add(f * q)).sum()
    W = D / (B + D)
    a = add(np.minimum(q, 2.0) * f)
    blocks = np.bincount(mod, weights=a)
    record = dict(
        b=b,
        j=j,
        L=L,
        l=l,
        s=s,
        parent=parent,
        sp=sp,
        shift=s - l,
        kinetic=ki,
        ko=ko,
        limit=lim,
        angle=geo["angle_deg"],
        opening=np.degrees(op),
        separation=geo["score"],
        wall=geo["L_out_cm"],
        length=dist,
        hydrogen=hyd,
        primary=model["angle"],
        yielding=D.sum(),
        light=weight.sum(),
        sites=nsites,
        heldlight=weight.sum() - blocks.max(),
        timed=signed,
        clock=clock,
        gain=gain.sum(),
        held=held(gain),
        need=test.sum(),
        stable=held(test),
        sharp=sharp.sum(),
        edge=held(sharp),
        turn=curving.sum(),
        turnheld=held(curving),
        direct=ll,
        background=y.sum(),
        companion=E.sum(),
        em=winner[0] if winner is not None else 0.0,
        source="first" if winner is first else "second",
        primaryShare=add(q * F[:, b]).sum(),
        greyShare=y.sum(),
        support=weight.sum() / seed.sum(),
    )
    return record, np.column_stack((f, grey * W[ix]))


def measure(Z, beam, times, F, b, r):
    if not b or not r or F.shape[1] != 3:
        return
    h = prongs(Z, beam)
    g = Z["groups"]
    assert h and h["tag"] == r["tag"]
    U = g["fractions"]
    j = 3 - b
    w = np.minimum(2.0, g["charges"])

    def overlap(l, r):
        return 2.0 * (w @ np.minimum(l, r)) / max(1.0e-8, w @ (l + r))

    if overlap(U[:, h["b"]], F[:, b]) < 0.80 or overlap(U[:, h["j"]], F[:, j]) < 0.80:
        return
    return examine(g, F, b, j, beam, r, h, times)
