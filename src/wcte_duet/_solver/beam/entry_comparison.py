"""Short beam at the port from light left over by all prior tracks.
Generate trajectories using only residual charge, evaluate on all pulses,
and keep the prior tracks fixed. No fitted beam assignment is required.
"""

from wcte_duet.settings import minimum_pmts
from .unbroken import solve, basis, grids, GAIN, DSP, water, neighbors
from ..light.pulse_law import Receivers
from ..tracks.edge_track import module
from ..tracks.parallax_track import contrast
from ..decay.two_body_flight import lookup
from ..tracks.channel_track import M
from functools import lru_cache
import numpy as np

STEP = 7.9883


@lru_cache(2)
def library(beam):
    D, e, R, L, full, rev, wall = grids(beam)
    ran, kin, _ = lookup(M[beam])
    margin = np.interp(kin[0] + 30.0, kin, ran)
    i = (L <= 3.0 * STEP) & (~full) & (R - L >= margin - 1.5) & (e >= 8.0)
    return D[i], e[i], R[i], L[i], rev, margin


def propose(sp, Y):
    D, expect, R, L, rev, margin = library(sp)
    X = basis(sp, Y)
    rough = D @ np.sqrt(np.column_stack((Y, np.maximum(0.0, Y - X[:, 1])))).astype(np.float32)
    c = np.clip(rough / expect[:, None], np.sqrt(0.80), np.sqrt(1.20))
    score = 2.0 * rough * c - expect[:, None] * c * c
    # The square root filter can miss a few widely spaced PE. Include
    # conditional hit locations on short tracks without suppressing a seed
    # just because charge is not present at every predicted PMT.
    active = Y > 1.0e-6
    thin = L < STEP
    loc = D[thin][:, active].astype(float) ** 2
    gain = (
        np.log1p(loc / (X[active, 1] + max(0.01, 0.1 * Y.mean()))) @ np.minimum(Y[active], 2.0)
        - 0.8 * expect[thin]
    )
    more = np.full(len(D), -1.0e8)
    more[thin] = gain
    score = np.column_stack([score, more])
    order = np.argsort(-score, axis=0)
    trials = []
    for method in (0, 1, 2):
        count = 0
        for i in order[:80, method]:
            if score[i, method] < 2.0:
                break
            if any(abs(R[i] - R[j]) < 12.0 and abs(L[i] - L[j]) < 6.0 for j in trials):
                continue
            trials.append(i)
            count += 1
            if count >= 2:
                break
    if not trials:
        return
    null = solve(sp, Y, X, 0.0, 0.0, ambient=True)
    a = [solve(sp, Y, X, L[i], R[i]) for i in trials]

    def best():
        return max(a, key=lambda f: f[0]["score"])

    start = best()[0]
    if start["score"] < null["score"] - 2.0:
        return
    # Hold the vertex fixed as the entrance opening is changed, then
    # fine-tune the path length. Retain the distinct range predictions.
    for d in [6.0, 3.0]:
        h = best()[0]
        for dr in [-d, d]:
            rr = h["rg"] + dr
            if h["length"] + margin <= rr <= R.max():
                a.append(solve(sp, Y, X, h["length"], rr))
        h = best()[0]
        for dl in [-d * 0.5, d * 0.5]:
            l = h["length"] + dl
            if 1.5 <= l <= min(3.0 * STEP, h["rg"] - margin):
                a.append(solve(sp, Y, X, l, h["rg"]))
    h, S, W, T = best()
    if h["score"] <= null["score"]:
        return
    return h, S, W, T, X @ np.array([null["sky"], null["local"]]), h["score"] - null["score"]


def proposed(Z, beam, times, F, b):
    if beam == "muon" or F.shape[1] > 4:
        return
    g = Z["groups"]
    q = g["charges"]
    ids = g["pmt_ids"]
    if not len(q) or np.minimum(1.0, q * F[:, 0]).sum() < 12.0:
        return
    pos, _, rev, *_ = water(beam)
    ix = rev[ids]
    assert min(ix) >= 0

    def pool(y):
        return np.bincount(ix, weights=y, minlength=len(pos))

    grey = F[:, 0].clip(0.0, 1.0)
    y = pool(q / GAIN)
    Y = pool(q * grey / GAIN)
    known = np.maximum(0.0, y - Y)
    if np.minimum(Y, 1.0).sum() < 12.0:
        return
    z = propose(beam, Y)
    if not z:
        return
    h, S, W, t, ambient, delta = z
    mod = module(beam)
    D, e, R, L, rev, margin = library(beam)

    def checks(f):
        n = np.maximum(1.0, np.rint(q / GAIN))
        p = -np.expm1(pool(n * np.log(np.maximum(1.0e-12, 1.0 - f))))
        return p.sum(), np.sqrt(max(0.0, p @ (1.0 - p)))

    # One allocation never touches earlier tracks. For an alternative,
    # account for finite energy resolution of existing tracks in the
    # likelihood, while still requiring charge conservation in the output.
    K = neighbors(beam)
    keep = K @ known
    smooth = 0.35 * known + 0.60 * keep + 0.05 * known.mean()
    f = np.minimum(grey, grey * S[ix] / W[ix])
    h0 = np.minimum(grey, (S / (W + smooth))[ix])
    nh, sig = checks(f)
    if nh < 10.0:
        return
    pm, ds = checks(h0)
    B = F[:, b] if b else np.zeros(len(q))
    old = pool(B * q / GAIN)

    def cover(a, v):
        return np.minimum(a, v).sum() / max(0.01, a.sum())

    prob = Y * S / W
    power = S.sum()
    support = prob.sum()
    zone = np.arctan2(pos[:, 1], pos[:, 0])
    light = np.bincount(
        (np.arange(len(zone)) * 0 + np.floor((zone + np.pi) * 8.0 / (2.0 * np.pi))).astype(int) % 8,
        weights=np.minimum(1.0, prob),
        minlength=8,
    )
    law = Receivers(y * GAIN)
    note = dict(
        tag=b or 0,
        m=F.shape[1] - 1,
        length=h["length"],
        rg=h["rg"],
        margin=margin,
        axis=h["tangent"],
        open=h["open_in"],
        theta=h["open_end"],
        amp=h["amp"],
        charge=power,
        visible=nh,
        spread=sig,
        assigned=support,
        other=pm,
        error=ds,
        old=old.sum(),
        observed=Y.sum(),
        delta=delta,
        inside=h["rg"] - h["length"] - margin,
        cost=h["cost"],
        logdet=h["logdet"],
        lateral=np.linalg.norm(h["initial"][:2]),
        end=h["xyz"],
        sectors=(light >= 1.0).sum(),
        modules=(np.bincount(mod, weights=np.minimum(1.0, prob)) >= 1.0).sum(),
        overlap=cover(S, old),
        coincidence=cover(S, smooth),
        available=cover(prob, y * S / (W + smooth)),
        response=cover(S, Y),
        deviance=(support - power) / np.sqrt(1.0 + DSP * power + (0.15 * power) ** 2),
    )

    def evidence(name, z):
        d, r, s = contrast(z, y, mod)
        note.update({name: d, name + "_held": r, name + "_pull": s})

    evidence("conditional", (Y * np.log(W / ambient) + ambient - W) / DSP)
    # Absolute measured pulse likelihood, silent PMTs included. Verify
    # response under smoothing and with all neighboring charge retained.
    for key, extra in [("smooth", smooth), ("neighbor", keep)]:
        v = W + extra
        u = ambient + extra
        t0, area = law.split(u, v)
        evidence(key, t0)
        evidence(key + "_area", area)
        evidence(key + "_mark", t0 - area)
        evidence(key + "_pe", (y * np.log(v / u) + u - v) / DSP)

        def local(q):
            return q / np.bincount(mod, weights=q)[mod]

        evidence(key + "_local", y * np.log(local(v) / local(u)) / DSP)
        if key == "smooth":
            evidence("bright", np.where(v >= u, t0, 0.0))
            evidence("dark", np.where(v < u, t0, 0.0))
    # Profile whether the prior beam column independently looks like
    # the start of a complete or interrupted trajectory at the port.
    A, E, rg, ln, whole, *_ = grids(beam)
    a = A @ np.sqrt(old).astype(np.float32)
    j = np.argmax(2.0 * a - E)
    note.update(
        prior_score=float((2.0 * a[j] - E[j]) / max(1.0, old.sum())),
        prior_length=ln[j],
        prior_range=rg[j],
        prior_energy=float(np.interp(rg[j], *lookup(M[beam])[:2])),
        energy=float(np.interp(h["rg"], *lookup(M[beam])[:2])),
        old_direct=cover(S, A[j] ** 2),
    )
    return note, np.column_stack([f, h0])


from .entry_order import rank
from ..light.surface_test import compare
from ..tracks.edge_track import rays
from ..views.radiance_view import PORT
from ..ring_geometry import N, H


def classify(g, sp, F, b, f, info):
    p, n, rev, *_ = water(sp)
    x = np.asarray(info["end"]) - PORT
    if np.max(N @ (x + PORT) - H) > 0.0:
        return
    R = rays(p, n, x)
    mod = module(sp)
    K = neighbors(sp)
    axis = np.asarray(info["axis"])
    q = g["charges"]
    ix = rev[g["pmt_ids"]]
    r, e, _ = lookup(M[sp])
    ki = np.interp(info["rg"] - info["length"], r, e)

    def pool(v):
        return np.bincount(ix, weights=v, minlength=len(p))

    full = pool(q / GAIN)
    y = pool(q * (1.0 - f) / GAIN)
    old = pool(q * F[:, b] / GAIN)
    seed = pool(np.minimum(2.0, q) * F[:, b])
    anchor = full - y
    dense = 0.50 * anchor + 0.45 * (K @ anchor) + 0.05 * anchor.mean()
    rest = np.maximum(0.0, y - old)
    B = 0.90 * (K @ rest) + (0.10 * rest.sum() + 1.0) / len(y)
    return compare(R, x, mod, seed, old, y, B, full, dense, Receivers(full * GAIN), axis, sp, ki, K)


def measure(Z, beam, times, F, b):
    v = proposed(Z, beam, times, F, b)
    if v is None:
        return
    r, Y = v
    if r["visible"] < minimum_pmts() or r["delta"] < 0.0 or r["sectors"] < 3 or r["modules"] < 3:
        return
    g = Z["groups"]
    f = Y[:, 0]
    if len(np.unique(g["pmt_ids"][f > 1.0e-10])) < minimum_pmts():
        return
    # The following columns are mutually exclusive hypotheses. Each
    # rank calculation uses a single column and the full observed PMT set.
    cols = [f]
    if b:
        cols.extend([F[:, b], F[:, b] + f])
    H0 = np.column_stack([np.zeros(len(f)), *cols])
    rows = rank(g, H0, beam, times)
    if len(rows) != len(cols):
        return
    before = classify(g, beam, F, b, f, r) if b else None
    return dict(initial=r, columns=rows, old=before), Y
