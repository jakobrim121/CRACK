"""Profile a beam against a nonnegative field of neighbouring light.
The broad alternative adapts as primary PE are removed. Having a beam
assigned to a PMT cannot be used as independent proof of its own background.
"""

import numpy as np
from functools import lru_cache
from .unbroken import grids, solve, library, water, optics, neighbors, GAIN, DSP
from .beam_profile import profile
from scipy.special import logsumexp


@lru_cache(2)
def patterns(beam):
    S, _, R, L, limit, _, rev, wall = library(beam)
    K = neighbors(beam)
    kernel = K.astype(np.float32)
    # A centered template is a signed edge and level test. Suppress broad
    # nuisance light that is shared by many adjacent sensors.
    T = S - (kernel @ S.T).T
    return S, T, T * T


def split(beam, Y, q, ids, B):
    p, _, rev, _, _, t = water(beam)
    i = rev[ids]
    n = len(p)
    K = neighbors(beam)

    def pool(x):
        return np.bincount(i, weights=x, minlength=n)

    mass = pool(B * q / GAIN)
    if Y.sum() < 20 or mass.sum() < 3:
        return
    S, _, R, L, limit, _, _, wall = library(beam)
    _, T, U = patterns(beam)
    smooth = K @ Y
    # A unit offset regularizes the contrast in sparse neighbourhoods.
    inv = 1.0 / (1.0 + smooth)
    diff = Y - smooth
    measure = T @ ((inv * diff).astype("f")) - 0.5 * (U @ inv.astype("f"))
    # The current conditional fit seeds a comparison even if its contrast
    # is weak. No simulation information or prior beam energy is used.
    aperture = profile(ids, q, np.column_stack([1.0 - B, B]), beam)
    choices = []
    if aperture:
        ran, _, theta = optics(beam)
        margin = np.interp(t[0], theta, ran)
        s = aperture[1][0]
        r = aperture[2][0] + margin
        if 1.0 < s <= r:
            choices.append((s, r, "assigned"))
    affinity = grids(beam)[0] @ np.sqrt(mass.astype("f"))
    old = 2.0 * affinity - grids(beam)[1]
    candidates = [
        ("coherent", measure, L > 0.0),
        ("brief", measure, L <= 24.0),
        ("extended", measure, L > 24.0),
        ("colour", old, L > 0.0),
    ]
    for kind, score, mask in candidates:
        a = np.flatnonzero(mask)
        for j in a[np.argsort(-score[a])[:80]]:
            if any(abs(R[j] - r) < 6.0 and abs(L[j] - l) < 3.0 for l, r, _ in choices):
                continue
            choices.append((L[j], R[j], kind))
            break

    # Start with an independent amplitude fit, allowing neighbouring light
    # to have both isotropic and anisotropic components. Exclude the PMT itself.
    def design(ambient):
        return np.column_stack([np.full(n, max(0.002, Y.mean())), K @ ambient])

    T0 = design(Y)
    null = solve(beam, Y, T0, 0, 0, ambient=True)
    zero = T0 @ np.r_[null["sky"], null["local"]]
    candidates = []

    def evaluate(l, r, method, seed=None, rounds=2):
        if not 1.0 <= l <= min(wall, r):
            return
        for entry in candidates:
            if abs(entry[0]["length"] - l) < 0.1 and abs(entry[0]["rg"] - r) < 0.1:
                return
        if seed is None:
            k = np.argmin(((L - l) / 4.0) ** 2 + ((R - r) / 8.0) ** 2)
            shot = S[k].astype(float)
            seed = Y * shot / (shot + np.maximum(0.01, T0[:, 1]))
        for _ in range(rounds):
            bg = np.maximum(0.0, Y - seed)
            m, src, total, clock = solve(beam, Y, design(bg), l, r)
            seed = Y * src / total
        m["method"] = method
        candidates.append((m, src, total))

    for l, r, label in choices:
        evaluate(l, r, label)
    if not candidates:
        return

    def score(c):
        return c[0]["score"]

    start = max(candidates, key=score)
    b, v, a = start
    l = b["length"]
    r = b["rg"]
    seed = Y * v / a
    step = np.clip(l * 0.15, 1.5, 9.0)
    ran, _, theta = optics(beam)
    op = np.interp(r, ran, theta)
    for sign in [-1.0, 1.0]:
        evaluate(l + sign * step, r, "length", seed)
        high = np.interp(op + sign * 0.015, theta, ran)
        evaluate(min(l, high), high, "angle", seed)
    best, sm, mu = max(candidates, key=score)
    # Final alternative with other source estimates removed before
    # computing the per-PMT contamination, and an independent fixed field.
    law = sm / mu
    lik = (Y * np.log(mu / zero) - mu + zero) / DSP
    mod = np.zeros(n, int)
    j = np.flatnonzero(rev >= 0)
    mod[rev[j]] = j // 100
    sec = (np.floor((np.arctan2(p[:, 1], p[:, 0]) + np.pi) * 4.0 / np.pi)).astype(int) % 8

    def weight(h):
        return np.bincount(sec, weights=h, minlength=8)

    periods = weight(lik)
    held = lik.sum() - np.bincount(mod, weights=lik).max()
    ring = lik.sum() - max(periods + np.roll(periods, 1))
    assigned = next((c for c in candidates if c[0]["method"] == "assigned"), start)
    joint = (Y * np.log(mu / assigned[2]) - mu + assigned[2]) / DSP
    var = K @ np.maximum(0.0, Y - sm)
    sky = best["sky"] * Y.mean() + 0.002
    conservative = sm / np.maximum(0.001, sm + np.maximum(var, smooth) * best["local"] + sky)
    claimed = sm / np.maximum(0.001, sm + (K @ np.maximum(0.0, Y - mass)) * best["local"] + sky)
    assigned_p = assigned[1] / assigned[2]
    weights = np.array([score(c) for c in candidates])
    mix = np.exp(weights - logsumexp(weights))
    family = np.stack([s / v for _, s, v in candidates])
    mean = mix @ family
    lower, upper = (
        np.min(family[weights >= weights.max() - 3.0], axis=0),
        np.max(family[weights >= weights.max() - 3.0], axis=0),
    )
    # Omit the designated incoming group from the optical score calculation.
    # Its observed agreement is a separate diagnostic and may protect a split.
    w = np.minimum(2.0, q)

    def dice(a, b):
        return 2.0 * (w @ np.minimum(a, b)) / max(1.0e-7, w @ (a + b))

    vis = np.minimum(1.0, Y * law)
    z = dict(
        length=best["length"],
        origin=assigned[0]["length"],
        range=best["rg"],
        opening=best["open_in"],
        choice=best["method"],
        cost=best["cost"],
        charge=best["equiv"],
        expected=best["expect"],
        amp=best["amp"],
        old=mass.sum(),
        count=len(candidates),
        gain=score((best,)) - null["score"],
        delta=best["score"] - score(assigned),
        held=held,
        ring=ring,
        prior=joint.sum(),
        retained=joint.sum() - np.bincount(mod, weights=joint).max(),
        agreement=dice(law[i], B),
        consistency=dice(mean[i], law[i]),
        coverage=vis.sum(),
        sectors=(weight(vis) > 1.0).sum(),
        brightness=Y.sum(),
        local=best["local"],
        sky=best["sky"],
    )
    return z, np.column_stack((law, mean, conservative, claimed, lower, upper, assigned_p))[i]


def measure(Z, beam, times):
    if beam == "muon" or not Z["beam_column"]:
        return
    g = Z["groups"]
    B = g["fractions"][:, Z["beam_column"]]
    q = g["charges"]
    ids = g["pmt_ids"]
    p, _, rev, *_ = water(beam)
    y = np.bincount(rev[ids], weights=q / GAIN, minlength=len(p))
    return split(beam, y, q, ids, B)
