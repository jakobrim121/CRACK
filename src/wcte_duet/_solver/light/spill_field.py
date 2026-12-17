"""Test the diffuse component associated with a conversion core.

The fitted narrow leading prong can be almost degenerate with a charged
track. Use the electron transport table to estimate its wider companion
at the fitted conversion point. Use both the conditional charge likelihood
and raw silent PMTs. The conditional likelihood uses the measured beam
partition. No step or parent data enter either calculation.
"""

import numpy as np
from ..tracks.prong_scatter import (
    maxlight,
    water,
    incoming,
    GAIN,
    DSP,
    X0,
    PORT,
    neighbors,
    rays,
    module,
    M,
    contrast,
    N,
    H,
    cap,
    COEF,
)
from .photon_residue import preset
from ..tracks.parallax_track import electron
from scipy.special import gammainc


def layers(R, u, depth, energy):
    # The e+ and e- average stored by preset describes a symmetric pair.
    # Divide by two to describe one leg at the stated kinetic energy.
    r, unit, d, inc, n, p, c = R
    v = N @ u
    space = np.min(np.divide(c, v, out=np.full_like(c, 1.0e8), where=v > 1.0e-10)) - depth
    if space <= 0.0 or energy < 1.0:
        return np.zeros((2, len(d)))
    cosine, A, S = preset(2.0 * (float(energy) + 0.511))
    output = []
    for i in range(2):
        # Approximate the longitudinal profile by a shape-two gamma law
        # about the tabulated mean. Integrate to the first wall intercept.
        mean = max(0.1, S[0, i])
        a = 2.0 * space / mean
        frac = gammainc(2.0, a)
        L = depth + min(space, mean * gammainc(3.0, a) / max(1.0e-12, frac))
        v = r - L * u
        d2 = (v * v).sum(1)
        rho = np.sqrt(np.maximum(d2, 1.0))
        factor = cap(-np.sum(n * v, axis=1) / rho)
        y = np.interp((v @ u) / rho, cosine, A[i])
        output.append(0.5 * frac * COEF * y * factor / (d2 + 100.0))
    return np.stack(output)


def profile(y, X, lower, upper):
    # All columns carry absolute light. Only the unassociated background
    # and diffuse floor have no common scale with the proposed track.
    w = np.clip(np.ones(X.shape[1]), lower, upper)
    w[-2] = 0.05
    total = X.sum(0)
    for it in range(13):
        r = X.T @ (y / (X @ w))
        x = np.clip(w * r / np.maximum(1.0e-12, total), lower, upper)
        if np.max(abs(x - w)) < 1.0e-5:
            break
        w = x
    v = X @ w
    return (y @ np.log(v) - v.sum()) / DSP, v, w


def unseen(light, raw, mod):
    # An upper expectation for empty PMTs with an unknown nonnegative
    # ambient term. Use the reduced intensity to allow response variation.
    z = 0.80 * light
    p = np.exp(-z)
    x = -np.expm1(-z)
    res = x * ((raw == 0) - p)
    var = (x * x * x) @ p
    m = np.bincount(mod, weights=res)
    return dict(
        missing=res.sum() / np.sqrt(1.0 + var),
        quiet=(z @ (raw == 0)),
        robust=res.sum() / np.sqrt(1.0 + max(var, m @ m)),
        exposed=x.sum(),
    )


def compact(R, v, depth, budget, y, X):
    # Give each generated electron one PE budget. Convert the angularly
    # integrated direct kernel into the length of an equivalent saturated
    # track, instead of using a length fitted to both hard and soft light.
    energies = np.unique(np.minimum(budget, [40.0, 60.0, 90.0, 120.0, 180.0, 250.0, 350.0, 500.0]))
    bank = []
    meta = []
    for e in energies:
        costh, A, offset = preset(2.0 * (e + 0.511))
        L = float(np.diff(costh) @ (0.5 * (A[0, :-1] + A[0, 1:])) * np.pi / (1.0 - 1.0 / 1.344**2))
        if L < 1.0:
            continue
        for extra in (0.0, min(budget - e, e)):
            if extra < 0.0:
                continue
            if extra <= 1.0 and extra != 0.0:
                continue
            for t in (depth, max(0.0, depth - 7.9883), depth + 7.9883):
                soft = layers(R, v, t, e)[1]
                if extra > 1.0:
                    soft += layers(R, v, t, extra).sum(0)
                if soft.sum() < 1.0:
                    continue
                axis = np.broadcast_to(v, (4, 3))
                core = electron(
                    R,
                    axis,
                    np.full(4, t),
                    L * np.array([0.8, 1.0, 1.2, 1.0]),
                    np.array([0.5, 0.5, 0.5, 1.0]),
                )[0]
                for j, a in enumerate(core):
                    if a.sum() < 3.0:
                        continue
                    bank.append(a + soft)
                    meta.append((e, extra, t, L, j, soft.sum(), a.sum()))
            if extra == 0.0 and budget - e < 1.0:
                break
    if not bank:
        return
    bank = np.stack(bank)
    w = np.ones((len(bank), 3))
    w[:, 1] = 0.05
    integrals = np.column_stack([bank.sum(1), np.broadcast_to(X.sum(0), (len(bank), 2))])

    def model(w):
        return bank * w[:, :1] + w[:, 1:] @ X.T

    for _ in range(8):
        u = y / model(w)
        r = np.column_stack([np.einsum("ij,ij->i", bank, u), u @ X])
        w = np.clip(w * r / np.maximum(1.0e-12, integrals), [0.75, 0.008, 0.0], [1.25, 1.0, 1.5])
    mu = model(w)
    scores = (np.log(mu) @ y - mu.sum(1)) / DSP
    i = int(np.argmax(scores))
    return scores[i], mu[i], w[i, 0] * bank[i], meta[i], w[i, 0]


def assess(R, x, mod, y, raw, B, signal, s, beam):
    u = np.array(s["axis"])
    v = np.array(s["photon"])
    X = np.column_stack([np.full(len(y), max(0.001, y.mean())), B])

    def one(kind, u, amp):
        z = kind + "_"
        return maxlight(
            R,
            x,
            u,
            s[z + "sp"],
            s[z + "e"],
            s[z + "len"],
            s[z + "shift"],
            amp,
            y,
            X,
            s[z + "average"],
        )

    h = one("h", u, 1.0)
    # Recover the unscaled field of the electron. Brightness is profiled
    # again below alongside equally normalized templates.
    e = one("e", v, np.clip(s["e_amp"], 0.33, 2.0))
    if not h or not e:
        return
    hc = h[2]
    ec = e[2]
    I = hc.sum()
    J = ec.sum()
    if min(I, J) < 5.0:
        return
    overlap = np.minimum(signal, h[3])
    mass = overlap.sum()
    if mass < 4.0:
        return
    skylo = [0.008, 0.0]
    skyhi = [1.0, 1.5]

    def single(core):
        return profile(y, np.column_stack([core, X]), np.r_[0.8, skylo], np.r_[1.2, skyhi])

    ch, V, hscale = single(hc)
    ce, U, escale = single(ec)
    hc = hc * hscale[0]
    ec = ec * escale[0]
    leading = s["e_len"]
    depth = s["e_shift"]
    maxkin = s["primary"] + (M[beam] if beam == "pion" else 0.0)
    if maxkin <= 5.0:
        return
    # Ionization range plus mean radiative losses, bracketing the initial
    # electron energy with the path hypothesis and the kinematic budget.
    E = min(maxkin, 2.0 * X0 * np.expm1(min(5.0, leading / X0)))
    energies = sorted(set([max(3.0, E), min(s["e_e"], maxkin)]))
    pairs = []
    for energy in energies:
        direct, soft = layers(R, v, depth, energy)
        # A displaced conversion can have nearly all energy in one leg.
        # With two energetic legs the unresolved direct light may already
        # have been absorbed into the fitted core. Count broad light once.
        for extra in sorted(
            set(
                [
                    0.0,
                    max(0.0, min(maxkin - energy, 0.33 * energy)),
                    max(0.0, min(maxkin - energy, energy)),
                ]
            )
        ):
            _, other = layers(R, v, depth, extra)
            if (soft + other).sum() < 0.1:
                continue
            pairs.append((energy, extra, soft + other))
    if not pairs:
        return

    def compare(soft, lo, hi):
        return profile(
            y, np.column_stack([ec, soft, X]), np.r_[0.80, lo, skylo], np.r_[1.20, hi, skyhi]
        )

    scores = [compare(a, 0.50, 1.50) for _, _, a in pairs]
    best = int(np.argmax([a[0] for a in scores]))
    e0, e1, a = pairs[best]
    se, Q, f = scores[best]
    sf, A, z = compare(a, 0.0, 2.0)
    # Direct hypothesis may coexist with a separate shower. A large amount
    # of soft light alone is therefore insufficient for a veto.
    cf, P, w = profile(
        y, np.column_stack([hc, a, X]), np.r_[0.8, 0.0, skylo], np.r_[1.2, 2.0, skyhi]
    )
    Hlight = hc
    Elight = ec * f[0] + a * f[1]
    compact_model = compact(R, v, depth, maxkin, y, X)
    if compact_model:
        cp, Rc, photo, meta, scl = compact_model
    else:
        cp, Rc, photo, meta, scl = se, Q, Elight, [0.0] * 7, 0.0
    if cp > se:
        Q = Rc
        Elight = photo
    bestscore = max(cp, se)
    core = np.minimum(0.99, np.maximum(hc, ec) / np.maximum(1.0e-10, np.maximum(hc, ec) + a))
    out = dict(
        compact=cp - se,
        short=meta,
        cs=scl,
        ke=e0,
        second=e1,
        amp=f[1],
        free=z[1],
        around=w[1],
        spill=a.sum(),
        excess=se - ce,
        extra=sf - ce,
        photons=ec.sum(),
        primary=hc.sum(),
        width=leading,
        conversion=depth,
        early=h[0]["first"],
        cost=h[0]["cost"],
        regions=len(np.unique(mod[overlap > 0.5])),
        sites=np.minimum(1.0, overlap).sum(),
        covered=mass / signal.sum(),
        purity=mass / max(0.001, h[3].sum()),
        ambient=hscale[-1],
        sky=hscale[-2],
    )
    for label, light in [("h", Hlight), ("e", Elight), ("s", a), ("core", ec)]:
        out.update({label + "_" + k: t for k, t in unseen(light, raw, mod).items()})

    def relative(m, v):
        return (y * np.log(m / v) - m + v) / DSP

    for label, r in [
        ("direct", relative(V, U)),
        ("budget", relative(V, Rc)),
        ("cascade", relative(V, Q)),
        ("freefit", relative(P, A if sf >= cp else Rc)),
        ("enrich", relative(Q, U)),
        ("wings", relative(V, Q) * (1.0 - core)),
        ("centre", relative(V, Q) * core),
        ("strong", relative(V, X @ hscale[1:])),
    ]:
        total, held, pull = contrast(r, y, mod)
        out[label] = total
        out[label + "_held"] = held
        out[label + "_pull"] = pull
    assert abs(out["cascade"] - (ch - bestscore)) < 1.0e-5
    return out


def measure(Z, beam, times, F, b, prior):
    if not prior or beam == "muon" or not b:
        return
    W = Z["baseline"]
    g = W["groups"]
    q = g["charges"]
    G = g["fractions"]
    old = W["beam_column"]
    rows = []
    fit = incoming(Z, beam, times)
    if not fit or not old:
        return
    cut = fit[0]["cut"]
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    shift = np.array(cut["tangent"]) @ (x + PORT - np.array(cut["xyz"]))
    assert abs(shift - prior["shift"]) < 1.0e-6
    p, n, rev, *_ = water(beam)
    ids = g["pmt_ids"]
    ix = rev[ids]
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)

    def pool(x):
        return np.bincount(ix, weights=x, minlength=len(p))

    raw = pool(q / GAIN)
    y = pool(q * np.maximum(0.0, 1.0 - G[:, old]) / GAIN)
    for r in prior["rows"]:
        j = r["j"]
        known = next(
            (c for c in range(1, F.shape[1]) if c != b and np.array_equal(G[:, j], F[:, c])), 0
        )
        if not known and (G[:, j] - F[:, 0]).max() > 1.0e-9:
            continue
        signal = pool(q * G[:, j] / GAIN)
        other = np.maximum(0.0, y - signal)
        assert abs(signal.sum() - r["light"]) < 1.0e-5
        background = 0.9 * (K @ other) + (0.1 * other.sum() + 1.0) / len(y)
        z = assess(R, x, mod, y, raw, background, signal, r, beam)
        if z:
            rows.append(dict(j=j, keep=known, **z))
    if rows:
        return dict(rows=rows), None
