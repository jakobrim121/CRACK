"""Does a neutral pion explain a putative hadronic daughter?
At the measured vertex contrast a hadron plus an independent conversion
with two converted photons. Optimize both conversion positions, directions,
energy sharing within each conversion and energy ratio at fixed pair mass.
No measured input selects a simulated momentum. Positions cm and energies MeV.
"""

from wcte_duet.settings import minimum_pmts
from .surface_test import fit as track
import numpy as np
from ..tracks.edge_track import DSP, chart, module, rays, unit
from ..views.radiance_view import GAIN, PORT
from ..ring_geometry import H, N
from ..tracks.channel_track import M
from .pulse_law import Receivers
from ..tracks.parallax_track import SAT, contrast, photon
from ..sharing.secondary_budget import X0, profile
from ..beam.unbroken import measure as incoming
from ..decay.two_body_flight import lookup
from ..views.network_view import neighbors
from ..tracks.held_track import seeds
from ..beam.beam_kink import water
from ..sharing.secondary_budget import fields_e
from .conversion_pair import MASS
from ..tracks.channel_track import strength
from ..tracks.tail_edge import edge

SHARES = (1.0, 0.5, 0.8)


def emit(R, x, U, d, E, frac):
    # An asymmetric conversion can have one very short leg. Below 1 MeV
    # neglect its light and retain the correct energy in the other leg.
    U = np.atleast_2d(U)
    E, d, frac = np.broadcast_arrays(np.atleast_1d(E), np.atleast_1d(d), np.atleast_1d(frac))
    a = np.clip(E - 1.022, 0.0, 6000.0)
    first = frac * a
    second = a - first
    out = np.zeros((len(U), len(R[0])))
    for K in (first, second):
        ix = K > 1.0
        if ix.any():
            length = X0 * np.log1p(K[ix] / (2.0 * X0))
            out[ix] += fields_e(R, x, U[ix], d[ix], length)[0]
    return out


def individual(R, x, seed, y, B):
    idx = seed > 1.0e-9
    if idx.sum() < 8 or seed.sum() < 5.0:
        return
    U = seeds(R[0], idx, seed[idx] / seed.sum())
    if U is None:
        return

    def search(weights, Z):
        e = photon(R, Z, weights, y, B)
        s = profile(R, x, Z, weights, y, B, e)
        if not s:
            return
        _, u, d, l, m, g, L, E, rad, S = s
        return (u, max(d, 0.0), E + 1.022, 0.5 if m == 2 else 1.0)

    a = search(seed, U)
    if not a:
        return
    u, d, E, f = a
    J = np.vstack([np.eye(4), -np.eye(4)])
    best = None

    def probe(U, D, E, F):
        nonlocal best
        E = np.clip(E, 4.0, 2500.0)
        S = emit(R, x, U, D, E, F)
        score, amp = strength(S, y, B, 0.8, 1.2)
        j = int(np.argmax(score))
        if score[j] > 0.0 and (best is None or score[j] > best[0]):
            best = score[j], U[j], D[j], E[j], F[j], amp[j] * S[j], amp[j]

    probe(np.tile(u, (len(SHARES), 1)), np.full(3, d), np.full(3, E), np.array(SHARES))
    if not best:
        return
    for step in (0.07, 0.04, 0.021, 0.012, 0.006):
        _, u, d, E, f, *_ = best
        probe(
            unit(u + step * J[:, :2] @ chart(u)),
            np.maximum(0.0, d + 140.0 * step * J[:, 2]),
            E * np.exp(3.5 * step * J[:, 3]),
            np.full(len(J), f),
        )
    return best


def common_field(y, known, K, B, main, buddy):
    # Neither model is allowed to treat the candidate itself as
    # diffuse illumination. Use the same competing background under
    # each hypothesis and conserve observed residual charge.
    sky = known + 1.0 / len(y)
    S = main + buddy
    for _ in range(8):
        residue = y * B / (S + B)
        near = K @ (K @ residue)
        B = sky + max(0.0, residue.sum() - sky.sum()) * (
            0.8 * near / max(0.001, near.sum()) + 0.2 / len(y)
        )
    return B


def scales(A, C, y, B):
    # Profile common unassigned charge jointly with the two source yields.
    idx = y > 1.0e-9
    Q = y[idx]
    L = A[:, idx]
    R = C[:, idx]
    b = B[idx]
    la = A.sum(1)
    lc = C.sum(1)
    u = np.ones(len(L))
    v = np.ones(len(R))
    g = np.ones(len(R))
    for _ in range(12):
        ratio = Q / (L * u[:, None] + R * v[:, None] + g[:, None] * b)
        # Gamma nuisance on the common optical normalization with mode
        # one and 0.10 curvature width. Both photons share this scale.
        u = np.clip(
            (u * (ratio * L).sum(1) + v * (ratio * R).sum(1) + 100.0) / (la + lc + 100.0), 0.8, 1.2
        )
        v = u
        g = np.clip(g * (ratio @ b) / B.sum(), 0.3, 3.0)
    total = L * u[:, None] + R * v[:, None] + b * g[:, None]
    gain = (np.log(total / b) @ Q - u * la - v * lc - (g - 1.0) * B.sum()) / DSP + 100.0 * (
        np.log(u) - u + 1.0
    )
    return gain, u, v, g


def constrain(R, x, y, B, first, second):
    _, u, d, E, f, A, _ = first
    _, v, s, G, g, C, _ = second
    logratio = 0.5 * np.log(max(0.001, E / G))
    original = np.sqrt(2.0 * E * G * max(0.0, 1.0 - u @ v))
    if u @ v > np.cos(0.12):
        return
    best = None

    def probe(U, V, D, H, r, F, K):
        nonlocal best
        dot = np.einsum("ij,ij->i", U, V)
        root = MASS / np.sqrt(2.0 * np.maximum(1.0e-9, 1.0 - dot))
        energy = root * np.exp(r)
        other = root * np.exp(-r)
        a = emit(R, x, U, D, energy, F)
        b = emit(R, x, V, H, other, K)
        score, alpha, beta, gamma = scales(a, b, y, B)
        low = np.minimum(a.sum(1), b.sum(1)) < 10.0
        score[
            (dot > np.cos(0.12)) | (energy < 5.0) | (other < 5.0) | (energy + other > 3000.0) | low
        ] = -np.inf
        j = int(score.argmax())
        if np.isfinite(score[j]) and (best is None or score[j] > best[0]):
            best = (
                score[j],
                U[j],
                V[j],
                D[j],
                H[j],
                r[j],
                F[j],
                K[j],
                energy[j],
                other[j],
                a[j] * alpha[j],
                b[j] * beta[j],
                gamma[j] * B,
                alpha[j],
                beta[j],
                gamma[j],
            )

    ratios = np.array(
        [
            logratio,
            0.0,
            np.log(max(5.0, E) * np.sqrt(2 * (1.0 - u @ v)) / MASS),
            -np.log(max(5.0, G) * np.sqrt(2 * (1.0 - u @ v)) / MASS),
        ]
    )
    probe(
        np.tile(u, (4, 1)),
        np.tile(v, (4, 1)),
        np.full(4, d),
        np.full(4, s),
        ratios,
        np.full(4, f),
        np.full(4, g),
    )
    if not best:
        return
    J = np.vstack((np.eye(9), -np.eye(9)))
    for step in (0.095, 0.055, 0.033, 0.020, 0.012, 0.007, 0.004, 0.002):
        _, u, v, d, s, r, f, g, *_ = best
        probe(
            unit(u + step * J[:, :2] @ chart(u)),
            unit(v + step * J[:, 2:4] @ chart(v)),
            np.maximum(0.0, d + step * 130.0 * J[:, 4]),
            np.maximum(0.0, s + step * 130.0 * J[:, 5]),
            r + step * 3.0 * J[:, 6],
            np.clip(f + 4.0 * step * J[:, 7], 0.5, 1.0),
            np.clip(g + 4.0 * step * J[:, 8], 0.5, 1.0),
        )
        if step in (0.055, 0.012):
            _, u, v, d, s, r, f, g, *_ = best
            probe(
                np.tile(u, (9, 1)),
                np.tile(v, (9, 1)),
                np.full(9, d),
                np.full(9, s),
                np.full(9, r),
                np.repeat(SHARES, 3),
                np.tile(SHARES, 3),
            )
    _, u, v, d, s, r, f, g, E, G, A, C, D, alpha, beta, gamma = best
    assert abs(2.0 * E * G * (1.0 - u @ v) - MASS**2) < 0.01
    return (
        dict(
            e1=E,
            e2=G,
            d1=d,
            d2=s,
            f1=f,
            f2=g,
            g1=alpha,
            g2=beta,
            background=gamma,
            opening=np.degrees(np.arccos(np.clip(u @ v, -1.0, 1.0))),
            mass=original,
            mass_scale=original / MASS,
            energy=E + G,
            source1=u.tolist(),
            source2=v.tolist(),
        ),
        A,
        C,
        D,
    )


from functools import lru_cache


@lru_cache(1)
def directions():
    n = 640
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    t = 2.0 * np.pi * (np.sqrt(5.0) - 1.0) * 0.5 * i
    rho = np.sqrt(1.0 - z * z)
    return np.column_stack((rho * np.cos(t), rho * np.sin(t), z))


def independent_seeds(R, x, rest, B, mod, primary):
    # Approximate the receiver aperture at the module center in this
    # coarse step. Only the final full array contributes to any decision.
    from ..views.radiance_view import cap

    _, u, _, E = primary[:4]

    def group(a):
        return np.bincount(mod, weights=a)

    pos = np.array([group(c) for c in R[0].T]).T / np.bincount(mod)[:, None]
    active = group(cap(R[3] / R[2]))
    q = group(rest)
    b = group(B)
    V = directions()
    dot = V @ u
    G = MASS**2 / (2.0 * E * np.maximum(1.0e-6, 1.0 - dot))
    keep = (G > 5.0) & (G < 2000.0) & (dot < np.cos(0.12))
    V = V[keep]
    G = G[keep]
    z = V @ pos.T
    d2 = (pos * pos).sum(1)
    axis = V @ N.T
    wall = np.min(
        np.divide(R[-1], axis, out=np.full_like(axis, 1.0e8), where=axis > 1.0e-9), axis=1
    )
    L = X0 * np.log1p(G / (4.0 * X0))
    proposals = []
    for h in (0.0, 0.5 * X0, 1.25 * X0, 2.25 * X0, 3.5 * X0):
        l = np.clip(wall - h, 0.0, L)
        shift = (h + 0.4 * l)[:, None]
        rr = np.maximum(1.0, d2 + shift * (shift - 2.0 * z))
        c = (z - shift) / np.sqrt(rr)
        var = 0.078**2 + 100.0 / rr
        P = np.exp(-0.5 * (c - np.cos(SAT)) ** 2 / var) / np.sqrt(var)
        A = active * P / (rr + 100.0) * l[:, None]
        S = A.sum(1)
        scale = np.maximum(0.0, q.sum() - 0.65 * b.sum()) / np.maximum(1.0e-8, S)
        for frac in (1.0, 0.35):
            rate = A * (scale * frac)[:, None]
            score = (np.log1p(rate / b) @ q - rate.sum(1)) / DSP
            score[(l < 1.0) | (S < 1.0e-8)] = -np.inf
            for j in np.argsort(-score)[:6]:
                if score[j] > 0.0:
                    proposals.append((score[j], V[j], h, G[j]))
    keep = []
    for _, v, d, g in sorted(proposals, key=lambda s: -s[0]):
        if any(v @ a > np.cos(0.19) and abs(d - h) < X0 for a, h, _ in keep):
            continue
        keep.append((v, d, g))
        if len(keep) >= 8:
            break
    return keep


def companion(R, x, rest, B, mod, primary):
    proposals = independent_seeds(R, x, rest, B, mod, primary)
    fallback = individual(R, x, np.minimum(2.0, rest), rest, B)
    if fallback:
        proposals.append(tuple(fallback[1:4]))
    if not proposals:
        return
    best = None

    def probe(U, D, E, F):
        nonlocal best
        E = np.clip(E, 4.0, 2500.0)
        A = emit(R, x, U, D, E, F)
        score, amp = strength(A, rest, B, 0.8, 1.2)
        j = int(score.argmax())
        if score[j] > 0.0 and (best is None or score[j] > best[0]):
            best = (score[j], U[j], D[j], E[j], F[j], A[j] * amp[j], amp[j])

    V, D, G = map(np.asarray, zip(*proposals))
    n = len(V)
    factors = np.array([0.5, 1.0, 2.0])
    probe(
        np.repeat(V, 6, axis=0),
        np.repeat(D, 6),
        np.repeat(G, 6) * np.tile(factors, 2 * n),
        np.tile(np.repeat([0.55, 0.9], 3), n),
    )
    if best is None:
        return fallback
    J = np.vstack([np.eye(5), -np.eye(5)])
    for step in (0.12, 0.07, 0.04, 0.025, 0.015, 0.008, 0.004, 0.002):
        _, v, d, E, f, _, _ = best
        probe(
            unit(v + step * J[:, :2] @ chart(v)),
            np.maximum(0.0, d + 150.0 * step * J[:, 2]),
            E * np.exp(3.5 * step * J[:, 3]),
            np.clip(f + 4.0 * step * J[:, 4], 0.5, 1.0),
        )
    return best


def test_group(
    R, x, seed, signal, y, known, B0, K, mod, anchor, raw, law, ki, beam, *, independent
):
    rest = np.maximum(0.0, y - signal)
    sky = 0.6 * (K @ (K @ rest)) + (0.3 * rest.sum() + 1.0) / len(y) + known
    primary = individual(R, x, seed, y, sky)
    if not primary:
        return
    had = track(R, seed, y, sky)
    if not had:
        return
    val, ua, op, L, kind, amp = had
    Ah = edge(R, ua, op, L, kind)[0][0]
    a = primary[5]
    # Seek the companion independently of the proposed charged column.
    # In particular do not fit another copy of the leading conversion.
    q = np.minimum(2.0, rest) * B0 / (a + B0)
    if q.sum() < 12.0:
        return
    # The independent search proposes a new direction on the sphere.
    # The shared search profiles the residual seed against the first source.
    if independent:
        second = companion(R, x, rest, B0, mod, primary)
    else:
        second = individual(R, x, q, y, B0 + a)
    if not second:
        return
    old = B0
    B0 = common_field(y, known, K, old, 0.5 * (a + amp * Ah), second[5])
    initial1, initial2 = primary, second
    primary = individual(R, x, seed, y, B0 + second[5]) or primary
    a = primary[5]
    if not independent:
        second = individual(R, x, q, y, B0 + a) or second
    had = track(R, seed, y, B0 + second[5])
    if not had:
        return
    val, ua, op, L, kind, amp = had
    Ah = edge(R, ua, op, L, kind)[0][0]
    pair = constrain(R, x, y, B0, primary, second)
    if not pair:
        return
    data, A, C, D = pair
    data.update(prior_bg=old.sum(), bg=B0.sum(), start1=initial1[3], start2=initial2[3])
    target = A + C + D

    def fitboth(h, g):
        score, u, v, z = scales(h[None, :], g[None, :], y, B0)
        return u[0] * h + v[0] * g + z[0] * B0

    # Refit the second conversion after a hadron has been proposed.
    competitor = individual(R, x, np.minimum(2.0, rest) * B0 / (B0 + amp * Ah), y, B0 + amp * Ah)
    s = second[5] / second[6]
    alt = competitor[5] / competitor[6] if competitor else s
    choices = [fitboth(Ah, t) for t in (s, alt, C / data["g2"])]

    def ll(mu):
        return y @ np.log(mu) - mu.sum()

    rival = max(choices, key=ll)
    single = max(
        [
            fitboth(t, np.zeros_like(t))
            for t in (Ah, a / primary[6], s, A / data["g1"], C / data["g2"])
        ],
        key=ll,
    )
    independent = fitboth(a / primary[6], s)

    def note(name, delta):
        gain, held, z = contrast(delta, y, mod)
        data.update({name: gain, name + "_held": held, name + "_pull": z})

    def compare(other):
        return (y * np.log(target / other) + other - target) / DSP

    note("joint", compare(rival))
    note("single", compare(single))
    note("free", compare(independent))
    note("second", compare(target - C))
    note("first", compare(target - A))
    pulse, area = law.split(anchor + rival, anchor + target)
    note("pulse", pulse)
    note("area", area)
    note("mark", pulse - area)
    t = target + anchor
    b = rival + anchor

    def local(z):
        return z / np.bincount(mod, weights=z)[mod]

    note("local", raw * np.log(local(t) / local(b)) / DSP)
    p = y * A / target
    q = y * C / target

    def overlap(v):
        return np.minimum(signal, v).sum()

    def dice(v):
        return 2.0 * overlap(v) / (signal.sum() + v.sum())

    match1 = dice(p)
    match2 = dice(q)
    mask = signal / np.maximum(0.001, y)
    support = np.minimum(1.0, np.minimum(signal, p))
    outside = np.minimum(1.0, q * (1.0 - mask))
    recover = y * (amp * Ah) / np.maximum(0.001, amp * Ah + sky)

    def evidence(v):
        return signal @ np.log(0.98 * v / max(0.01, v.sum()) + 0.02 / len(v)) / DSP

    data.update(
        dice=match1,
        other=match2,
        had_dice=dice(recover),
        shared=overlap(p) / max(0.01, p.sum()),
        covered=overlap(p) / signal.sum(),
        both=overlap(p + q) / signal.sum(),
        independent=outside.sum(),
        sites=support.sum(),
        second_groups=(np.bincount(mod, weights=outside) >= 1.0).sum(),
        shape=evidence(A) - evidence(Ah),
        measured=signal.sum(),
        direct=Ah.sum(),
        first_pe=A.sum(),
        other_pe=C.sum(),
        max_energy=ki + (139.57039 if beam == "pion" else 0.0),
        expected=ki,
        energy_unconstrained=primary[3] + second[3],
        length=L,
        sp=kind,
        axis_agreement=ua @ np.array(data["source1"]),
    )
    return data


def _compare(Z, beam, times, F, b, *, independent):
    if not b or beam == "muon" or not 3 <= F.shape[1] <= 5:
        return
    a = incoming(Z, beam, times)
    if not a:
        return
    cut = a[0]["cut"]
    g = Z["groups"]
    p, n, rev, *_ = water(beam)
    vertex = Z.get("candidate") or Z.get("first_vertex")
    x = np.array(vertex["vertex_cm"] if vertex else cut["xyz"]) - PORT
    if np.any(N @ (x + PORT) > H + 0.001):
        return
    axis = np.asarray(cut["tangent"])
    shift = axis @ (x + PORT - np.asarray(cut["xyz"]))
    rg, E, _ = lookup(M[beam])
    ki = np.interp(cut["rg"] - max(0.0, cut["length"] + shift), rg, E)
    R = rays(p, n, x)
    K = neighbors(beam)
    mod = module(beam)
    q = g["charges"]
    ids = g["pmt_ids"]
    ix = rev[ids]
    assert np.all(ix >= 0)

    def pool(v):
        return np.bincount(ix, weights=v, minlength=len(p))

    full = pool(q / GAIN)
    y = pool(q * np.maximum(0.0, 1.0 - F[:, b]) / GAIN)
    law = Receivers(pool(q))
    main = np.maximum(0.0, full - y)
    dense = 0.50 * main + 0.45 * (K @ main) + 0.05 * main.mean()
    if y.sum() < 60.0:
        return
    rows = []
    for j in range(1, F.shape[1]):
        if j == b:
            continue
        signal = pool(q * F[:, j] / GAIN)
        seed = pool(np.minimum(q, 2.0) * F[:, j])
        rest = np.maximum(0.0, y - signal)
        if min(signal.sum(), rest.sum()) < 25.0 or np.minimum(1.0, rest).sum() < minimum_pmts():
            continue
        known = 0.025 * (K @ main)
        B = 0.25 * (K @ (K @ rest)) + (0.12 * rest.sum() + 1.0) / len(y) + known
        u = test_group(
            R,
            x,
            seed,
            signal,
            y,
            known,
            B,
            K,
            mod,
            dense,
            full,
            law,
            ki,
            beam,
            independent=independent,
        )
        if u:
            rows.append(dict(j=j, tag=b, groups=F.shape[1] - 1, offset=shift, **u))
    if rows:
        return dict(rows=rows, tag=b), None


def measure(Z, beam, times, F, b):
    """Compare the neutral-pion hypothesis with an independent second seed."""
    return _compare(Z, beam, times, F, b, independent=True)


def measure_shared(Z, beam, times, F, b):
    """Repeat with a second conversion profiled against the first source."""
    return _compare(Z, beam, times, F, b, independent=False)
